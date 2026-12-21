"""Multimodal chat attachment parsing (images & plain-text files), safe remote fetching, and token estimation."""
from __future__ import annotations

import base64
import http.client
import ipaddress
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from codex_agy_api.errors import BadRequestError

_DATA_URI_PATTERN = re.compile(r"^data:([\w/+.-]*)(?:;[\w-]+=(?:[^;,]*))*;base64,(.*)$", re.DOTALL | re.IGNORECASE)
_TEXT_MIME_PATTERN = re.compile(
    r"^(text/[\w.+-]+|application/(?:json|xml|x-yaml|yaml|x-ndjson|csv|javascript|typescript|sql|toml))$",
    re.IGNORECASE,
)
_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt", ".md", ".markdown", ".json", ".jsonl", ".ndjson", ".csv", ".tsv",
        ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".log", ".py", ".js",
        ".ts", ".tsx", ".jsx", ".html", ".css", ".sql", ".sh", ".ps1",
    }
)
_IMAGE_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)
_IMAGE_URL_TIMEOUT_SECONDS = 20.0
_MAX_TEXT_FILE_BYTES = 2 * 1024 * 1024
_DEFAULT_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_IMAGE_TOKEN_ESTIMATE = 256
_CJK_PATTERN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")


@dataclass(frozen=True)
class ImageAttachment:
    """Validated base64 image payload attached to a chat message."""

    mime_type: str
    data_b64: str


def sniff_image_mime(data: bytes) -> str | None:
    for magic, mime in _IMAGE_MAGIC:
        if data.startswith(magic):
            return mime
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def parse_data_uri(uri: str) -> tuple[str, str] | None:
    match = _DATA_URI_PATTERN.match((uri or "").strip())
    if not match:
        return None
    return match.group(1).strip().lower(), re.sub(r"\s+", "", match.group(2))


def _is_text_mime(mime: str, filename: str = "") -> bool:
    if mime and _TEXT_MIME_PATTERN.match(mime):
        return True
    if not mime or mime == "application/octet-stream":
        lowered = filename.strip().lower()
        return any(lowered.endswith(ext) for ext in _TEXT_EXTENSIONS)
    return False


def _validate_image_b64(mime: str, data_b64: str, *, where: str, max_bytes: int) -> ImageAttachment:
    cleaned = re.sub(r"\s+", "", data_b64 or "")
    if not cleaned:
        raise BadRequestError(f"empty image payload at {where}", param=where)
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except ValueError:
        raise BadRequestError(f"invalid base64 image payload at {where}", param=where) from None
    if len(raw) > max_bytes:
        raise BadRequestError(
            f"image at {where} exceeds maximum allowed size of {max_bytes} bytes",
            param=where,
            code="payload_too_large",
        )
    sniffed = sniff_image_mime(raw)
    resolved_mime = mime if mime.startswith("image/") else (sniffed or "")
    if not resolved_mime:
        raise BadRequestError(
            f"unsupported image format at {where}",
            param=where,
            code="unsupported_content_type",
        )
    return ImageAttachment(mime_type=resolved_mime.lower(), data_b64=cleaned)


def decode_base64_part(
    mime: str,
    data_b64: str,
    *,
    where: str,
    filename: str = "",
    max_image_bytes: int = _DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[str | None, ImageAttachment | None]:
    """将 base64 附件解析为图片或纯文本；不支持的二进制类型直接返回 400。"""
    normalized_mime = (mime or "").strip().lower()
    if normalized_mime.startswith("image/"):
        return None, _validate_image_b64(normalized_mime, data_b64, where=where, max_bytes=max_image_bytes)
    if _is_text_mime(normalized_mime, filename):
        try:
            raw = base64.b64decode(re.sub(r"\s+", "", data_b64 or ""), validate=True)
        except ValueError:
            raise BadRequestError(f"invalid base64 text file at {where}", param=where) from None
        if len(raw) > _MAX_TEXT_FILE_BYTES:
            raise BadRequestError(
                f"text file at {where} exceeds maximum allowed size of {_MAX_TEXT_FILE_BYTES} bytes",
                param=where,
                code="payload_too_large",
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise BadRequestError(
                f"text file at {where} must be valid UTF-8",
                param=where,
                code="unsupported_content_type",
            ) from None
        label = f"[file {filename}]\n{text}" if filename.strip() else text
        return label, None
    raise BadRequestError(
        f"unsupported attachment type '{normalized_mime or 'unknown'}' at {where}; "
        "only images and UTF-8 plain-text files are supported",
        param=where,
        code="unsupported_content_type",
    )


def _proxy_image_host(hostname: str, *, where: str) -> str:
    """Check the CONNECT authority locally without asking the host resolver for a destination IP."""
    host = hostname.encode("idna").decode("ascii").lower().removesuffix(".")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Never forward local names, malformed hosts, or ambiguous numeric IP spellings.
        labels = host.split(".")
        if (1 < len(labels) and len(host) <= 253
                and labels[-1] not in {"localhost", "local", "internal"}
                and not re.fullmatch(r"(?:[0-9]+|0x[0-9a-f]+)", labels[-1])
                and all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels)):
            return host
    else:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        if ip.is_global and not ip.is_multicast and "%" not in host:
            return str(ip)
    raise BadRequestError(f"blocked image host at {where}", param=where, code="blocked_image_url")


def _assert_safe_remote_host(hostname: str, *, where: str, allow_private: bool) -> None:
    if allow_private:
        return
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise BadRequestError(f"could not resolve image host '{hostname}' at {where}: {exc}", param=where) from None
    for info in infos:
        addr_str = info[4][0]
        try:
            ip = ipaddress.ip_address(addr_str)
        except ValueError:
            continue
        if not ip.is_global or ip.is_multicast:
            raise BadRequestError(
                f"image URL at {where} resolves to a blocked private or loopback address",
                param=where,
                code="blocked_image_url",
            )


class _NoImageRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@contextmanager
def _open_image(url, parsed, proxy, *, where):
    """Use an explicit CONNECT proxy for both schemes when configured."""
    if not proxy:
        opener = urllib.request.build_opener(_NoImageRedirect())
        request = urllib.request.Request(url, headers={"User-Agent": "codex-agy-api"})
        try:
            response = opener.open(request, timeout=_IMAGE_URL_TIMEOUT_SECONDS)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            yield response
        return

    host = _proxy_image_host(parsed.hostname, where=where)
    endpoint = urllib.parse.urlsplit(proxy)
    if (endpoint.scheme != "http" or not endpoint.hostname or endpoint.username is not None
            or endpoint.path not in ("", "/") or endpoint.query or endpoint.fragment):
        raise ValueError("Invalid image proxy configuration")
    tls = parsed.scheme == "https"
    connection = http.client.HTTPSConnection if tls else http.client.HTTPConnection
    conn = connection(endpoint.hostname, endpoint.port or 80, timeout=_IMAGE_URL_TIMEOUT_SECONDS)
    try:
        conn.set_tunnel(host, parsed.port or (443 if tls else 80))
        path = urllib.parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
        conn.request("GET", path, headers={"User-Agent": "codex-agy-api"})
        with conn.getresponse() as response:
            yield response
    finally:
        conn.close()


def fetch_image_from_url(
    url: str,
    *,
    where: str,
    max_bytes: int = _DEFAULT_MAX_IMAGE_BYTES,
    allow_private: bool = False,
) -> ImageAttachment:
    """下载远程 HTTP(S) 图片，带 SSRF 防护、大小上限与 MIME/魔数校验。"""
    current = (url or "").strip()
    proxy = os.environ.get("IMAGE_URL_PROXY", "").strip()
    try:
        for _ in range(6):
            parsed = urllib.parse.urlsplit(current)
            if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                    or parsed.username is not None or "\\" in parsed.netloc):
                raise BadRequestError(f"invalid image URL at {where}", param=where)
            if not proxy:
                _assert_safe_remote_host(parsed.hostname, where=where, allow_private=allow_private)
            with _open_image(current, parsed, proxy, where=where) as response:
                if response.status in {301, 302, 303, 307, 308} and response.headers.get("Location"):
                    current = urllib.parse.urljoin(current, response.headers["Location"])
                    continue
                if response.status != 200:
                    raise BadRequestError(f"image server returned HTTP {response.status} at {where}", param=where)
                data = response.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise BadRequestError(f"remote image at {where} exceeds maximum allowed size of {max_bytes} bytes",
                                          param=where, code="payload_too_large")
                content_type = response.headers.get_content_type().strip().lower()
                break
        else:
            raise BadRequestError(f"too many image redirects at {where}", param=where)
    except BadRequestError:
        raise
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise BadRequestError(f"failed to fetch image URL at {where}: {type(exc).__name__}", param=where) from None

    mime = content_type if content_type.startswith("image/") else (sniff_image_mime(data) or "")
    if not mime:
        raise BadRequestError(
            f"remote URL at {where} is not a supported image (Content-Type: {content_type or 'missing'})",
            param=where,
            code="unsupported_content_type",
        )
    return ImageAttachment(mime_type=mime, data_b64=base64.b64encode(data).decode("ascii"))


def parse_image_reference(
    raw_url: str,
    *,
    where: str,
    fetch_remote: bool = True,
    max_bytes: int = _DEFAULT_MAX_IMAGE_BYTES,
    allow_private: bool = False,
) -> ImageAttachment | None:
    """解析 `data:` URI 或 `http(s)` 图片链接；`fetch_remote=False` 时跳过网络下载（用于 token 估算）。"""
    uri = parse_data_uri(raw_url)
    if uri is not None:
        mime, data_b64 = uri
        if not mime.startswith("image/"):
            raise BadRequestError(
                f"image at {where} has unsupported data URI MIME '{mime or 'unknown'}'",
                param=where,
                code="unsupported_content_type",
            )
        return _validate_image_b64(mime, data_b64, where=where, max_bytes=max_bytes)
    if (raw_url or "").strip().lower().startswith(("http://", "https://")):
        if not fetch_remote:
            return None
        return fetch_image_from_url(raw_url, where=where, max_bytes=max_bytes, allow_private=allow_private)
    raise BadRequestError(f"image at {where} must be a base64 data: URI or an http(s) URL", param=where)


def parse_openai_file_part(
    part: dict[str, Any],
    *,
    where: str,
    max_image_bytes: int = _DEFAULT_MAX_IMAGE_BYTES,
) -> tuple[str | None, ImageAttachment | None]:
    """解析 OpenAI Chat/Responses 风格的 `file` / `input_file` 分片。"""
    inner = part.get("file") if isinstance(part.get("file"), dict) else part
    filename = str(inner.get("filename") or "").strip()
    if inner.get("file_id"):
        raise BadRequestError(
            f"unsupported file reference by file_id at {where}; this gateway is stateless",
            param=where,
            code="unsupported_content_type",
        )
    file_data = str(inner.get("file_data") or "").strip()
    uri = parse_data_uri(file_data)
    if uri is None:
        raise BadRequestError(
            f"file at {where} must supply file_data as a base64 data: URI",
            param=where,
            code="unsupported_content_type",
        )
    mime, data_b64 = uri
    return decode_base64_part(mime, data_b64, where=where, filename=filename, max_image_bytes=max_image_bytes)


def estimate_text_tokens(text: str) -> int:
    """轻量估算文本 token 数（CJK 约 1.5 字符/token，其余约 4 字符/token）。"""
    if not text:
        return 0
    cjk_count = len(_CJK_PATTERN.findall(text))
    other_count = len(text) - cjk_count
    return max(1, int(cjk_count / 1.5 + other_count / 4.0 + 0.5))


def estimate_image_tokens(count: int) -> int:
    return max(0, int(count)) * _IMAGE_TOKEN_ESTIMATE
