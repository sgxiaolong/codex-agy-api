"""Unified provider exceptions, OpenAI error envelopes, and quota/reset parsing."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any


QUOTA_MARKERS: tuple[str, ...] = (
    "rate limit",
    "rate_limit",
    "quota exceeded",
    "quota will reset",
    "usage limit",
    "usage_limit_exceeded",
    "too many requests",
    "exhausted your capacity",
    "resource_exhausted",
    "insufficient_quota",
)
AUTH_MARKERS: tuple[str, ...] = (
    "not logged in",
    "login required",
    "authentication required",
    "authentication failed",
    "unauthorized",
    "unauthenticated",
    "invalid_grant",
    "invalid_api_key",
    "codex login",
    "you are not logged into antigravity",
    "error getting token source",
    "token expired",
    "refresh_token",
    "re-authenticate",
)
CONFIG_MARKERS: tuple[str, ...] = (
    "unsupported model",
    "model is not supported",
    "model not found",
    "invalid model selection",
    "not recognized as a known model",
    "does not exist",
    "invalid request",
    "not available on your account",
    "image_generation is disabled",
    "image generation is unavailable",
)
TRANSIENT_MARKERS: tuple[str, ...] = (
    "connection reset",
    "connection refused",
    "connection closed",
    "network error",
    "temporarily unavailable",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "stream disconnected",
    "stream closed",
    "unexpected eof",
)

# 仅把带明确 HTTP/配额语义的 429 视为限流，避免误匹配时间戳或请求 ID 中的数字。
QUOTA_HTTP_STATUS_PATTERN = re.compile(
    r"(?:\b429\b[^\r\n]{0,120}(?:too many requests|resource[_\s-]?exhausted|quota|rate limit)|"
    r"(?:http|status|error(?:\s+code)?)\s*[:=()]?\s*429\b)",
    re.IGNORECASE,
)
AUTH_HTTP_STATUS_PATTERN = re.compile(
    r"(?:http|status|error(?:\s+code)?)\s*[:=()]?\s*(?:401|403)\b",
    re.IGNORECASE,
)
TRANSIENT_HTTP_STATUS_PATTERN = re.compile(
    r"(?:http|status|error(?:\s+code)?)\s*[:=()]?\s*5\d\d\b",
    re.IGNORECASE,
)


class ProviderError(RuntimeError):
    """Base error raised by a CLI backend or router."""

    http_status: int = 502
    error_type: str = "upstream_error"
    error_code: str = "provider_error"

    def __init__(self, message: str, *, provider: str | None = None):
        super().__init__(message)
        self.provider = provider


class ProviderQuotaExceededError(ProviderError):
    """Upstream explicitly reported rate-limit or quota exhaustion (eligible for failover)."""

    http_status = 429
    error_type = "rate_limit_error"
    error_code = "rate_limit_exceeded"

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        retry_after_seconds: float | None = None,
    ):
        super().__init__(message, provider=provider)
        self.retry_after_seconds = retry_after_seconds


class ProviderAuthenticationError(ProviderError):
    """CLI login session is missing or invalid."""

    http_status = 502
    error_type = "authentication_error"
    error_code = "provider_not_authenticated"


class ProviderVerificationRequiredError(ProviderAuthenticationError):
    """Account must complete upstream verification (e.g. Google verify-account prompt)."""

    error_code = "account_verification_required"


class ProviderContentBlockedError(ProviderError):
    """Prompt or reply was rejected by the upstream safety/prompt filter."""

    http_status = 400
    error_type = "invalid_request_error"
    error_code = "content_policy_violation"


class ProviderConfigurationError(ProviderError):
    """Invalid model, unsupported option, or missing CLI executable."""

    http_status = 400
    error_type = "invalid_request_error"
    error_code = "provider_configuration_error"


class ProviderTimeoutError(ProviderError):
    """CLI invocation exceeded its timeout budget."""

    http_status = 504
    error_type = "timeout_error"
    error_code = "provider_timeout"


class ProviderTransientError(ProviderError):
    """Temporary upstream network or 5xx failure."""

    http_status = 503
    error_type = "server_error"
    error_code = "provider_unavailable"


class QueueTimeoutError(ProviderError):
    """Request could not acquire an execution slot before timing out; no CLI was started."""

    http_status = 503
    error_type = "server_error"
    error_code = "queue_timeout"


class BadRequestError(ProviderError):
    """Caller supplied an invalid OpenAI-compatible request parameter."""

    http_status = 400
    error_type = "invalid_request_error"
    error_code = "invalid_request"

    def __init__(self, message: str, *, param: str | None = None, code: str = "invalid_request"):
        super().__init__(message)
        self.param = param
        self.error_code = code


class NotFoundError(ProviderError):
    """Requested resource (such as a named Codex profile) does not exist."""

    http_status = 404
    error_type = "invalid_request_error"
    error_code = "not_found"

    def __init__(self, message: str, *, param: str | None = None, code: str = "not_found"):
        super().__init__(message)
        self.param = param
        self.error_code = code


class ConflictError(ProviderError):
    """Requested state transition conflicts with existing resource state."""

    http_status = 409
    error_type = "invalid_request_error"
    error_code = "conflict"

    def __init__(self, message: str, *, param: str | None = None, code: str = "conflict"):
        super().__init__(message)
        self.param = param
        self.error_code = code


def openai_error_payload(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build a standard OpenAI-compatible JSON error envelope."""
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


def parse_agy_error(text: str) -> dict[str, Any] | None:
    """从 agy 诊断文本中解析结构化 `AGY_ERROR: {...}` 对象。"""
    if not text:
        return None
    marker = "AGY_ERROR:"
    offset = 0
    decoder = json.JSONDecoder()
    while True:
        pos = text.find(marker, offset)
        if pos < 0:
            return None
        brace = text.find("{", pos + len(marker))
        if brace < 0:
            return None
        try:
            parsed, _ = decoder.raw_decode(text, idx=brace)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
        offset = pos + len(marker)


def parse_reset_cooldown_seconds(text: str) -> float | None:
    """从报错文本中提取配额重置等待秒数（支持 structured retry_after、相对时长与 ISO 时间）。"""
    if not text:
        return None

    structured = parse_agy_error(text)
    if structured and "retry_after" in structured:
        try:
            value = float(structured["retry_after"])
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass

    relative = re.search(
        r"(?:quota\s+will\s+reset|quota\s+resets?|resets?|retry|backoff)\s+(?:in|after)\s+([0-9a-zA-Z\s]+)",
        text,
        re.IGNORECASE,
    )
    if relative:
        phrase = relative.group(1).lower().strip()
        total = 0.0
        matched = False
        for pattern, factor in (
            (r"(\d+(?:\.\d+)?)\s*(?:days?|d)(?=[0-9\s.,;:]|$)", 86400.0),
            (r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)(?=[0-9\s.,;:]|$)", 3600.0),
            (r"(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|m)(?=[0-9\s.,;:]|$)", 60.0),
            (r"(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)(?=[0-9\s.,;:]|$)", 1.0),
        ):
            hit = re.search(pattern, phrase)
            if hit:
                total += float(hit.group(1)) * factor
                matched = True
        if not matched:
            bare = re.match(r"^(\d+(?:\.\d+)?)\b", phrase)
            if bare:
                total = float(bare.group(1))
                matched = True
        if matched and total > 0:
            return total

    iso_hit = re.search(
        r"(?:reset|retry)\s+(?:at|time)\s*[:=]?\s*"
        r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})?)",
        text,
        re.IGNORECASE,
    )
    if iso_hit:
        try:
            target = datetime.fromisoformat(iso_hit.group(1).replace("Z", "+00:00"))
            delta = (target - datetime.now(timezone.utc)).total_seconds()
            if delta > 0:
                return delta
        except (TypeError, ValueError):
            pass

    return None


def is_quota_message(text: str) -> bool:
    raw = str(text or "")
    lowered = raw.lower()
    return any(marker in lowered for marker in QUOTA_MARKERS) or bool(QUOTA_HTTP_STATUS_PATTERN.search(raw))


def is_auth_message(text: str) -> bool:
    raw = str(text or "")
    lowered = raw.lower()
    return any(marker in lowered for marker in AUTH_MARKERS) or bool(AUTH_HTTP_STATUS_PATTERN.search(raw))


def is_config_message(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(marker in lowered for marker in CONFIG_MARKERS)


def is_transient_message(text: str) -> bool:
    raw = str(text or "")
    lowered = raw.lower()
    return any(marker in lowered for marker in TRANSIENT_MARKERS) or bool(
        TRANSIENT_HTTP_STATUS_PATTERN.search(raw)
    )


# Antigravity 在 ACP / headless 模式下常把审核拦截、账号验证或上游报错当成普通正文返回。
# 仅匹配正文开头或完整警告前缀，避免误伤正常回答中恰好讨论 429 或 `⚠` 的内容。
_AGY_SOFT_ERROR_HEAD_CHARS = 600
_AGY_SOFT_ERROR_PREFIXES: tuple[str, ...] = (
    "⚠",
    "the prompt could not be submitted",
    "your prompt contains sensitive words",
    "prompt contains sensitive words",
    "verification required",
    "verify your account",
)
_AGY_VERIFY_PATTERN = re.compile(
    r"^\s*⚠?\s*verification required\s*$|verify your account to continue|not eligible for antigravity",
    re.IGNORECASE | re.MULTILINE,
)
_AGY_BLOCK_PATTERN = re.compile(
    r"^\s*the prompt could not be submitted|generative ai prohibited use policy|prompt contains sensitive words",
    re.IGNORECASE,
)
_AGY_SAFETY_PATTERN = re.compile(r"\b(?:safety|blocked|prohibited|recitation)\b", re.IGNORECASE)
_AGY_API_ERROR_PATTERN = re.compile(
    r"^\s*⚠\s*(?:api error \(attempt \d+\):\s*([^\n]+)\n|agent execution terminated due to error)",
    re.IGNORECASE,
)
_AGY_LICENSE_PATTERN = re.compile(r"do not have a valid license|\(#3501\)", re.IGNORECASE)
_AGY_DISABLED_PATTERN = re.compile(
    r"service has been disabled in this account|violation of terms of service|account has been (?:disabled|suspended)",
    re.IGNORECASE,
)
_AGY_INDIVIDUAL_QUOTA_PATTERN = re.compile(
    r"individual quota reached|upgrade your subscription to increase your limits",
    re.IGNORECASE,
)
_AGY_CAPACITY_PATTERN = re.compile(
    r"model[_ -]?capacity[_ -]?exhausted|selected model is at capacity|no available (?:model )?instances|overloaded",
    re.IGNORECASE,
)


def could_be_agy_soft_error(text: str) -> bool:
    """判断流式开头是否仍可能是 AGY 固定软错误前缀；不匹配时可立即零延迟放行首块。"""
    stripped = text.lstrip().lower()
    if not stripped:
        return True
    return any(stripped.startswith(prefix) or prefix.startswith(stripped) for prefix in _AGY_SOFT_ERROR_PREFIXES)


def _classify_agy_status_detail(detail: str, *, prefix: str, provider: str) -> ProviderError:
    excerpt = detail.strip()[:300]
    if _AGY_LICENSE_PATTERN.search(detail):
        err = ProviderAuthenticationError(f"{prefix}: {excerpt}", provider=provider)
        err.error_code = "license_required"
        return err
    if _AGY_DISABLED_PATTERN.search(detail):
        err = ProviderAuthenticationError(f"{prefix}: {excerpt}", provider=provider)
        err.error_code = "account_disabled"
        return err
    if _AGY_VERIFY_PATTERN.search(detail):
        return ProviderVerificationRequiredError(f"{prefix}: {excerpt}", provider=provider)
    if _AGY_INDIVIDUAL_QUOTA_PATTERN.search(detail) or is_quota_message(detail) or _AGY_CAPACITY_PATTERN.search(detail):
        return ProviderQuotaExceededError(
            f"{prefix}: {excerpt}",
            provider=provider,
            retry_after_seconds=parse_reset_cooldown_seconds(detail),
        )
    if is_auth_message(detail) or "invalid_grant" in detail.lower() or "unauthenticated" in detail.lower():
        return ProviderAuthenticationError(f"{prefix}: {excerpt}", provider=provider)
    if _AGY_SAFETY_PATTERN.search(detail):
        return ProviderContentBlockedError(f"{prefix}: {excerpt}", provider=provider)
    if is_config_message(detail) or "unknown model" in detail.lower():
        return ProviderConfigurationError(f"{prefix}: {excerpt}", provider=provider)
    if is_transient_message(detail):
        return ProviderTransientError(f"{prefix}: {excerpt}", provider=provider)
    return ProviderError(f"{prefix}: {excerpt}", provider=provider)


def detect_agy_soft_error(text: str, *, provider: str = "agy", final: bool = True) -> ProviderError | None:
    """识别 AGY 当作正常文本返回的软错误（审核拦截、验证要求、配额/上游 API 错误、⚠ 状态行）。

    流式接收中传入 `final=False`：若仅收到以 `⚠` 开头的半行且尚未换行，返回 `None` 继续等待整行，
    避免把单个 `⚠` 或尚未传完的 `retry after ...` 提前误判为未知通用错误。
    """
    if not text:
        return None
    head = text[:_AGY_SOFT_ERROR_HEAD_CHARS]
    if _AGY_BLOCK_PATTERN.search(head):
        return ProviderContentBlockedError(
            f"AGY blocked the prompt: {head.strip()[:250]}",
            provider=provider,
        )
    if _AGY_VERIFY_PATTERN.search(head):
        return ProviderVerificationRequiredError(
            f"AGY account verification required: {head.strip()[:200]}",
            provider=provider,
        )
    if _AGY_INDIVIDUAL_QUOTA_PATTERN.search(head):
        if not final and "\n" not in head and len(head) < 200:
            return None
        return ProviderQuotaExceededError(
            f"AGY quota reached: {head.strip()[:250]}",
            provider=provider,
            retry_after_seconds=parse_reset_cooldown_seconds(head),
        )
    api_error = _AGY_API_ERROR_PATTERN.search(head)
    if api_error:
        detail = (api_error.group(1) or "agent execution terminated due to error").strip()
        return _classify_agy_status_detail(detail, prefix="AGY upstream error", provider=provider)
    stripped = head.lstrip()
    if stripped.startswith("⚠"):
        if not final and "\n" not in stripped and len(stripped) < _AGY_SOFT_ERROR_HEAD_CHARS:
            return None
        return _classify_agy_status_detail(stripped.strip(), prefix="AGY status message", provider=provider)
    return None
