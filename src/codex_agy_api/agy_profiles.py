"""Thread-safe manual manager for isolated AGY profiles (`HOME` + `--gemini-dir`) and official `agy acp --login` wizard.

Zero-credential guarantees:
- Never reads, parses, imports, or writes `antigravity-oauth-token` or any OAuth refresh/access token.
- Never modifies `settings.json`.
- Optional request rotation is handled by the router without modifying the active profile.
- On Windows, `agy.exe` falls back to the OS Credential Manager (`keyring`), so isolated profiles are
  intentionally restricted to Linux / WSL2 / Docker hosts to avoid false isolation.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from codex_agy_api.config import cli_environment
from codex_agy_api.errors import BadRequestError, ConflictError, NotFoundError
from codex_agy_api.process import kill_process_tree, register_process, unregister_process, wait_safely
from codex_agy_api.profiles import normalize_profile_name

logger = logging.getLogger(__name__)

_ALLOWED_PROXY_SCHEMES: frozenset[str] = frozenset({"http", "https", "socks5", "socks5h"})
VALID_AGY_USAGE_GROUPS: frozenset[str] = frozenset({"all", "gemini", "claude"})
_ANSI_PATTERN = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_GOOGLE_AUTH_URL_PATTERN = re.compile(r"https://accounts\.google\.com/\S+")
_LOGIN_SESSION_TTL_SECONDS = 600.0
_MAX_LOGIN_LOG_CHARS = 12_000


def supports_isolated_agy_profiles() -> bool:
    """判断当前平台是否支持基于 `HOME` 的真·AGY 多 Profile 隔离（Windows 下会回退系统 keyring）。"""
    return os.name != "nt"


def windows_isolation_unsupported_message() -> str:
    return (
        "Isolated AGY profiles are only supported on Linux / WSL2 / Docker because `agy.exe` on Windows "
        "reads the shared OS Credential Manager (keyring) even when HOME is overridden."
    )


def build_agy_login_command_hint(profile_name: str) -> str:
    return f"codex-agy-api agy-profiles login {profile_name}"


@dataclass(frozen=True)
class AgyUsageScore:
    """单个 AGY Profile 在指定模型分组下的可用额度评分（仅用于手动切换排序）。"""

    group_name: str
    effective_fraction: float
    remaining_percent: float
    sort_key: tuple[float, float, float, float]
    summary: str


def normalize_agy_usage_group(raw: str | None, *, param: str = "group") -> str:
    cleaned = (raw or "all").strip().lower()
    if cleaned not in VALID_AGY_USAGE_GROUPS:
        raise BadRequestError(
            f"group must be one of: {', '.join(sorted(VALID_AGY_USAGE_GROUPS))}.",
            param=param,
            code="invalid_usage_group",
        )
    return cleaned


def _group_matches_filter(group_name: str, group_filter: str) -> bool:
    if group_filter == "all":
        return True
    lowered = group_name.lower()
    if group_filter == "gemini":
        return "gemini" in lowered
    return "claude" in lowered or "gpt" in lowered


def score_agy_usage(usage: dict[str, Any] | None, *, group: str = "all") -> AgyUsageScore | None:
    """评估官方 `/usage` 结果在目标分组下的剩余可用额度；未登录、未查询或已耗尽返回 `None`。"""
    group_filter = normalize_agy_usage_group(group)
    if not isinstance(usage, dict) or not usage.get("ok") or usage.get("authenticated") is False:
        return None
    raw_groups = usage.get("groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        return None

    matched_scores: list[tuple[str, float, float, float, str]] = []
    for entry in raw_groups:
        if not isinstance(entry, dict):
            continue
        group_name = str(entry.get("name") or "Models").strip() or "Models"
        if not _group_matches_filter(group_name, group_filter):
            continue
        active_fractions: list[float] = []
        h5_frac: float | None = None
        weekly_frac: float | None = None
        parts: list[str] = []
        for bucket in entry.get("buckets") or []:
            if not isinstance(bucket, dict) or bucket.get("disabled"):
                continue
            frac = bucket.get("remaining_fraction")
            if not isinstance(frac, (int, float)):
                continue
            clamped = max(0.0, min(1.0, float(frac)))
            active_fractions.append(clamped)
            window = str(bucket.get("window") or bucket.get("name") or "").strip().lower()
            if "5h" in window or "hour" in window:
                h5_frac = clamped
            elif "week" in window:
                weekly_frac = clamped
            parts.append(f"{bucket.get('window') or bucket.get('name') or 'quota'} {round(clamped * 100.0, 1)}%")
        if not active_fractions:
            continue
        # 同组内任意未禁用窗口耗尽（如 weekly 为 0%）都会阻塞该分组请求，因此取最小剩余比例作为有效余量。
        effective = min(active_fractions)
        matched_scores.append(
            (
                group_name,
                effective,
                h5_frac if h5_frac is not None else effective,
                weekly_frac if weekly_frac is not None else effective,
                " / ".join(parts),
            )
        )

    if not matched_scores:
        return None
    avg_effective = sum(item[1] for item in matched_scores) / len(matched_scores)
    best_name, best_eff, best_h5, best_weekly, best_summary = max(
        matched_scores,
        key=lambda item: (item[1], item[2], item[3], item[0]),
    )
    if best_eff <= 0.001:
        return None
    return AgyUsageScore(
        group_name=best_name,
        effective_fraction=best_eff,
        remaining_percent=round(best_eff * 100.0, 1),
        sort_key=(best_eff, avg_effective, best_h5, best_weekly),
        summary=best_summary,
    )


def normalize_proxy_url(raw: str | None, *, param: str = "proxy_url") -> str:
    """校验并规范化标准 HTTP/HTTPS/SOCKS5 代理地址；空值返回空字符串。"""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    if any(ch.isspace() for ch in cleaned):
        raise BadRequestError("proxy_url must not contain whitespace.", param=param, code="invalid_proxy_url")
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_PROXY_SCHEMES:
        raise BadRequestError(
            f"proxy_url scheme must be one of: {', '.join(sorted(_ALLOWED_PROXY_SCHEMES))}.",
            param=param,
            code="invalid_proxy_url",
        )
    if not parsed.hostname:
        raise BadRequestError("proxy_url must include a valid hostname.", param=param, code="invalid_proxy_url")
    try:
        port = parsed.port
    except ValueError:
        raise BadRequestError("proxy_url contains an invalid port.", param=param, code="invalid_proxy_url") from None
    if port is not None and not (1 <= port <= 65535):
        raise BadRequestError("proxy_url port must be between 1 and 65535.", param=param, code="invalid_proxy_url")
    return cleaned


def mask_proxy_url(proxy_url: str) -> str:
    """脱敏代理地址，隐藏用户名和密码，仅保留 `scheme://host[:port]`。"""
    cleaned = (proxy_url or "").strip()
    if not cleaned:
        return ""
    parsed = urllib.parse.urlparse(cleaned)
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    suffix = f":{port}" if port is not None else ""
    return f"{parsed.scheme.lower()}://{host}{suffix}" if host else ""


def test_proxy_connectivity(proxy_url: str, *, timeout_seconds: float = 8.0) -> dict[str, Any]:
    """基础 TCP 连通性检测（仅确认代理端口可达，不查询外部 IP，不做出口 IP 碰撞检测）。"""
    normalized = normalize_proxy_url(proxy_url)
    if not normalized:
        return {"ok": False, "proxy": "", "latency_ms": None, "error": "No proxy configured for this profile."}
    parsed = urllib.parse.urlparse(normalized)
    host = parsed.hostname or ""
    default_ports = {"http": 80, "https": 443, "socks5": 1080, "socks5h": 1080}
    port = parsed.port or default_ports.get(parsed.scheme.lower(), 1080)
    masked = mask_proxy_url(normalized)
    started = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=max(0.5, float(timeout_seconds))):
            pass
        return {
            "ok": True,
            "proxy": masked,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "error": None,
        }
    except OSError as exc:
        return {
            "ok": False,
            "proxy": masked,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "error": str(exc)[:200],
        }


def build_agy_env(*, profile_home: Path | None = None, proxy_url: str = "") -> dict[str, str]:
    """构造 AGY 子进程环境变量：隔离 HOME、屏蔽 Linux 桌面 D-Bus keyring，并按需注入标准代理。"""
    env = cli_environment()
    if profile_home is not None:
        env["HOME"] = str(profile_home.expanduser())
        # 清空 D-Bus 会话地址，避免 Linux 桌面环境下误读宿主机 gnome-keyring / kwallet。
        env.pop("DBUS_SESSION_BUS_ADDRESS", None)
    if proxy_url.strip():
        px = proxy_url.strip()
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
            env[key] = px
        existing_no_proxy = env.get("NO_PROXY") or env.get("no_proxy") or ""
        if "127.0.0.1" not in existing_no_proxy:
            merged = ",".join(part for part in (existing_no_proxy.strip(","), "127.0.0.1", "localhost") if part)
            env["NO_PROXY"] = merged
            env["no_proxy"] = merged
    return env


def _chmod_owner_only(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def normalize_agy_profile_name(raw_name: str | None, *, param: str = "name") -> str:
    try:
        return normalize_profile_name(raw_name, param=param)
    except BadRequestError as exc:
        raise BadRequestError(
            str(exc).replace("Codex profile", "AGY profile"),
            param=param,
            code="invalid_profile_name",
        ) from None


@dataclass(frozen=True)
class AgyProfile:
    """受托管的命名 AGY Profile 及其独立 `HOME` 目录与可选标准代理。"""

    name: str
    home_dir: Path
    created_at: str
    active: bool
    proxy_url: str = ""

    @property
    def gemini_dir(self) -> Path:
        return self.home_dir / ".gemini"

    @property
    def app_data_dir(self) -> Path:
        return self.home_dir / ".gemini" / "antigravity-cli"

    @property
    def masked_proxy(self) -> str:
        return mask_proxy_url(self.proxy_url)


@dataclass(frozen=True)
class AgyProfileStatus:
    """附带冷却、ACP 运行态与可选官方 `/usage` 额度的 AGY Profile 视图。"""

    profile: AgyProfile
    cooldown_seconds: float = 0.0
    cooldown_groups: dict[str, float] = field(default_factory=dict)
    acp_running: bool = False
    usage: dict[str, Any] | None = None


class AgyProfileStore:
    """持久化管理命名 AGY Profile 目录、可选代理与当前手动选中的活跃 Profile。"""

    def __init__(
        self,
        profiles_dir: Path,
        *,
        state_file: Path | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._profiles_dir = profiles_dir.expanduser()
        self._state_file = (state_file or (self._profiles_dir / ".profiles.json")).expanduser()
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._last_raw: bytes | None = None
        self._profiles: dict[str, dict[str, str]] = {}
        self._active_profile: str | None = None

    @property
    def profiles_dir(self) -> Path:
        return self._profiles_dir

    @property
    def state_file(self) -> Path:
        return self._state_file

    def _now_iso(self) -> str:
        return datetime.fromtimestamp(self._clock(), timezone.utc).isoformat()

    def _safe_profile_dir(self, normalized_name: str) -> Path:
        root = self._profiles_dir.resolve(strict=False)
        candidate = (root / normalized_name).resolve(strict=False)
        if not candidate.is_relative_to(root) or candidate == root:
            raise BadRequestError("Invalid AGY profile directory path.", param="name", code="invalid_profile_name")
        return candidate

    def _sync_locked(self) -> None:
        try:
            raw_bytes = self._state_file.read_bytes()
        except OSError:
            self._last_raw = None
            self._profiles = {}
            self._active_profile = None
            return
        if raw_bytes == self._last_raw:
            return
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable AGY profile state file: %s", exc)
            self._last_raw = raw_bytes
            self._profiles = {}
            self._active_profile = None
            return

        raw_profiles = payload.get("profiles", {}) if isinstance(payload, dict) else {}
        loaded: dict[str, dict[str, str]] = {}
        if isinstance(raw_profiles, dict):
            for raw_name, meta in raw_profiles.items():
                try:
                    name = normalize_agy_profile_name(str(raw_name))
                except BadRequestError:
                    continue
                if isinstance(meta, dict):
                    created_at = str(meta.get("created_at") or "")
                    proxy_raw = str(meta.get("proxy_url") or "")
                    try:
                        proxy_url = normalize_proxy_url(proxy_raw) if proxy_raw else ""
                    except BadRequestError:
                        proxy_url = ""
                else:
                    created_at, proxy_url = "", ""
                loaded[name] = {"created_at": created_at, "proxy_url": proxy_url}

        raw_active = payload.get("active_profile") if isinstance(payload, dict) else None
        active: str | None = None
        if isinstance(raw_active, str) and raw_active.strip():
            try:
                candidate = normalize_agy_profile_name(raw_active)
            except BadRequestError:
                candidate = ""
            if candidate in loaded:
                active = candidate

        self._profiles = loaded
        self._active_profile = active
        self._last_raw = raw_bytes

    def _persist_locked(self) -> None:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "updated_at": self._now_iso(),
            "active_profile": self._active_profile,
            "profiles": {
                name: {
                    "created_at": self._profiles[name]["created_at"],
                    "proxy_url": self._profiles[name].get("proxy_url", ""),
                }
                for name in sorted(self._profiles)
            },
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        temporary = self._state_file.with_name(f".{self._state_file.name}.{uuid4().hex}.tmp")
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_bytes(serialized)
            os.replace(temporary, self._state_file)
            _chmod_owner_only(self._state_file)
            self._last_raw = serialized
        finally:
            temporary.unlink(missing_ok=True)

    def _build_record_locked(self, name: str) -> AgyProfile:
        meta = self._profiles[name]
        return AgyProfile(
            name=name,
            home_dir=self._safe_profile_dir(name),
            created_at=meta["created_at"],
            active=name == self._active_profile,
            proxy_url=meta.get("proxy_url", ""),
        )

    def list_profiles(self) -> list[AgyProfile]:
        with self._lock:
            self._sync_locked()
            return [self._build_record_locked(name) for name in sorted(self._profiles)]

    def get_active_profile(self) -> AgyProfile | None:
        with self._lock:
            self._sync_locked()
            if not self._active_profile or self._active_profile not in self._profiles:
                return None
            record = self._build_record_locked(self._active_profile)
            if not record.home_dir.is_dir():
                return None
            return record

    def get_profile(self, name: str, *, param: str = "name") -> AgyProfile:
        normalized = normalize_agy_profile_name(name, param=param)
        with self._lock:
            self._sync_locked()
            if normalized not in self._profiles:
                raise NotFoundError(
                    f"AGY profile '{normalized}' does not exist.",
                    param=param,
                    code="agy_profile_not_found",
                )
            return self._build_record_locked(normalized)

    def create_profile(self, name: str, *, activate: bool = False, proxy_url: str = "") -> AgyProfile:
        normalized = normalize_agy_profile_name(name)
        normalized_proxy = normalize_proxy_url(proxy_url)
        with self._lock:
            self._sync_locked()
            if normalized in self._profiles:
                raise ConflictError(
                    f"AGY profile '{normalized}' already exists.",
                    param="name",
                    code="agy_profile_exists",
                )
            raw_entry = self._profiles_dir / normalized
            target_dir = self._safe_profile_dir(normalized)
            if raw_entry.is_symlink() or (target_dir.exists() and not target_dir.is_dir()):
                raise ConflictError(
                    f"Cannot create AGY profile '{normalized}': target path is occupied.",
                    param="name",
                    code="agy_profile_exists",
                )
            (target_dir / ".gemini").mkdir(parents=True, exist_ok=True)
            self._profiles[normalized] = {"created_at": self._now_iso(), "proxy_url": normalized_proxy}
            if activate:
                self._active_profile = normalized
            self._persist_locked()
            return self._build_record_locked(normalized)

    def set_proxy(self, name: str, proxy_url: str) -> AgyProfile:
        normalized = normalize_agy_profile_name(name)
        normalized_proxy = normalize_proxy_url(proxy_url)
        with self._lock:
            self._sync_locked()
            if normalized not in self._profiles:
                raise NotFoundError(
                    f"AGY profile '{normalized}' does not exist.",
                    param="name",
                    code="agy_profile_not_found",
                )
            self._profiles[normalized]["proxy_url"] = normalized_proxy
            self._persist_locked()
            return self._build_record_locked(normalized)

    def activate_profile(self, name: str) -> AgyProfile:
        normalized = normalize_agy_profile_name(name)
        with self._lock:
            self._sync_locked()
            if normalized not in self._profiles:
                raise NotFoundError(
                    f"AGY profile '{normalized}' does not exist.",
                    param="name",
                    code="agy_profile_not_found",
                )
            target_dir = self._safe_profile_dir(normalized)
            if not target_dir.is_dir():
                raise NotFoundError(
                    f"AGY profile '{normalized}' directory is missing on disk; recreate it first.",
                    param="name",
                    code="agy_profile_not_found",
                )
            self._active_profile = normalized
            self._persist_locked()
            return self._build_record_locked(normalized)

    def deactivate_profile(self) -> None:
        with self._lock:
            self._sync_locked()
            if self._active_profile is None:
                return
            self._active_profile = None
            self._persist_locked()

    def delete_profile(self, name: str, *, force: bool = False) -> AgyProfile:
        normalized = normalize_agy_profile_name(name)
        with self._lock:
            self._sync_locked()
            if normalized not in self._profiles:
                raise NotFoundError(
                    f"AGY profile '{normalized}' does not exist.",
                    param="name",
                    code="agy_profile_not_found",
                )
            if normalized == self._active_profile and not force:
                raise ConflictError(
                    f"AGY profile '{normalized}' is currently active. Switch/deactivate it first or pass force=true.",
                    param="name",
                    code="agy_profile_active",
                )
            record = self._build_record_locked(normalized)
            raw_entry = self._profiles_dir / normalized
            if raw_entry.is_symlink():
                raw_entry.unlink()
            elif record.home_dir.is_dir():
                shutil.rmtree(record.home_dir, ignore_errors=True)
            self._profiles.pop(normalized, None)
            if self._active_profile == normalized:
                self._active_profile = None
            self._persist_locked()
            return AgyProfile(
                name=record.name,
                home_dir=record.home_dir,
                created_at=record.created_at,
                active=False,
                proxy_url="",
            )


class AgyLoginSession:
    """运行官方 `agy acp --login` 的交互式登录会话（不读写任何 token 文件，不保存授权码）。"""

    def __init__(
        self,
        *,
        executable: str,
        profile: AgyProfile,
        popen_factory: Callable[..., subprocess.Popen[Any]] | None = None,
        use_pty: bool | None = None,
        on_authorized: Callable[[str], None] | None = None,
    ) -> None:
        self.profile_name = profile.name
        self._on_authorized = on_authorized
        self.started_at = time.time()
        self._lock = threading.Lock()
        self._buffer = ""
        self._auth_url = ""
        self._done = False
        self._returncode: int | None = None
        self._master_fd: int | None = None
        self._work_dir = Path(tempfile.mkdtemp(prefix="codex-agy-login-"))
        profile.gemini_dir.mkdir(parents=True, exist_ok=True)
        command = [
            executable,
            "acp",
            "--login",
            "--gemini-dir",
            str(profile.gemini_dir),
            "--disable-telemetry",
        ]
        env = build_agy_env(profile_home=profile.home_dir, proxy_url=profile.proxy_url)
        popen = popen_factory or subprocess.Popen
        want_pty = (os.name != "nt") if use_pty is None else bool(use_pty)

        if want_pty:
            import pty  # POSIX only

            master_fd, slave_fd = pty.openpty()
            try:
                self._process = popen(
                    command,
                    cwd=self._work_dir,
                    env=env,
                    stdin=slave_fd,
                    stdout=slave_fd,
                    stderr=slave_fd,
                    close_fds=True,
                    start_new_session=True,
                )
            finally:
                os.close(slave_fd)
            self._master_fd = master_fd
        else:
            self._process = popen(
                command,
                cwd=self._work_dir,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                shell=False,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        register_process(self._process)
        self._reader = threading.Thread(target=self._read_loop, daemon=True, name=f"agy-login-{profile.name}")
        self._reader.start()

    def _consume_text(self, chunk: str) -> None:
        cleaned = _ANSI_PATTERN.sub("", chunk)
        with self._lock:
            self._buffer = (self._buffer + cleaned)[-_MAX_LOGIN_LOG_CHARS:]
            if not self._auth_url:
                match = _GOOGLE_AUTH_URL_PATTERN.search(self._buffer)
                if match:
                    self._auth_url = match.group(0).rstrip(").,;\"'")

    def _read_loop(self) -> None:
        try:
            if self._master_fd is not None:
                import select

                while True:
                    ready, _, _ = select.select([self._master_fd], [], [], 0.5)
                    if ready:
                        try:
                            data = os.read(self._master_fd, 4096)
                        except OSError:
                            break
                        if not data:
                            break
                        self._consume_text(data.decode("utf-8", errors="replace"))
                    elif self._process.poll() is not None:
                        break
            else:
                stdout = self._process.stdout
                assert stdout is not None
                # BufferedReader.read(n) 会阻塞等待凑满 n 字节或 EOF，需改用 read1 以在官方向 stdout flush 链接后立刻返回。
                read_chunk = getattr(stdout, "read1", stdout.read)
                for raw in iter(lambda: read_chunk(4096), b""):
                    if not raw:
                        break
                    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                    self._consume_text(text)
        except (OSError, ValueError):
            pass
        finally:
            wait_safely(self._process, timeout=1.0)
            unregister_process(self._process)
            result = self._process.poll()
            try:
                # Authorization may finish after the HTTP handler returns. Invalidate
                # the previous evidence exactly once, before exposing completion.
                if result == 0 and self._on_authorized:
                    self._on_authorized(self.profile_name)
            finally:
                with self._lock:
                    self._returncode = result
                    self._done = True

    def send_code(self, code_or_url: str) -> None:
        payload = (code_or_url or "").strip()
        if not payload or "\n" in payload or "\r" in payload:
            raise BadRequestError("Authorization code or callback URL must be a single non-empty line.", param="code")
        with self._lock:
            if self._done:
                raise ConflictError("Login session has already finished; start a new one.")
        if self._master_fd is not None:
            os.write(self._master_fd, (payload + "\r").encode("utf-8"))
        else:
            assert self._process.stdin is not None
            self._process.stdin.write((payload + "\n").encode("utf-8"))
            self._process.stdin.flush()

    def status(self) -> dict[str, Any]:
        with self._lock:
            tail = self._buffer[-800:].strip()
            return {
                "profile": self.profile_name,
                "active": not self._done,
                "auth_url": self._auth_url,
                "done": self._done,
                "returncode": self._returncode,
                "elapsed_seconds": round(time.time() - self.started_at, 1),
                "output_tail": tail,
            }

    def close(self) -> None:
        kill_process_tree(self._process)
        wait_safely(self._process, timeout=3.0)
        if self._master_fd is not None:
            try:
                os.close(self._master_fd)
            except OSError:
                pass
            self._master_fd = None
        for stream in (self._process.stdin, self._process.stdout, self._process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        unregister_process(self._process)
        self._reader.join(timeout=1.0)
        shutil.rmtree(self._work_dir, ignore_errors=True)
        with self._lock:
            self._done = True


class AgyLoginManager:
    """管理 Web 面板发起的官方 `agy acp --login` 会话生命周期（含超时回收）。"""

    def __init__(
        self,
        *,
        executable_resolver: Callable[[], str],
        popen_factory: Callable[..., subprocess.Popen[Any]] | None = None,
        use_pty: bool | None = None,
    ) -> None:
        self._resolve_executable = executable_resolver
        self._popen_factory = popen_factory
        self._use_pty = use_pty
        self.on_authorized: Callable[[str], None] | None = None
        self._lock = threading.Lock()
        self._sessions: dict[str, AgyLoginSession] = {}

    def _prune_expired_locked(self) -> None:
        now = time.time()
        expired = [name for name, sess in self._sessions.items() if now - sess.started_at > _LOGIN_SESSION_TTL_SECONDS]
        for name in expired:
            self._sessions.pop(name).close()

    def active_profiles(self) -> list[str]:
        with self._lock:
            now = time.time()
            return [name for name, session in self._sessions.items()
                    if now - session.started_at <= _LOGIN_SESSION_TTL_SECONDS and session.status()["active"]]

    def start(self, profile: AgyProfile, *, wait_url_seconds: float = 12.0) -> dict[str, Any]:
        executable = self._resolve_executable()
        with self._lock:
            self._prune_expired_locked()
            old = self._sessions.pop(profile.name, None)
            if old is not None:
                old.close()
            session = AgyLoginSession(
                executable=executable,
                profile=profile,
                popen_factory=self._popen_factory,
                use_pty=self._use_pty,
                on_authorized=self.on_authorized,
            )
            self._sessions[profile.name] = session
        deadline = time.monotonic() + max(0.2, float(wait_url_seconds))
        while time.monotonic() < deadline:
            snap = session.status()
            if snap["auth_url"] or snap["done"]:
                return snap
            time.sleep(0.2)
        return session.status()

    def status(self, profile_name: str) -> dict[str, Any]:
        with self._lock:
            self._prune_expired_locked()
            session = self._sessions.get(profile_name)
        if session is None:
            return {"profile": profile_name, "active": False, "auth_url": "", "done": False, "returncode": None, "output_tail": ""}
        return session.status()

    def finish(self, profile_name: str, code_or_url: str, *, wait_seconds: float = 15.0) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(profile_name)
        if session is None:
            raise NotFoundError(f"No active login session for AGY profile '{profile_name}'.", param="name")
        session.send_code(code_or_url)
        deadline = time.monotonic() + max(0.2, float(wait_seconds))
        while time.monotonic() < deadline:
            snap = session.status()
            if snap["done"]:
                break
            time.sleep(0.2)
        return session.status()

    def cancel(self, profile_name: str) -> bool:
        with self._lock:
            session = self._sessions.pop(profile_name, None)
        if session is None:
            return False
        session.close()
        return True

    def close_all(self) -> None:
        with self._lock:
            items = list(self._sessions.values())
            self._sessions.clear()
        for session in items:
            session.close()
