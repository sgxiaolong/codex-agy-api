"""Thread-safe manual manager for isolated Codex `CODEX_HOME` profiles.

There is intentionally no built-in default profile and no fallback to `~/.codex`.
Callers must explicitly create a named profile before a `CODEX_HOME` directory is
created. Optional request rotation in the router leaves the manual selection unchanged.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable
from uuid import uuid4

from codex_agy_api.errors import BadRequestError, ConflictError, NotFoundError

logger = logging.getLogger(__name__)

_PROFILE_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_RESERVED_PROFILE_NAMES: frozenset[str] = frozenset(
    {
        "active",
        "deactivate",
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


def normalize_profile_name(raw_name: str | None, *, param: str = "name") -> str:
    """校验并归一化 Profile 名称（统一小写，防止路径穿越与 Windows 大小写冲突）。"""
    normalized = (raw_name or "").strip().lower()
    if not normalized:
        raise BadRequestError("Codex profile name must not be empty.", param=param, code="invalid_profile_name")
    if not _PROFILE_NAME_PATTERN.fullmatch(normalized):
        raise BadRequestError(
            "Codex profile name must be 1-64 chars, start with a letter or digit, "
            "and contain only letters, digits, '.', '_', or '-'.",
            param=param,
            code="invalid_profile_name",
        )
    if normalized in _RESERVED_PROFILE_NAMES or normalized.endswith(".") or normalized.endswith(" "):
        raise BadRequestError(
            f"Codex profile name '{normalized}' is reserved.",
            param=param,
            code="invalid_profile_name",
        )
    return normalized


def build_login_command_hint(profile_name: str) -> str:
    """返回使用官方 `codex login` 为指定 Profile 完成登录的 CLI 命令提示。"""
    return f"codex-agy-api profiles login {profile_name}"


@dataclass(frozen=True)
class CodexProfile:
    """受托管的命名 Codex Profile 及其独立 `CODEX_HOME` 目录。"""

    name: str
    codex_home: Path
    created_at: str
    active: bool


@dataclass(frozen=True)
class CodexProfileStatus:
    """附带只读登录检测与冷却信息的 Profile 视图。"""

    profile: CodexProfile
    logged_in: bool | None = None
    login_status: str | None = None
    cooldown_seconds: float = 0.0


class CodexProfileStore:
    """持久化管理命名 Codex Profile 目录与当前手动选中的活跃 Profile。"""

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
        self._lock = Lock()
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
        # 使用 resolve + is_relative_to 防止符号链接或异常路径逃逸出托管根目录。
        root = self._profiles_dir.resolve(strict=False)
        candidate = (root / normalized_name).resolve(strict=False)
        if not candidate.is_relative_to(root) or candidate == root:
            raise BadRequestError("Invalid Codex profile directory path.", param="name", code="invalid_profile_name")
        return candidate

    def _sync_locked(self) -> None:
        """若状态文件被其他进程（如 CLI）更新，则按文件内容自动重载，避免 Windows 时间戳精度漏检。"""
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
            logger.warning("Ignoring unreadable Codex profile state file: %s", exc)
            self._last_raw = raw_bytes
            self._profiles = {}
            self._active_profile = None
            return

        raw_profiles = payload.get("profiles", {}) if isinstance(payload, dict) else {}
        loaded: dict[str, dict[str, str]] = {}
        if isinstance(raw_profiles, dict):
            for raw_name, meta in raw_profiles.items():
                try:
                    name = normalize_profile_name(str(raw_name))
                except BadRequestError:
                    continue
                created_at = str(meta.get("created_at") or "") if isinstance(meta, dict) else ""
                loaded[name] = {"created_at": created_at}

        raw_active = payload.get("active_profile") if isinstance(payload, dict) else None
        active: str | None = None
        if isinstance(raw_active, str) and raw_active.strip():
            try:
                candidate = normalize_profile_name(raw_active)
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
            "profiles": {name: {"created_at": self._profiles[name]["created_at"]} for name in sorted(self._profiles)},
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        temporary = self._state_file.with_name(f".{self._state_file.name}.{uuid4().hex}.tmp")
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_bytes(serialized)
            os.replace(temporary, self._state_file)
            self._last_raw = serialized
        finally:
            temporary.unlink(missing_ok=True)

    def _build_record_locked(self, name: str) -> CodexProfile:
        return CodexProfile(
            name=name,
            codex_home=self._safe_profile_dir(name),
            created_at=self._profiles[name]["created_at"],
            active=name == self._active_profile,
        )

    def list_profiles(self) -> list[CodexProfile]:
        with self._lock:
            self._sync_locked()
            return [self._build_record_locked(name) for name in sorted(self._profiles)]

    def get_active_profile(self) -> CodexProfile | None:
        with self._lock:
            self._sync_locked()
            if not self._active_profile or self._active_profile not in self._profiles:
                return None
            record = self._build_record_locked(self._active_profile)
            if not record.codex_home.is_dir():
                return None
            return record

    def get_profile(self, name: str, *, param: str = "name") -> CodexProfile:
        normalized = normalize_profile_name(name, param=param)
        with self._lock:
            self._sync_locked()
            if normalized not in self._profiles:
                raise NotFoundError(
                    f"Codex profile '{normalized}' does not exist.",
                    param=param,
                    code="codex_profile_not_found",
                )
            return self._build_record_locked(normalized)

    def create_profile(self, name: str, *, activate: bool = False) -> CodexProfile:
        normalized = normalize_profile_name(name)
        with self._lock:
            self._sync_locked()
            if normalized in self._profiles:
                raise ConflictError(
                    f"Codex profile '{normalized}' already exists.",
                    param="name",
                    code="codex_profile_exists",
                )
            raw_entry = self._profiles_dir / normalized
            target_dir = self._safe_profile_dir(normalized)
            if raw_entry.is_symlink() or (target_dir.exists() and not target_dir.is_dir()):
                raise ConflictError(
                    f"Cannot create Codex profile '{normalized}': target path is occupied.",
                    param="name",
                    code="codex_profile_exists",
                )
            # 仅在显式创建 Profile 时生成对应的 CODEX_HOME 目录。
            target_dir.mkdir(parents=True, exist_ok=True)
            self._profiles[normalized] = {"created_at": self._now_iso()}
            if activate:
                self._active_profile = normalized
            self._persist_locked()
            return self._build_record_locked(normalized)

    def activate_profile(self, name: str) -> CodexProfile:
        normalized = normalize_profile_name(name)
        with self._lock:
            self._sync_locked()
            if normalized not in self._profiles:
                raise NotFoundError(
                    f"Codex profile '{normalized}' does not exist.",
                    param="name",
                    code="codex_profile_not_found",
                )
            target_dir = self._safe_profile_dir(normalized)
            if not target_dir.is_dir():
                raise NotFoundError(
                    f"Codex profile '{normalized}' directory is missing on disk; recreate it first.",
                    param="name",
                    code="codex_profile_not_found",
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

    def delete_profile(self, name: str, *, force: bool = False) -> CodexProfile:
        normalized = normalize_profile_name(name)
        with self._lock:
            self._sync_locked()
            if normalized not in self._profiles:
                raise NotFoundError(
                    f"Codex profile '{normalized}' does not exist.",
                    param="name",
                    code="codex_profile_not_found",
                )
            if normalized == self._active_profile and not force:
                raise ConflictError(
                    f"Codex profile '{normalized}' is currently active. Switch/deactivate it first or pass force=true.",
                    param="name",
                    code="codex_profile_active",
                )
            record = self._build_record_locked(normalized)
            target_dir = record.codex_home
            raw_entry = self._profiles_dir / normalized
            if raw_entry.is_symlink():
                raw_entry.unlink()
            elif target_dir.is_dir():
                shutil.rmtree(target_dir)
            self._profiles.pop(normalized, None)
            if self._active_profile == normalized:
                self._active_profile = None
            self._persist_locked()
            return CodexProfile(
                name=record.name,
                codex_home=record.codex_home,
                created_at=record.created_at,
                active=False,
            )
