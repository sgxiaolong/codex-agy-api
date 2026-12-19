"""Selective retention cleanup for AGY local conversation artifacts created by this gateway."""
from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Callable
from uuid import uuid4

logger = logging.getLogger(__name__)
_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_ARTIFACT_SUBDIRS: tuple[str, ...] = ("conversations", "brain", "implicit", "annotations")


def default_agy_app_data_dir() -> Path:
    return Path.home() / ".gemini" / "antigravity-cli"


class AgySessionTracker:
    """仅追踪并清理本网关自己创建的过期 AGY 会话目录/文件，绝不误删宿主机用户的个人对话。"""

    def __init__(
        self,
        *,
        app_data_dir: Path | None = None,
        state_file: Path | None = None,
        retention_hours: float = 6.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._app_data_dir = (app_data_dir or default_agy_app_data_dir()).expanduser()
        self._state_file = state_file
        self._retention_seconds = max(0.0, float(retention_hours)) * 3600.0
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._sessions: dict[str, float] = self._load()

    @property
    def enabled(self) -> bool:
        return self._retention_seconds > 0

    def _load(self) -> dict[str, float]:
        if self._state_file is None or not self._state_file.is_file():
            return {}
        try:
            payload = json.loads(self._state_file.read_text(encoding="utf-8"))
            raw = payload.get("sessions", {}) if isinstance(payload, dict) else {}
            return {
                str(sid): float(ts)
                for sid, ts in raw.items()
                if _SESSION_ID_PATTERN.fullmatch(str(sid)) and float(ts) > 0
            }
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable AGY session tracker file: %s", exc)
            return {}

    def _persist_locked(self) -> None:
        if self._state_file is None:
            return
        tmp = self._state_file.with_name(f".{self._state_file.name}.{uuid4().hex}.tmp")
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(
                json.dumps({"schema_version": 1, "sessions": self._sessions}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self._state_file)
        except OSError as exc:
            logger.warning("Could not persist AGY session tracker file: %s", exc)
        finally:
            tmp.unlink(missing_ok=True)

    def record_session(self, session_id: str) -> None:
        if not self.enabled or not _SESSION_ID_PATTERN.fullmatch(session_id or ""):
            return
        with self._lock:
            self._sessions[session_id] = self._clock()
            self._persist_locked()

    def _delete_session_artifacts(self, session_id: str) -> int:
        removed = 0
        for sub in _ARTIFACT_SUBDIRS:
            directory = self._app_data_dir / sub
            if not directory.is_dir():
                continue
            try:
                entries = [entry for entry in directory.iterdir() if entry.name.startswith(session_id)]
            except OSError:
                continue
            for entry in entries:
                try:
                    if entry.is_symlink() or entry.is_file():
                        entry.unlink(missing_ok=True)
                    elif entry.is_dir():
                        shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
                except OSError:
                    pass
        return removed

    def cleanup_expired(self) -> int:
        """删除早于保留期的受追踪会话产物，返回被清理的会话数。"""
        if not self.enabled:
            return 0
        cutoff = self._clock() - self._retention_seconds
        with self._lock:
            expired = [sid for sid, ts in self._sessions.items() if ts <= cutoff]
        if not expired:
            return 0
        for sid in expired:
            self._delete_session_artifacts(sid)
        with self._lock:
            for sid in expired:
                if self._sessions.get(sid, float("inf")) <= cutoff:
                    self._sessions.pop(sid, None)
            self._persist_locked()
        logger.info("Cleaned up %d expired AGY gateway session(s)", len(expired))
        return len(expired)
