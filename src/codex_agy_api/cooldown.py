"""Thread-safe per-provider quota cooldown tracker with optional JSON persistence."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Callable
from uuid import uuid4

logger = logging.getLogger(__name__)


class CooldownStore:
    """记录触发配额耗尽的提供方冷却截止时间，冷却期内自动跳过。"""

    def __init__(
        self,
        *,
        state_file: Path | None = None,
        default_cooldown_seconds: float = 3600.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._state_file = state_file
        self._default_seconds = max(1.0, float(default_cooldown_seconds))
        self._clock = clock or time.time
        self._lock = Lock()
        self._disabled_until: dict[str, float] = self._load()

    def _load(self) -> dict[str, float]:
        if self._state_file is None or not self._state_file.is_file():
            return {}
        try:
            payload = json.loads(self._state_file.read_text(encoding="utf-8"))
            providers = payload.get("providers", {}) if isinstance(payload, dict) else {}
            now = self._clock()
            return {
                str(key).strip().lower(): float(item.get("disabled_until_epoch", 0))
                for key, item in providers.items()
                if isinstance(item, dict) and float(item.get("disabled_until_epoch", 0)) > now
            }
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable cooldown state file: %s", exc)
            return {}

    def _persist_locked(self) -> None:
        if self._state_file is None:
            return
        payload = {
            "schema_version": 1,
            "updated_at": datetime.fromtimestamp(self._clock(), timezone.utc).isoformat(),
            "providers": {
                name: {
                    "reason": "quota_exhausted",
                    "disabled_until": datetime.fromtimestamp(until, timezone.utc).isoformat(),
                    "disabled_until_epoch": until,
                }
                for name, until in self._disabled_until.items()
            },
        }
        temporary = self._state_file.with_name(f".{self._state_file.name}.{uuid4().hex}.tmp")
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self._state_file)
        except OSError as exc:
            logger.warning("Could not persist cooldown state: %s", exc)
        finally:
            temporary.unlink(missing_ok=True)

    def remaining(self, provider: str) -> float:
        key = provider.strip().lower()
        with self._lock:
            until = self._disabled_until.get(key, 0.0)
            if not until:
                return 0.0
            delta = until - self._clock()
            if delta <= 0:
                self._disabled_until.pop(key, None)
                self._persist_locked()
                return 0.0
            return delta

    def mark_exhausted(self, provider: str, retry_after_seconds: float | None = None) -> float:
        key = provider.strip().lower()
        duration = max(1.0, float(retry_after_seconds)) if retry_after_seconds is not None else self._default_seconds
        with self._lock:
            self._disabled_until[key] = self._clock() + duration
            self._persist_locked()
        logger.warning("Provider '%s' entered quota cooldown for %.1fs", key, duration)
        return duration

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            now = self._clock()
            return {
                name: round(until - now, 1)
                for name, until in self._disabled_until.items()
                if until > now
            }
