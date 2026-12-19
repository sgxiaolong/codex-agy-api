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

    @staticmethod
    def quota_key(key: str, group: str) -> str:
        # The empty name in agy::gemini distinguishes a host login from a profile named gemini.
        return (key + ("::" if key == "agy" else ":") + group) if group else key

    def group_timers(self, key: str) -> dict[str, float]:
        return {group: round(remaining, 1) for group in ("gemini", "claude_gpt", "default")
                if (remaining := self.remaining(self.quota_key(key, group))) > 0}

    def remaining_for(self, key: str, group: str = "") -> float:
        legacy = self.remaining(key)
        if key.split(":", 1)[0] != "agy":
            return legacy
        all_groups_min = min(self.remaining(self.quota_key(key, scope)) for scope in ("gemini", "claude_gpt"))
        if group == "default":
            # 默认模型未命中明确分组名时，自身冷却或已知全部模型组均耗尽时都应跳过该账号。
            return max(legacy, self.remaining(self.quota_key(key, "default")), all_groups_min)
        if group:
            return max(legacy, self.remaining(self.quota_key(key, group)))
        # 无模型上下文的就绪探测：整号冷却、默认模型组冷却或已知全部模型组均耗尽时均视为冷却。
        return max(legacy, all_groups_min, self.remaining(self.quota_key(key, "default")))

    def mark_exhausted(self, provider: str, retry_after_seconds: float | None = None) -> float:
        key = provider.strip().lower()
        duration = max(1.0, float(retry_after_seconds)) if retry_after_seconds is not None else self._default_seconds
        with self._lock:
            # Concurrent requests can receive different reset hints for the same account.
            now = self._clock()
            duration = max(duration, self._disabled_until.get(key, now) - now)
            self._disabled_until[key] = now + duration
            self._persist_locked()
        logger.warning("Provider '%s' entered quota cooldown for %.1fs", key, duration)
        return duration

    def clear_account(self, account: str) -> bool:
        """Drop legacy account-wide and grouped timers together, including on profile deletion."""
        account = account.strip().lower()
        prefix = account + ("::" if account == "agy" else ":")
        with self._lock:
            keys = [k for k in self._disabled_until if k == account or k.startswith(prefix)]
            if not keys:
                return False
            for key in keys:
                del self._disabled_until[key]
            self._persist_locked()
            return True

    def clear(self, provider: str) -> bool:
        key = provider.strip().lower()
        with self._lock:
            if key not in self._disabled_until:
                return False
            self._disabled_until.pop(key, None)
            self._persist_locked()
            return True

    def clear_all(self, provider: str | None = None) -> list[str]:
        with self._lock:
            cleared = sorted(key for key in self._disabled_until if provider is None or key.split(":", 1)[0] == provider)
            if not cleared:
                return []
            for key in cleared:
                del self._disabled_until[key]
            self._persist_locked()
            return cleared

    def snapshot(self, provider: str | None = None) -> dict[str, float]:
        with self._lock:
            now = self._clock()
            return {
                name: round(until - now, 1)
                for name, until in self._disabled_until.items()
                if until > now and (provider is None or name.split(":", 1)[0] == provider)
            }
