"""Thread-safe daily/7-day request and token usage statistics with optional JSON persistence."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Callable
from uuid import uuid4

logger = logging.getLogger(__name__)
_RETENTION_DAYS = 7


def _empty_bucket() -> dict[str, int]:
    return {"success": 0, "failure": 0, "prompt_tokens": 0, "completion_tokens": 0}


class UsageStatsStore:
    """按 UTC 日期与提供方累计今日及近 7 天请求成败次数与 Token 用量。"""

    def __init__(
        self,
        *,
        state_file: Path | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._state_file = state_file
        self._clock = clock or time.time
        self._lock = Lock()
        self._days: dict[str, dict[str, dict[str, int]]] = self._load()

    def _today_key(self) -> str:
        return datetime.fromtimestamp(self._clock(), timezone.utc).strftime("%Y-%m-%d")

    def _valid_day_keys(self) -> set[str]:
        today = datetime.fromtimestamp(self._clock(), timezone.utc).date()
        return {(today - timedelta(days=offset)).strftime("%Y-%m-%d") for offset in range(_RETENTION_DAYS)}

    def _prune_locked(self) -> None:
        keep = self._valid_day_keys()
        for day in [key for key in self._days if key not in keep]:
            self._days.pop(day, None)

    def _load(self) -> dict[str, dict[str, dict[str, int]]]:
        if self._state_file is None or not self._state_file.is_file():
            return {}
        try:
            payload = json.loads(self._state_file.read_text(encoding="utf-8"))
            raw_days = payload.get("days", {}) if isinstance(payload, dict) else {}
            keep = self._valid_day_keys()
            loaded: dict[str, dict[str, dict[str, int]]] = {}
            for day, providers in raw_days.items():
                if day not in keep or not isinstance(providers, dict):
                    continue
                day_map: dict[str, dict[str, int]] = {}
                for provider, bucket in providers.items():
                    if not isinstance(bucket, dict):
                        continue
                    day_map[str(provider)] = {
                        "success": max(0, int(bucket.get("success") or 0)),
                        "failure": max(0, int(bucket.get("failure") or 0)),
                        "prompt_tokens": max(0, int(bucket.get("prompt_tokens") or 0)),
                        "completion_tokens": max(0, int(bucket.get("completion_tokens") or 0)),
                    }
                if day_map:
                    loaded[day] = day_map
            return loaded
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable usage stats file: %s", exc)
            return {}

    def _persist_locked(self) -> None:
        if self._state_file is None:
            return
        payload = {
            "schema_version": 1,
            "updated_at": datetime.fromtimestamp(self._clock(), timezone.utc).isoformat(),
            "days": self._days,
        }
        tmp = self._state_file.with_name(f".{self._state_file.name}.{uuid4().hex}.tmp")
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._state_file)
        except OSError as exc:
            logger.warning("Could not persist usage stats: %s", exc)
        finally:
            tmp.unlink(missing_ok=True)

    def record(
        self,
        provider: str,
        *,
        success: bool,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        key = provider.strip().lower() or "unknown"
        with self._lock:
            self._prune_locked()
            day = self._today_key()
            providers = self._days.setdefault(day, {})
            bucket = providers.setdefault(key, _empty_bucket())
            if success:
                bucket["success"] += 1
            else:
                bucket["failure"] += 1
            bucket["prompt_tokens"] += max(0, int(prompt_tokens))
            bucket["completion_tokens"] += max(0, int(completion_tokens))
            self._persist_locked()

    @staticmethod
    def _with_totals(bucket: dict[str, int]) -> dict[str, int]:
        return {
            **bucket,
            "requests": bucket["success"] + bucket["failure"],
            "total_tokens": bucket["prompt_tokens"] + bucket["completion_tokens"],
        }

    def snapshot(self, provider: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._prune_locked()
            today_key = self._today_key()
            days = self._days
            if provider is not None:
                days = {
                    date: {k: v for k, v in entries.items() if k.split(":", 1)[0] == provider}
                    for date, entries in days.items()
                }
                days = {date: entries for date, entries in days.items() if entries}
            today_providers = {
                name: self._with_totals(dict(bucket))
                for name, bucket in sorted(days.get(today_key, {}).items())
            }
            rolling_raw: dict[str, dict[str, int]] = {}
            for providers in days.values():
                for name, bucket in providers.items():
                    agg = rolling_raw.setdefault(name, _empty_bucket())
                    for field in ("success", "failure", "prompt_tokens", "completion_tokens"):
                        agg[field] += bucket[field]
            rolling_providers = {
                name: self._with_totals(bucket)
                for name, bucket in sorted(rolling_raw.items())
            }
            total_7d = _empty_bucket()
            for bucket in rolling_raw.values():
                for field in ("success", "failure", "prompt_tokens", "completion_tokens"):
                    total_7d[field] += bucket[field]
            daily = {
                day: {name: self._with_totals(dict(bucket)) for name, bucket in sorted(providers.items())}
                for day, providers in sorted(days.items())
            }
            return {
                "today_utc": today_key,
                "retention_days": _RETENTION_DAYS,
                "today": today_providers,
                "last_7_days": rolling_providers,
                "totals_7_days": self._with_totals(total_7d),
                "daily": daily,
            }
