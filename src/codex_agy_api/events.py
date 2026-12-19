"""In-memory ring buffer of recent operational events for the Web management panel."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal

EventLevel = Literal["info", "warning", "error"]


@dataclass(frozen=True)
class EventRecord:
    id: int
    timestamp: str
    epoch: float
    level: EventLevel
    category: str
    message: str
    detail: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "timestamp": self.timestamp,
            "level": self.level,
            "category": self.category,
            "message": self.message,
        }
        if self.detail:
            payload["detail"] = self.detail
        return payload


class EventLog:
    """线程安全环形事件缓冲，仅保留最近 N 条精简运维事件，不记录凭据或完整正文。"""

    def __init__(self, *, max_entries: int = 200, clock: Callable[[], float] | None = None) -> None:
        self._entries: deque[EventRecord] = deque(maxlen=max(10, int(max_entries)))
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._next_id = 0

    def record(
        self,
        category: str,
        message: str,
        *,
        level: EventLevel = "info",
        detail: dict[str, Any] | None = None,
    ) -> EventRecord:
        now = self._clock()
        iso = datetime.fromtimestamp(now, timezone.utc).isoformat()
        with self._lock:
            self._next_id += 1
            entry = EventRecord(
                id=self._next_id,
                timestamp=iso,
                epoch=now,
                level=level,
                category=category.strip() or "system",
                message=str(message).strip()[:300],
                detail=detail,
            )
            self._entries.append(entry)
            return entry

    def recent(self, *, limit: int = 100, category: str | None = None) -> list[dict[str, Any]]:
        capped = max(1, min(len(self._entries) or 1, int(limit)))
        cat = category.strip().lower() if category and category.strip() else None
        with self._lock:
            items = list(reversed(self._entries))
        if cat:
            items = [item for item in items if item.category.lower() == cat]
        return [item.to_dict() for item in items[:capped]]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
