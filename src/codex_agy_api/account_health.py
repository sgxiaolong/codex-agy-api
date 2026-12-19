"""In-process account availability. Quota timers are kept separately in CooldownStore."""
from __future__ import annotations

from threading import Lock
from typing import Callable


class AccountHealth:
    """Keep probes off the request path except for rechecking a paused login."""

    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._lock = Lock()
        self._paused: dict[str, str] = {}
        self._next_check: dict[str, float] = {}
        self._checking: set[str] = set()
        self._revision: dict[str, int] = {}

    def reason(self, key: str) -> str | None:
        with self._lock:
            if self._paused.get(key) == "temporary" and self._clock() >= self._next_check[key]:
                self._paused.pop(key)
                self._next_check.pop(key)
            return self._paused.get(key)

    def _set_locked(self, key: str, reason: str | None) -> None:
        self._revision[key] = self._revision.get(key, 0) + 1
        if reason:
            self._paused[key] = reason
        else:
            self._paused.pop(key, None)
        self._next_check[key] = self._clock() + (60 if reason == "login" else 30)

    def pause(self, key: str, reason: str) -> None:
        with self._lock:
            current = self._paused.get(key)
            if current == "verification" or (current == "login" and reason == "temporary"):
                return
            self._set_locked(key, reason)

    def forget(self, key: str) -> None:
        with self._lock:
            self._set_locked(key, None)
            self._next_check.pop(key, None)

    def observe_login(self, key: str, logged_in: bool) -> None:
        # Login checks do not confirm Google verification, nor resolve network failures.
        with self._lock:
            if self._paused.get(key) in (None, "login"):
                self._set_locked(key, None if logged_in else "login")

    def observe_usage(self, key: str, usage: dict) -> None:
        if usage.get("cached"):
            return
        message = str(usage.get("error") or "").lower()
        if any(t in message for t in ("verification required", "verify your account", "not eligible for antigravity")):
            self.pause(key, "verification")
        elif usage.get("authenticated") is False:
            self.observe_login(key, False)
        elif usage.get("ok"):
            self.observe_login(key, True)

    def begin_login_check(self, key: str, *, paused_only: bool = False) -> int | None:
        """原子声明单账号登录复检权（单飞 + 冷却节流），返回当前修订号或 None。"""
        with self._lock:
            current = self._paused.get(key)
            if key in self._checking:
                return None
            if paused_only and current != "login":
                return None
            if current not in (None, "login"):
                return None
            if self._clock() < self._next_check.get(key, 0):
                return None
            self._checking.add(key)
            return self._revision.get(key, 0)

    def end_login_check(self, key: str, revision: int, result: bool | None) -> None:
        """结束单次登录复检；若期间发生了更新的请求故障则丢弃过期的探测结果。"""
        with self._lock:
            self._checking.discard(key)
            if self._revision.get(key, 0) == revision:
                if result is None:
                    self._next_check[key] = self._clock() + 30
                else:
                    self._set_locked(key, None if result else "login")

    def check_login(self, key: str, probe: Callable[[], bool | None], *, paused_only: bool = False) -> bool:
        """Single flight per account. A stale probe cannot undo a newer request failure."""
        revision = self.begin_login_check(key, paused_only=paused_only)
        if revision is None:
            return False
        result = None
        try:
            result = probe()
        except Exception:
            # Failure to execute a probe is not evidence of a revoked login.
            pass
        finally:
            self.end_login_check(key, revision, result)
        return True
