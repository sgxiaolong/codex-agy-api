"""In-process account availability. Quota timers are kept separately in CooldownStore."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Callable


class AccountHealth:
    """Keep probes off the request path except for rechecking a paused login."""

    def __init__(self, clock: Callable[[], float], state_dir: Path | None = None) -> None:
        self._clock = clock
        self._lock = Lock()
        self._evidence: dict[str, str] = {}
        self._paused: dict[str, str] = {}
        self._next_check: dict[str, float] = {}
        self._checking: set[str] = set()
        self._revision: dict[str, int] = {}

        self._confirming: dict[str, float] = {}
        self._generation: dict[str, str] = {}
        self._history_file = state_dir / "login-history.json" if state_dir else None
        self._history: dict[str, str] = {}
        if self._history_file:
            try:
                saved = json.loads(self._history_file.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    self._history = {k: v for k, v in saved.items() if isinstance(v, str)}
            except FileNotFoundError:
                pass
            except (OSError, ValueError):
                logging.getLogger(__name__).warning("Could not load login history")

    def _save_locked(self) -> None:
        path = self._history_file
        if not path:
            return
        tmp_path = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
                tmp_path = Path(tmp.name)
                json.dump(self._history, tmp)
            os.replace(tmp_path, path)
        except OSError:
            logging.getLogger(__name__).warning("Could not persist login history")
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def bind(self, key: str, created_at: str) -> None:
        """A recreated profile must never inherit another account's history."""
        with self._lock:
            if self._generation.get(key, self._history.get(key, created_at)) != created_at:
                self._forget_locked(key)
            self._generation[key] = created_at

    def _reason_locked(self, key: str) -> str | None:
        if self._paused.get(key) == "temporary" and self._clock() >= self._next_check[key]:
            self._paused.pop(key)
            self._next_check.pop(key)
        return self._paused.get(key)

    def reason(self, key: str) -> str | None:
        with self._lock:
            return self._reason_locked(key)

    def state(self, key: str) -> str:
        """Only explicit login evidence can make an account available."""
        with self._lock:
            reason = self._reason_locked(key)
            if self._confirming.get(key, 0) > self._clock():
                return "logging_in"
            if reason == "login":
                return "expired" if key in self._history else "login"
            return reason or self._evidence.get(key, "pending" if key in self._history else "login")

    def has_history(self, key: str) -> bool:
        with self._lock:
            return key in self._history

    def revision(self, key: str) -> int:
        with self._lock:
            return self._revision.get(key, 0)

    def _set_locked(self, key: str, reason: str | None) -> None:
        self._revision[key] = self._revision.get(key, 0) + 1
        self._confirming.pop(key, None)
        if reason in ("login", "verification"):
            self._evidence.pop(key, None)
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

    def invalidate(self, key: str, *, confirming: bool = False) -> None:
        """Discard old login evidence without clearing a verification or network pause."""
        with self._lock:
            self._evidence.pop(key, None)
            self._revision[key] = self._revision.get(key, 0) + 1
            self._confirming.pop(key, None)
            if confirming and self._paused.get(key) in (None, "login"):
                self._confirming[key] = self._clock() + 60
            if self._paused.get(key) == "login":
                self._paused.pop(key)
            if key not in self._paused:
                self._next_check.pop(key, None)

    def _forget_locked(self, key: str, *, clear_history: bool = True) -> None:
        self._evidence.pop(key, None)
        self._set_locked(key, None)
        self._next_check.pop(key, None)
        if clear_history:
            self._generation.pop(key, None)
            if self._history.pop(key, None) is not None:
                self._save_locked()

    def forget(self, key: str, *, clear_history: bool = True) -> None:
        with self._lock:
            self._forget_locked(key, clear_history=clear_history)

    def _observe_locked(self, key: str, result: bool | None, *, timed_out: bool = False) -> None:
        reason = self._reason_locked(key)
        if reason == "verification":
            return
        if result is False:
            self._set_locked(key, "login")
            return
        if result is True:
            self._evidence[key] = "verified"
            if key not in self._history:
                self._history[key] = self._generation.get(key, "host")
                self._save_locked()
        elif timed_out:
            self._evidence[key] = "timeout" if key in self._history else "login"
        else:
            self._evidence[key] = "error"
        if reason == "temporary" or (reason == "login" and result is None):
            # Do not lift an existing pause on an inconclusive probe.
            if reason == "login":
                self._next_check[key] = self._clock() + 30
            self._revision[key] = self._revision.get(key, 0) + 1
        else:
            self._set_locked(key, None)

    def observe_login(self, key: str, logged_in: bool | None, *, revision: int | None = None,
                      timed_out: bool = False) -> None:
        with self._lock:
            if revision is None or revision == self._revision.get(key, 0):
                self._observe_locked(key, logged_in, timed_out=timed_out)

    def observe_usage(self, key: str, usage: dict, *, revision: int | None = None) -> None:
        if usage.get("cached"):
            return
        message = str(usage.get("error") or "").lower()
        with self._lock:
            if revision is not None and revision != self._revision.get(key, 0):
                return
            if any(t in message for t in ("verification required", "verify your account", "not eligible for antigravity")):
                self._set_locked(key, "verification")
            elif usage.get("authenticated") is False:
                self._observe_locked(key, False)
            elif usage.get("ok") is True and usage.get("authenticated") is True and not message:
                self._observe_locked(key, True)
            else:
                timed_out = bool(usage.get("timed_out")) or "timed out" in message or "timeout" in message
                self._observe_locked(key, None, timed_out=timed_out)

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

    def end_login_check(self, key: str, revision: int, result: bool | None, *, timed_out: bool = False) -> None:
        """结束单次登录复检；若期间发生了更新的请求故障则丢弃过期的探测结果。"""
        with self._lock:
            self._checking.discard(key)
            if self._revision.get(key, 0) == revision:
                self._observe_locked(key, result, timed_out=timed_out)
                if result is None:
                    self._next_check[key] = self._clock() + 30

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
