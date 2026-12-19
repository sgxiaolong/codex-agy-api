"""Periodic zero-quota health patrol for AGY and Codex profiles.

Guarantees:
- Zero token / quota consumption: AGY uses official `agy -p /usage --output-format json` (no ACP started,
  no ACP eviction); Codex uses official `codex login status`. Never sends chat or image prompts.
- Zero credential handling: never reads, writes, or logs any OAuth token or `auth.json` file.
- Refreshes login health without changing the manual default, membership, rotation cursor, or quota timers.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable

from codex_agy_api.agy_profiles import score_agy_usage
from codex_agy_api.process import find_codex_executable

if TYPE_CHECKING:
    from codex_agy_api.router import ProviderRouter

logger = logging.getLogger(__name__)


class AccountPatrolManager:
    """定时或手动对所有受托管 AGY / Codex Profile 执行零额度健康巡检并记录异常事件。"""

    def __init__(
        self,
        *,
        router: ProviderRouter,
        interval_hours: float = 6.0,
        max_workers: int = 3,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._router = router
        self._interval_hours = max(0.0, float(interval_hours))
        self._max_workers = max(1, int(max_workers))
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._running = False
        self._run_count = 0
        self._last_started_at: str | None = None
        self._last_finished_at: str | None = None
        self._last_duration_ms: int | None = None
        self._last_trigger: str | None = None
        self._last_summary: dict[str, int] = {"total": 0, "ok": 0, "issues": 0}
        self._last_results: list[dict[str, Any]] = []
        # 记录已上报告警的错误签名，避免定时巡检每轮重复刷屏同一条异常。
        self._reported_issues: dict[str, str] = {}

    @property
    def enabled(self) -> bool:
        return self._interval_hours > 0.0

    @property
    def interval_seconds(self) -> float:
        return self._interval_hours * 3600.0

    def _now_iso(self) -> str:
        return datetime.fromtimestamp(self._clock(), timezone.utc).isoformat()

    def _status_locked(self) -> dict[str, Any]:
        return {
            "enabled": self._interval_hours > 0.0,
            "interval_hours": self._interval_hours,
            "running": self._running,
            "run_count": self._run_count,
            "last_started_at": self._last_started_at,
            "last_finished_at": self._last_finished_at,
            "last_duration_ms": self._last_duration_ms,
            "last_trigger": self._last_trigger,
            "summary": dict(self._last_summary),
            "results": [dict(item) for item in self._last_results],
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()

    @staticmethod
    def _classify_agy_usage(
        *,
        key: str,
        profile_name: str | None,
        usage: dict[str, Any],
    ) -> dict[str, Any]:
        if usage.get("ok"):
            score = score_agy_usage(usage, group="all")
            if score is None:
                return {
                    "key": key,
                    "provider": "agy",
                    "profile": profile_name,
                    "ok": True,
                    "status": "exhausted",
                    "detail": "已登录，所有分组剩余额度为 0%",
                }
            return {
                "key": key,
                "provider": "agy",
                "profile": profile_name,
                "ok": True,
                "status": "ok",
                "detail": f"{score.group_name}: {score.remaining_percent}%（{score.summary}）",
            }
        error_text = str(usage.get("error") or "Unknown /usage error").strip()[:220]
        if usage.get("authenticated") is False:
            return {
                "key": key,
                "provider": "agy",
                "profile": profile_name,
                "ok": False,
                "status": "unauthenticated",
                "detail": error_text,
            }
        return {
            "key": key,
            "provider": "agy",
            "profile": profile_name,
            "ok": False,
            "status": "error",
            "detail": error_text,
        }

    def _collect_tasks(self) -> list[tuple[str, Callable[[], dict[str, Any]]]]:
        tasks: list[tuple[str, Callable[[], dict[str, Any]]]] = []
        router = self._router

        if router.agy_profile_store is not None:
            for profile in router.agy_profile_store.list_profiles():
                key = f"agy:{profile.name}"

                def _check_agy_profile(prof=profile, k=key) -> dict[str, Any]:
                    if not prof.home_dir.is_dir():
                        return {
                            "key": k,
                            "provider": "agy",
                            "profile": prof.name,
                            "ok": False,
                            "status": "missing",
                            "detail": "Profile directory is missing on disk.",
                        }
                    target = router._get_or_create_agy_provider(prof, evict_others=False)
                    get_usage_fn = getattr(target, "get_usage", None)
                    if not callable(get_usage_fn):
                        return {
                            "key": k,
                            "provider": "agy",
                            "profile": prof.name,
                            "ok": False,
                            "status": "error",
                            "detail": "AGY usage probe is unavailable.",
                        }
                    usage = get_usage_fn(force_refresh=True)
                    router.health.observe_usage(k, usage)
                    return self._classify_agy_usage(key=k, profile_name=prof.name, usage=usage)

                tasks.append((key, _check_agy_profile))
        elif router._static_agy is not None:
            static_agy = router._static_agy
            if bool(getattr(static_agy, "is_available", lambda: False)()):
                def _check_static_agy(target=static_agy) -> dict[str, Any]:
                    get_usage_fn = getattr(target, "get_usage", None)
                    if not callable(get_usage_fn):
                        return {
                            "key": "agy",
                            "provider": "agy",
                            "profile": None,
                            "ok": False,
                            "status": "error",
                            "detail": "AGY usage probe is unavailable.",
                        }
                    usage = get_usage_fn(force_refresh=True)
                    return self._classify_agy_usage(key="agy", profile_name=None, usage=usage)

                tasks.append(("agy", _check_static_agy))

        if router.profile_store is not None:
            codex_profiles = router.profile_store.list_profiles()
            codex_bin_found = bool(find_codex_executable(router.settings.codex_cli_path))
            for profile in codex_profiles:
                key = f"codex:{profile.name}"

                def _check_codex_profile(prof=profile, k=key, has_bin=codex_bin_found) -> dict[str, Any]:
                    if not prof.codex_home.is_dir():
                        return {
                            "key": k,
                            "provider": "codex",
                            "profile": prof.name,
                            "ok": False,
                            "status": "missing",
                            "detail": "Profile directory is missing on disk.",
                        }
                    if not has_bin:
                        return {
                            "key": k,
                            "provider": "codex",
                            "profile": prof.name,
                            "ok": False,
                            "status": "error",
                            "detail": f"Codex CLI executable not found: {router.settings.codex_cli_path}",
                        }
                    st = router._probe_profile_status(prof, check_login=True)
                    if st.logged_in:
                        return {
                            "key": k,
                            "provider": "codex",
                            "profile": prof.name,
                            "ok": True,
                            "status": "ok",
                            "detail": st.login_status or "Logged in",
                        }
                    return {
                        "key": k,
                        "provider": "codex",
                        "profile": prof.name,
                        "ok": False,
                        "status": "unauthenticated",
                        "detail": st.login_status or "Not logged in",
                    }

                tasks.append((key, _check_codex_profile))
        elif router._static_codex is not None:
            static_codex = router._static_codex

            def _check_static_codex(target=static_codex) -> dict[str, Any]:
                ok = bool(getattr(target, "is_available", lambda: False)())
                return {
                    "key": "codex",
                    "provider": "codex",
                    "profile": None,
                    "ok": ok,
                    "status": "ok" if ok else "unauthenticated",
                    "detail": "Available" if ok else "Not logged in or unavailable",
                }

            tasks.append(("codex", _check_static_codex))

        return tasks

    @staticmethod
    def _execute_safe(key: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        provider = key.split(":", 1)[0]
        profile_name = key.split(":", 1)[1] if ":" in key else None
        try:
            return fn()
        except Exception as exc:
            logger.warning("Patrol check failed for %s: %s", key, exc)
            return {
                "key": key,
                "provider": provider,
                "profile": profile_name,
                "ok": False,
                "status": "error",
                "detail": str(exc).strip()[:220] or type(exc).__name__,
            }

    def run_now(self, *, trigger: str = "manual") -> dict[str, Any]:
        """立即执行一轮零额度巡检；若已有巡检在途则直接返回当前快照。"""
        with self._lock:
            if self._running:
                return {**self._status_locked(), "already_running": True}
            self._running = True
            self._last_started_at = self._now_iso()
            self._last_trigger = trigger
        started_mono = time.monotonic()
        results: list[dict[str, Any]] = []
        try:
            tasks = self._collect_tasks()
            if len(tasks) > 1:
                with ThreadPoolExecutor(
                    max_workers=min(self._max_workers, len(tasks)),
                    thread_name_prefix="account-patrol",
                ) as pool:
                    results = list(pool.map(lambda pair: self._execute_safe(pair[0], pair[1]), tasks))
            else:
                results = [self._execute_safe(key, fn) for key, fn in tasks]
        finally:
            duration_ms = round((time.monotonic() - started_mono) * 1000)
            finished_at = self._now_iso()
            results.sort(key=lambda item: (item["provider"], item["key"]))
            total = len(results)
            issues = sum(1 for item in results if not item["ok"])
            ok_count = total - issues
            events_to_emit: list[tuple[str, str]] = []

            with self._lock:
                self._running = False
                self._run_count += 1
                self._last_finished_at = finished_at
                self._last_duration_ms = duration_ms
                self._last_summary = {"total": total, "ok": ok_count, "issues": issues}
                self._last_results = results

                seen_keys: set[str] = set()
                for item in results:
                    key = item["key"]
                    seen_keys.add(key)
                    if not item["ok"]:
                        sig = f"{item['status']}:{item['detail'][:120]}"
                        if trigger == "manual" or self._reported_issues.get(key) != sig:
                            events_to_emit.append(("warning", f"Patrol [{key}] {item['status']}: {item['detail']}"))
                        self._reported_issues[key] = sig
                    elif key in self._reported_issues:
                        self._reported_issues.pop(key, None)
                        events_to_emit.append(("info", f"Patrol [{key}] recovered ({item['status']})"))
                for stale in [k for k in self._reported_issues if k not in seen_keys]:
                    self._reported_issues.pop(stale, None)
                snapshot = self._status_locked()

            for level, msg in events_to_emit:
                self._router.events.record("patrol", msg, level=level)  # type: ignore[arg-type]
            if total > 0 or trigger == "manual":
                summary_level = "warning" if issues > 0 else "info"
                self._router.events.record(
                    "patrol",
                    f"Patrol ({trigger}) finished in {duration_ms}ms: {ok_count}/{total} ok, {issues} issue(s)",
                    level=summary_level,  # type: ignore[arg-type]
                )
        return {**snapshot, "already_running": False}
