"""Bounded, process-local measurements for the authenticated panel."""
import math
import time
from collections import Counter, deque
from threading import Event, Lock

import psutil


class Timings:
    """All accesses are protected by the concurrency gate condition."""

    def __init__(self) -> None:
        self.recent: deque[tuple[float, float, bool]] = deque(maxlen=512)
        self.counts: Counter[str] = Counter()
        self.timeouts = self.peak_waiting = self.peak_active = 0

    def record(self, wait_ms: float, total_ms: float, success: bool) -> None:
        self.recent.append((wait_ms, total_ms, success))

    def snapshot(self) -> dict:
        durations = sorted(d for _, d, _ in self.recent)
        n = len(durations)
        good = sorted(ms for _, ms, ok in self.recent if ok)
        failed = [ms for _, ms, ok in self.recent if not ok]
        return {
            "success_samples": len(good),
            "success_mean_ms": round(sum(good) / len(good), 1) if good else None,
            "success_p95_ms": round(good[math.ceil(.95 * len(good)) - 1], 1) if good else None,
            "failed_samples": len(failed),
            "failed_mean_ms": round(sum(failed) / len(failed), 1) if failed else None,
            **{key: self.counts[key] for key in (
                "upstream_calls", "cooldown_skips", "quota_errors", "auth_errors", "upstream_timeouts", "other_errors"
            )},
            "samples": n,
            "mean_ms": round(sum(durations) / n, 1) if n else None,
            "p95_ms": round(durations[math.ceil(.95 * n) - 1], 1) if n else None,
            "wait_ms": round(sum(w for w, _, _ in self.recent) / n, 1) if n else None,
            "timeouts": self.timeouts,
            "peak_waiting": self.peak_waiting,
            "peak_active": self.peak_active,
        }


class Resources:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.lock = Lock()
        self.latest = {}
        self.peaks = Counter()
        self.limits = Counter()

    def quota(self, key: str) -> None:
        with self.lock:
            self.limits[key] += 1

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.latest, uptime_s=int(time.monotonic() - self.started),
                        peaks=dict(self.peaks), rate_limits=dict(self.limits))

    def sample(self) -> None:
        me = psutil.Process()
        vm = psutil.virtual_memory()
        usage = {"rss": me.memory_info().rss, "agy": 0, "codex": 0, "children": 0}
        # Include the Codex Node wrapper. Never collect arguments or environments.
        for child in me.children(recursive=True):
            try:
                name = child.name().lower().removesuffix(".exe")
                rss = child.memory_info().rss
            except psutil.Error:
                continue
            usage["children"] += 1
            usage["rss"] += rss
            if name in ("node", "codex") or name.startswith("codex-"):
                usage["codex"] += rss
            elif name == "agy":
                usage["agy"] += rss
        cpu = psutil.cpu_percent()
        swap = psutil.swap_memory()
        with self.lock:
            for k, value in usage.items():
                self.peaks[k] = max(self.peaks[k], value)
            self.latest = dict(usage, cpu=cpu if self.latest else None, available=vm.available,
                               total=vm.total, swap_used=swap.used, sampled_at=int(time.time()))

    def run(self, stop: Event) -> None:
        while not stop.is_set():
            try:
                self.sample()
            except (OSError, psutil.Error):
                pass  # A sampling failure must not interrupt inference.
            stop.wait(5)
