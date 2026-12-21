"""Offline account routing, quota recovery and panel configuration tests."""
from __future__ import annotations

import tempfile
import time
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from codex_agy_api.app import create_app
from codex_agy_api.patrol import AccountPatrolManager
from codex_agy_api.config import Settings
from codex_agy_api.errors import (
    BadRequestError,
    ConflictError,
    ProviderAuthenticationError,
    ProviderVerificationRequiredError,
    ProviderConfigurationError,
    ProviderQuotaExceededError,
    ProviderTimeoutError,
    ProviderTransientError,
)
from codex_agy_api.providers.base import CatalogResult, ChatMessage, ChatResult, ImageResult
from codex_agy_api.router import ProviderRouter

MESSAGES = (ChatMessage("user", "hello"),)
MODEL = "codex/gpt-test"
ROTATION = "/panel/api/settings/rotation"
CSRF = {"X-Panel-CSRF": "1"}


class FakeAccount:
    def __init__(self, provider, profile):
        self.provider = provider
        self.profile = profile
        self.error = None
        self.stream_error = None
        self.calls = []
        self.barrier = None

    def is_available(self):
        return True

    def list_models(self, **kwargs):
        return CatalogResult(models=[], source="live")

    def get_usage(self, **kwargs):
        return {"ok": True, "authenticated": True, "groups": []}

    def _call(self, request):
        self.calls.append(request.model)
        if self.barrier:
            self.barrier.wait(timeout=5)
        if self.error:
            raise self.error

    def chat(self, request):
        self._call(request)
        return ChatResult(self.profile, self.provider, request.model)

    def stream_chat(self, request):
        self._call(request)
        yield self.profile
        if self.stream_error:
            raise self.stream_error

    def generate_image(self, request):
        self._call(request)
        return ImageResult(b"png", self.provider, request.model, (64, 64), (64, 64))


class ProfileRotationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.now = 1000.0
        self.cfg = Settings(
            state_dir=Path(tmp.name), codex_text_concurrency=6, codex_api_key="test-codex", agy_api_key="test-agy", panel_password="offline-tests",
            panel_update_check_hours=0, patrol_interval_hours=0, provider_cooldown_seconds=90,
        )
        self.accounts = {
            f"{provider}:{name}": FakeAccount(provider, name)
            for provider in ("codex", "agy") for name in ("a", "b", "c")
        }
        self.router = self.build_router()
        for name in ("a", "b", "c"):
            self.router.create_codex_profile(name)
            self.router.create_agy_profile(name)

    def build_router(self):
        return ProviderRouter(
            self.cfg, clock=lambda: self.now,
            codex_factory=lambda p: self.accounts["codex:" + p.name],
            agy_factory=lambda p: self.accounts["agy:" + p.name],
            agy_profiles_supported=True,
        )

    def chat(self, model=MODEL, **kwargs):
        provider = "agy" if model.startswith("agy/") else "codex"
        return self.router.chat(provider=provider, messages=MESSAGES, model=model, **kwargs)

    def test_only_confirmed_accounts_appear_in_pool_and_group_counts(self):
        r = self.router
        for provider in ("codex", "agy"):
            pool = r.set_rotation(provider, enabled=True, profiles=["a", "b"])
            self.assertEqual(pool["states"]["a"], "login")
            self.assertEqual((pool["available"], pool["next_profile"]), (0, None))
        self.accounts["codex:a"].is_available = lambda: False
        self.accounts["codex:b"].is_available = lambda: False
        client = TestClient(create_app(self.cfg, router=r))
        self.assertEqual(client.get("/readiness").status_code, 503)
        self.assertNotIn("rotation", client.get("/readiness").json())

        def check(state, count=0):
            summary = r.readiness(include_rotation=True)
            self.assertEqual(summary["checks"]["agy"], count > 0)
            pool = summary["rotation"]["agy"]
            self.assertEqual(pool["states"]["b"], state)
            for item in [pool, *pool["groups"].values()]:
                self.assertEqual((item["available"], item["next_profile"]), (count, "b" if count else None))

        account = self.accounts["agy:b"]
        good = {"ok": True, "authenticated": True}
        for usage, expected in [
            ({**good, "cached": True}, "login"),
            ({"ok": True}, "error"),
            (good, "verified"),
            ({"ok": False, "authenticated": True, "error": "timeout"}, "timeout"),
            ({**good, "cached": True}, "timeout"),
            ({"ok": False, "authenticated": False}, "expired"),
            (good, "verified"),
        ]:
            account.get_usage = lambda **kw: usage
            r.get_agy_usage(agy_profile="b", force_refresh=True)
            check(expected, int(expected == "verified"))
        r.cooldowns.mark_exhausted("agy:b", 15)
        check("cooling")
        self.now += 16
        check("verified", 1)
        r.health.pause("agy:b", "verification")
        r.get_agy_usage(agy_profile="b", force_refresh=True)
        check("verification")
        r.resume_verified_agy("b")
        check("pending")
        self.assertFalse(self.build_router().readiness()["checks"]["agy"])

    def test_first_visit_and_patrol_skip_unauthorized_agy(self):
        r = self.router
        r.set_rotation("agy", enabled=True, profiles=["a"])
        client = TestClient(create_app(self.cfg, router=r))
        client.post("/panel/api/auth/login", headers=CSRF, json={"password": self.cfg.panel_password}).raise_for_status()
        url = "/panel/api/agy/usage"
        with patch.object(self.accounts["agy:a"], "get_usage", side_effect=TimeoutError) as usage, patch(
            "codex_agy_api.patrol.find_codex_executable", return_value="codex"
        ), patch("codex_agy_api.router.check_codex_login_status", return_value=None):
            d = client.get(url).json()
            self.assertTrue(d["skipped"])
            self.assertEqual(d["state"], "login")
            patrol = AccountPatrolManager(router=r, interval_hours=6)
            result = patrol.run_now(trigger="scheduled")
            self.assertEqual(result["summary"], {"total": 6, "ok": 0, "issues": 0, "waiting": 6})
            self.assertFalse(r._check_login("agy", r.agy_profile_store.get_profile("a")))
            usage.assert_not_called()
            self.assertEqual(client.get(url + "?force_refresh=true").json()["state"], "login")
            usage.assert_called_once()
            self.assertFalse(r.health.has_history("agy:a"))
            self.assertTrue(client.get(url).json()["skipped"])
            usage.side_effect = None
            usage.return_value = {"ok": True, "authenticated": True}
            self.assertEqual(client.get(url + "?force_refresh=true").json()["state"], "verified")
            usage.side_effect = TimeoutError
            self.assertEqual(client.get(url).json()["state"], "timeout")
            by_key = {row["key"]: row for row in patrol.run_now(trigger="scheduled")["results"]}
            self.assertEqual(by_key["agy:a"]["status"], "timeout")

    def test_history_survives_restart_without_restoring_readiness(self):
        r = self.router
        for provider in ("codex", "agy"):
            key = provider + ":a"
            r.set_rotation(provider, enabled=True, profiles=["a"])
            r.health.observe_login(key, True)
            with patch.object(r, "active_logins", return_value={"a"}):
                pool = r.rotation_status(provider, (r.profile_store if provider == "codex" else
                                                    r.agy_profile_store).list_profiles())
                self.assertEqual(pool["states"]["a"], "logging_in")
                self.assertEqual(pool["available"], 0)
        restarted = self.build_router()
        for provider in ("codex", "agy"):
            key = provider + ":a"
            self.assertEqual(restarted.health.state(key), "pending")
            restarted.health.observe_login(key, None, timed_out=True)
            self.assertEqual(restarted.health.state(key), "timeout")
            restarted.health.observe_login(key, False)
            self.assertEqual(restarted.health.state(key), "expired")
            restarted.health.observe_login(key, True)
            self.assertEqual(restarted.health.state(key), "verified")
            restarted.health.bind(key, "different-creation-time")
            self.assertEqual(restarted.health.state(key), "login")
            self.assertFalse(restarted.health.has_history(key))
        self.assertFalse(self.build_router().health.has_history("agy:a"))

    def test_manual_and_host_accounts_need_login_evidence(self):
        r = self.router
        r.activate_agy_profile("a")
        self.assertFalse(r.readiness()["checks"]["agy"])
        r.get_agy_usage(force_refresh=True)
        self.assertTrue(r.readiness()["checks"]["agy"])
        self.accounts["agy:a"].error = ProviderAuthenticationError("expired")
        with self.assertRaises(ProviderAuthenticationError):
            self.chat("agy/gemini-test")
        self.assertFalse(r.readiness()["checks"]["agy"])
        host = ProviderRouter(self.cfg, agy=FakeAccount("agy", "host"), agy_profiles_supported=False)
        self.assertFalse(host.readiness()["checks"]["agy"])
        host.get_agy_usage(force_refresh=True)
        self.assertTrue(host.readiness()["checks"]["agy"])
        host.health.observe_usage("agy", {"ok": False, "authenticated": None})
        self.assertFalse(host.readiness()["checks"]["agy"])

    def test_probe_errors_and_superseded_results_do_not_turn_green(self):
        r = self.router
        r.set_rotation("codex", enabled=True, profiles=["a"])
        self.assertTrue(r.readiness()["checks"]["codex"])
        self.now += 31
        with patch.object(self.accounts["codex:a"], "is_available", side_effect=TimeoutError):
            self.assertFalse(r.readiness()["checks"]["codex"])
        self.assertEqual(r.health.state("codex:a"), "timeout")
        def slow_usage(**kwargs):
            r.health.pause("agy:a", "login")
            return {"ok": True, "authenticated": True}
        self.accounts["agy:a"].get_usage = slow_usage
        r.get_agy_usage(agy_profile="a", force_refresh=True)
        self.assertEqual(r.health.state("agy:a"), "login")

    def test_cached_profile_refresh_and_bounded_explicit_checks(self):
        r = self.router
        with patch.object(self.accounts["codex:a"], "is_available", return_value=True) as probe:
            for _ in range(2):
                r.list_codex_profiles(refresh_stale=True)
            probe.assert_called_once()
        barrier = Barrier(3, timeout=4)
        def login_status(**kwargs):
            barrier.wait()
            return "Logged in"
        with patch("codex_agy_api.router.check_codex_login_status", side_effect=login_status):
            _, statuses = r.list_codex_profiles(check_login=True)
            self.assertEqual([s.profile.name for s in statuses], ["a", "b", "c"])
            self.assertTrue(all(s.logged_in for s in statuses))

    def test_cooling_failure_excluded_from_success_timings(self):
        r = self.router
        r.set_rotation("codex", enabled=True, profiles=["a", "b"])
        self.accounts["codex:a"].error = ProviderQuotaExceededError("quota", retry_after_seconds=60)
        self.assertEqual(self.chat().profile, "b")
        gate = r.gates["codex"]["text"]
        prior = gate.performance()
        self.assertEqual((prior["upstream_calls"], prior["quota_errors"]), (2, 1))
        r.cooldowns.mark_exhausted("codex:b", 60)
        with self.assertRaises(ProviderQuotaExceededError):
            self.chat()
        now = gate.performance()
        self.assertEqual((now["success_samples"], now["failed_samples"]), (1, 1))
        self.assertEqual(now["success_p95_ms"], prior["success_p95_ms"])
        self.assertEqual((now["upstream_calls"], now["cooldown_skips"]), (2, 2))

    def test_manual_default_pinning_and_non_consuming_probes(self):
        with self.assertRaises(ProviderConfigurationError):
            self.chat()
        self.router.activate_codex_profile("c")
        self.assertEqual([self.chat().profile for _ in range(2)], ["c", "c"])
        self.router.set_rotation("codex", enabled=True, profiles=["b", "a"])
        self.router.set_rotation("agy", enabled=True, profiles=["a", "b"])
        self.assertEqual(self.chat(codex_profile="c").profile, "c")
        self.assertEqual(self.chat("agy/gemini-test", agy_profile="b").profile, "b")
        for _ in range(3):
            self.assertTrue(self.router.readiness()["checks"]["codex"])
            self.assertEqual(self.router.list_models()[1]["codex"]["profile"], "a")
            self.assertEqual(self.router.get_agy_usage()["profile"], "a")
        self.assertEqual(self.chat().profile, "a")
        self.assertEqual(self.chat("agy/gemini-test").profile, "a")
        self.assertEqual(self.router.generate_image(provider="codex", prompt="sky", model=MODEL).profile, "b")
        stream = self.router.stream_chat(provider="codex", messages=MESSAGES, model=MODEL)
        self.assertEqual(list(stream.chunks), ["a"])
        self.assertEqual(self.chat("agy/gemini-test").profile, "b")
        self.router.set_rotation("codex", enabled=False, profiles=["a", "b"])
        self.assertEqual(self.chat().profile, "c")

    def test_skip_then_rejoin_and_restart_during_cooldown(self):
        r = self.router
        r.set_rotation("codex", enabled=True, profiles=["a", "b", "c"])
        self.accounts["codex:a"].error = ProviderQuotaExceededError("limit", retry_after_seconds=30)
        result = self.chat()
        self.assertEqual(result.profile, "b")
        self.assertEqual([a["status"] for a in result.attempts], ["quota_exhausted", "success"])
        self.assertEqual([self.chat().profile for _ in range(4)], ["c", "b", "c", "b"])
        self.assertEqual(self.accounts["codex:a"].calls, ["gpt-test"])
        with self.assertRaises(ProviderQuotaExceededError):
            self.chat(codex_profile="a")
        r.set_concurrency("codex", text_concurrency=4)
        self.router = self.build_router()
        self.assertEqual(self.router.gates["codex"]["text"].limit, 4)
        self.assertEqual(self.chat().profile, "b")
        self.now += 30
        self.accounts["codex:a"].error = None
        self.assertEqual([self.chat().profile for _ in range(3)], ["c", "a", "b"])

    def test_all_exhausted_retry_after_and_channel_isolation(self):
        r = self.router
        r.set_rotation("codex", enabled=True, profiles=["a", "b"])
        r.set_rotation("agy", enabled=True, profiles=["b", "c"])
        for key, delay in [("codex:a", 60), ("codex:b", 12), ("agy:b", None)]:
            self.accounts[key].error = ProviderQuotaExceededError("limit", retry_after_seconds=delay)
        with self.assertRaises(ProviderQuotaExceededError) as limited:
            self.chat("auto")
        self.assertEqual(limited.exception.retry_after_seconds, 12)
        self.assertEqual(self.accounts["agy:b"].calls, [])
        self.assertEqual(self.accounts["agy:c"].calls, [])
        result = self.chat("agy/gemini-test")
        self.assertEqual([(a["provider"], a["profile"]) for a in result.attempts], [("agy", "b"), ("agy", "c")])
        self.assertEqual(r.cooldowns.remaining("agy:b:gemini"), 90)
        self.now += 2
        client = TestClient(create_app(self.cfg, router=r))
        resp = client.post("/codex/v1/chat/completions", headers={"x-api-key": "test-codex"}, json={"model": MODEL, "messages": [{"role":"user","content":"hi"}]})
        self.assertEqual(resp.status_code, 429)
        self.assertEqual(resp.headers["Retry-After"], "10")
        self.assertEqual(len(self.accounts["codex:b"].calls), 1)
        self.assertEqual(self.accounts["codex:c"].calls, [])
        self.assertEqual(self.accounts["agy:a"].calls, [])

    def test_exhausted_rotation_keeps_429_and_longer_concurrent_cooldown(self):
        r = self.router
        r.set_rotation("codex", enabled=True, profiles=["a", "b"])
        r.cooldowns.mark_exhausted("codex:a", 40)
        r.cooldowns.mark_exhausted("codex:a", 2)
        r.cooldowns.mark_exhausted("codex:b", 60)
        with self.assertRaises(ProviderQuotaExceededError) as ctx:
            self.chat("auto")
        self.assertEqual(ctx.exception.retry_after_seconds, 40)
        self.assertFalse(any(a.calls for a in self.accounts.values()))

    def test_stream_before_and_after_first_chunk(self):
        r = self.router
        r.set_rotation("codex", enabled=True, profiles=["a", "b", "c"])
        self.accounts["codex:a"].error = ProviderQuotaExceededError("before")
        self.accounts["codex:b"].stream_error = ProviderQuotaExceededError("during", retry_after_seconds=40)
        handle = r.stream_chat(provider="codex", messages=MESSAGES, model=MODEL)
        self.assertEqual(next(handle.chunks), "b")
        with self.assertRaises(ProviderQuotaExceededError):
            next(handle.chunks)
        self.assertEqual(self.accounts["codex:c"].calls, [])
        self.assertEqual(r.gates["codex"]["text"].stats()["active"], 0)
        self.assertEqual(r.cooldowns.snapshot(), {"codex:a": 90, "codex:b": 40})
        self.assertEqual(self.chat().profile, "c")

    def test_image_quota_and_non_quota_error(self):
        self.router.set_rotation("agy", enabled=True, profiles=["a", "b", "c"])
        self.accounts["agy:a"].error = ProviderQuotaExceededError("limit")
        self.assertEqual(self.router.generate_image(provider="agy", prompt="sky", model="agy/gemini-test").profile, "b")
        self.accounts["agy:c"].error = ProviderTimeoutError("slow")
        with self.assertRaises(ProviderTimeoutError):
            self.chat("agy/gemini-test")
        self.assertEqual(self.router.cooldowns.snapshot(), {"agy:a:gemini": 90})
        self.assertEqual(len(self.accounts["agy:b"].calls), 1)

    def test_concurrent_dispatch_never_holds_cursor_lock_during_provider_call(self):
        self.router.set_rotation("codex", enabled=True, profiles=["a", "b", "c"])
        self.router.cooldowns.mark_exhausted("codex:b", 30)
        barrier = Barrier(6)
        for account in self.accounts.values():
            account.barrier = barrier
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: self.chat().profile, range(6)))
        self.assertEqual(Counter(results), {"a": 3, "c": 3})

    def test_removed_members_and_reused_names_are_not_implicitly_selected(self):
        r = self.router
        r.activate_codex_profile("c")
        r.set_rotation("codex", enabled=True, profiles=["a", "b"])
        with self.assertRaises(ConflictError):
            r.delete_codex_profile("a")
        r.delete_codex_profile("a", force=True)
        r.create_codex_profile("a")
        self.assertEqual([self.chat().profile for _ in range(2)], ["b", "b"])
        with self.assertRaises(ConflictError) as last:
            r.delete_codex_profile("b", force=True)
        self.assertEqual(last.exception.error_code, "last_rotation_member")
        self.assertEqual(self.chat().profile, "b")
        # External deletion cannot silently opt the manual default or a reused name into rotation.
        r.profile_store.delete_profile("b")
        with self.assertRaises(ProviderConfigurationError):
            self.chat()
        self.assertFalse(self.accounts["codex:c"].calls)

    def test_matching_group_only_aliases_persistence_and_reset(self):
        r = self.router
        self.cfg.agy_model_aliases["writer"] = "claude-test"
        r.set_rotation("agy", enabled=True, profiles=["a"])
        account = self.accounts["agy:a"]
        account.error = ProviderQuotaExceededError("Claude quota", retry_after_seconds=120)
        with self.assertRaises(ProviderQuotaExceededError):
            self.chat("agy/writer")
        account.error = None
        self.router = r = self.build_router()
        with self.assertRaises(ProviderQuotaExceededError) as limited:
            self.chat("agy/gpt-test")
        self.assertEqual(limited.exception.retry_after_seconds, 120)
        self.assertEqual(self.chat("agy/gemini-test").profile, "a")
        self.assertEqual(account.calls, ["writer", "gemini-test"])
        self.assertEqual(r.cooldowns.snapshot(), {"agy:a:claude_gpt": 120})
        r.get_agy_usage(agy_profile="a", force_refresh=True)
        status = r.readiness(include_rotation=True)["rotation"]["agy"]
        self.assertEqual(status["groups"]["gemini"]["available"], 1)
        self.assertEqual(status["groups"]["claude_gpt"]["available"], 0)
        r.cooldowns.mark_exhausted("agy:a:gemini", 35)
        self.assertFalse(r.readiness()["checks"]["agy"])
        self.now += 36
        self.assertEqual(self.chat("agy/gemini-test").profile, "a")
        r.cooldowns.mark_exhausted("agy:a", 12)
        with self.assertRaises(ProviderQuotaExceededError) as limited:
            self.chat("agy/claude-test")
        self.assertEqual(limited.exception.retry_after_seconds, 84)
        r.reset_cooldown("agy:a:claude_gpt")
        with self.assertRaises(ProviderQuotaExceededError):
            self.chat("agy/claude-test")
        r.reset_cooldown("agy:a")
        self.assertEqual(self.chat("agy/gpt-test").profile, "a")

    def test_group_specific_retry_after_and_no_cross_channel(self):
        r = self.router
        r.set_rotation("agy", enabled=True, profiles=["a", "b"])
        r.set_rotation("codex", enabled=True, profiles=["c"])
        for key, wait in [("agy:a:gemini", 51), ("agy:b:gemini", 33), ("agy:b:claude_gpt", 7)]:
            r.cooldowns.mark_exhausted(key, wait)
        client = TestClient(create_app(self.cfg, router=r))
        headers = {"x-api-key": self.cfg.agy_api_key}
        body = {"model": "gemini-test", "messages": [{"role": "user", "content": "hi"}]}
        for stream in (False, True):
            res = client.post("/agy/v1/chat/completions", headers=headers, json={**body, "stream": stream})
            self.assertEqual((res.status_code, res.headers["Retry-After"]), (429, "33"))
        self.assertFalse(self.accounts["codex:c"].calls)
        self.assertEqual(self.chat("agy/claude-test").profile, "a")
        self.assertEqual(self.chat("agy/gpt-test").profile, "a")
        self.now += 33
        self.assertEqual(self.chat("agy/gemini-test").profile, "b")

    def test_auth_pause_no_replay_on_pin_and_recovery(self):
        r = self.router
        r.set_rotation("codex", enabled=True, profiles=["a", "b"])
        a = self.accounts["codex:a"]
        a.error = ProviderAuthenticationError("not logged in")
        probe_done = Event()

        def probe_a():
            ok = a.error is None
            probe_done.set()
            return ok

        a.is_available = probe_a
        with self.assertRaises(ProviderAuthenticationError):
            self.chat(codex_profile="a")
        self.assertFalse(self.accounts["codex:b"].calls)
        self.assertEqual([self.chat().profile for _ in range(3)], ["b"] * 3)
        self.assertEqual(a.calls, ["gpt-test"])
        self.assertEqual(r.readiness(include_rotation=True)["rotation"]["codex"]["paused"], {"a": "login"})
        self.now += 60
        probe_done.clear()
        self.assertEqual(self.chat().profile, "b")
        self.assertTrue(probe_done.wait(timeout=2.0))
        # 等待后台探测收尾，确保下一次 60s 节流计时已更新
        deadline = time.monotonic() + 2.0
        while "codex:a" in r.health._checking and time.monotonic() < deadline:
            time.sleep(0.01)
        a.error = None
        self.now += 60
        probe_done.clear()
        # 有健康账号 b 时不会阻塞当前请求，后台异步复检恢复 a 后由下一请求切回 a
        self.assertEqual(self.chat().profile, "b")
        self.assertTrue(probe_done.wait(timeout=2.0))
        deadline = time.monotonic() + 2.0
        while r.health.reason("codex:a") is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.chat().profile, "a")
        self.assertFalse(r.cooldowns.snapshot())

    def test_slow_login_probe_does_not_block_healthy_account_and_all_paused_recovers(self):
        r = self.router
        r.set_rotation("agy", enabled=True, profiles=["a", "b"])
        a = self.accounts["agy:a"]
        b = self.accounts["agy:b"]
        a.error = ProviderAuthenticationError("expired")
        r.health.observe_login("agy:a", True)
        r.health.observe_login("agy:b", True)
        probe_started = Event()
        release_probe = Event()

        def slow_usage(**kwargs):
            probe_started.set()
            release_probe.wait(timeout=5.0)
            return {"ok": a.error is None, "authenticated": a.error is None, "groups": []}

        a.get_usage = slow_usage
        b.get_usage = lambda **kwargs: {"ok": b.error is None, "authenticated": b.error is None, "groups": []}
        # 首轮遇到 a 掉登录，暂停 a 并切到健康账号 b
        self.assertEqual(self.chat("agy/gemini-test").profile, "b")
        self.assertEqual(r.health.reason("agy:a"), "login")

        # 60 秒后再次请求：a 的探测被阻塞，但健康账号 b 必须立刻返回，不被探测卡住
        self.now += 60
        a.error = None
        started = time.monotonic()
        self.assertEqual(self.chat("agy/gemini-test").profile, "b")
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertTrue(probe_started.wait(timeout=2.0))

        # 放行后台探测，a 恢复健康后下一次轮询自动回归
        release_probe.set()
        deadline = time.monotonic() + 2.0
        while r.health.reason("agy:a") is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.chat("agy/gemini-test").profile, "a")

        # 全池均处于 login 暂停且无健康账号时，到期后同步复检可立即恢复并成功服务本次请求
        a.error = ProviderAuthenticationError("expired")
        b.error = ProviderAuthenticationError("expired")
        with self.assertRaises(ProviderAuthenticationError):
            self.chat("agy/gemini-test")
        self.now += 60
        a.error = None
        self.assertEqual(self.chat("agy/gemini-test").profile, "a")

    def test_agy_default_group_cooldown_syncs_with_readiness_and_full_exhaustion(self):
        r = self.router
        r.set_rotation("agy", enabled=True, profiles=["a"])
        a = self.accounts["agy:a"]
        # 场景 1：使用 model="auto"（空默认模型 -> default 组）触发 429 后，readiness 与轮询可用数同步降为 0
        a.error = ProviderQuotaExceededError("limit", retry_after_seconds=45)
        with self.assertRaises(ProviderQuotaExceededError) as limited:
            r.chat(provider="agy", messages=MESSAGES, model="auto")
        self.assertEqual(limited.exception.retry_after_seconds, 45)
        self.assertFalse(r.readiness()["checks"]["agy"])
        self.assertEqual(r.readiness(include_rotation=True)["rotation"]["agy"]["available"], 0)
        a.error = None
        r.reset_cooldown("agy:a")

        # 场景 2：仅 gemini 组冷却时，model="auto" 不被误拦截
        r.cooldowns.mark_exhausted("agy:a:gemini", 50)
        self.assertEqual(r.chat(provider="agy", messages=MESSAGES, model="auto").profile, "a")

        # 场景 3：gemini 与 claude_gpt 两个已知模型组均冷却时，model="auto" 必须直接跳过并返回最短等待时间
        r.cooldowns.mark_exhausted("agy:a:claude_gpt", 30)
        calls_before = len(a.calls)
        with self.assertRaises(ProviderQuotaExceededError) as both_limited:
            r.chat(provider="agy", messages=MESSAGES, model="auto")
        self.assertEqual(both_limited.exception.retry_after_seconds, 30)
        self.assertEqual(len(a.calls), calls_before)

    def test_agy_login_usage_recovery_and_all_paused_errors(self):
        r = self.router
        r.set_rotation("agy", enabled=True, profiles=["a", "b"])
        for name in ("a", "b"):
            self.accounts["agy:" + name].error = ProviderAuthenticationError("login missing")
        for _ in range(2):
            with self.assertRaises(ProviderAuthenticationError):
                self.chat("agy/gemini-test")
        self.assertEqual(len(self.accounts["agy:a"].calls), 1)
        self.assertEqual(len(self.accounts["agy:b"].calls), 1)
        self.assertFalse(r.cooldowns.snapshot())
        self.accounts["agy:b"].error = None
        r.get_agy_usage(agy_profile="b", force_refresh=True)
        self.assertEqual(self.chat("agy/gemini-test").profile, "b")

    def test_verification_pause_recovery_and_partial_stream(self):
        r = self.router
        r.set_rotation("agy", enabled=True, profiles=["a", "b"])
        a = self.accounts["agy:a"]
        a.error = ProviderVerificationRequiredError("verify")
        stream = r.stream_chat(provider="agy", messages=MESSAGES, model="gemini-test")
        self.assertEqual(list(stream.chunks), ["b"])
        self.assertEqual(stream.attempts[0]["status"], "verification")
        self.now += 600
        r.get_agy_usage(agy_profile="a", force_refresh=True)
        self.assertEqual(self.chat("agy/claude-test").profile, "b")
        self.assertEqual(len(a.calls), 1)
        a.error = None
        client = TestClient(create_app(self.cfg, router=r))
        url = "/panel/api/agy/profiles/a/verified"
        self.assertEqual(client.post(url, headers=CSRF).status_code, 401)
        client.post("/panel/api/auth/login", headers=CSRF, json={"password": self.cfg.panel_password}).raise_for_status()
        client.post(url, headers=CSRF).raise_for_status()
        a.stream_error = ProviderAuthenticationError("expired")
        stream = r.stream_chat(provider="agy", messages=MESSAGES, model="gemini-test")
        self.assertEqual(next(stream.chunks), "a")
        with self.assertRaises(ProviderAuthenticationError):
            next(stream.chunks)
        self.assertEqual(r.inflight_count(), 0)
        self.assertEqual(len(self.accounts["agy:b"].calls), 2)
        self.assertEqual(r.health.reason("agy:a"), "login")

    def test_image_login_and_temporary_pause(self):
        r = self.router
        r.set_rotation("codex", enabled=True, profiles=["a", "b", "c"])
        self.accounts["codex:a"].error = ProviderAuthenticationError("expired")
        self.accounts["codex:b"].error = ProviderTransientError("temporary network error")
        result = r.generate_image(provider="codex", prompt="hello")
        self.assertEqual(result.profile, "c")
        self.assertEqual(self.chat().profile, "c")
        self.assertEqual(r.health.reason("codex:b"), "temporary")
        self.now += 30
        self.accounts["codex:b"].error = None
        self.assertEqual(self.chat().profile, "b")

    def test_readiness_aggregates_codex_and_respects_full_cooldown(self):
        r = self.router
        r.set_rotation("codex", enabled=True, profiles=["a", "b"])
        self.accounts["codex:a"].is_available = lambda: False
        client = TestClient(create_app(self.cfg, router=r))
        ready = client.get("/readiness")
        self.assertEqual(ready.status_code, 200)
        self.assertTrue(ready.json()["checks"]["codex"])
        status = r.readiness(include_rotation=True)["rotation"]["codex"]
        self.assertEqual((status["available"], status["next_profile"]), (1, "b"))
        self.assertEqual(self.chat().profile, "b")
        self.assertFalse(self.accounts["codex:a"].calls)
        r.cooldowns.mark_exhausted("codex:b", 40)
        self.assertEqual(client.get("/readiness").status_code, 503)
        with self.assertRaises(ProviderQuotaExceededError) as limited:
            self.chat()
        self.assertEqual(limited.exception.retry_after_seconds, 40)
        self.now += 40
        self.assertEqual(client.get("/readiness").status_code, 200)

    def test_guard_delete_case_and_panel_limits(self):
        client = TestClient(create_app(self.cfg, router=self.router))
        url = "/panel/api/settings/acp"
        self.assertEqual(client.post(url, headers=CSRF, json={"limit": 1}).status_code, 401)
        client.post("/panel/api/auth/login", headers=CSRF, json={"password": self.cfg.panel_password}).raise_for_status()
        self.assertEqual(client.post(url, json={"limit": 1}).status_code, 403)
        self.assertEqual(client.post(url, headers=CSRF, json={"limit": -1}).status_code, 400)
        client.post(url, headers=CSRF, json={"limit": 2}).raise_for_status()
        self.assertEqual(self.build_router().readiness()["agy"]["acp_limit"], 2)
        for provider in ("codex", "agy"):
            body = {"provider": provider, "enabled": True, "profiles": [" A ", "B"]}
            self.assertEqual(client.post(ROTATION, headers=CSRF, json=body).json()["profiles"], ["a", "b"])
            dup = {**body, "profiles": ["A", "a"]}
            self.assertEqual(client.post(ROTATION, headers=CSRF, json=dup).status_code, 400)
            headers = {"x-api-key": self.cfg.api_key_for(provider)}
            path = f"/{provider}/v1/profiles/"
            self.assertEqual(client.delete(path + "a", headers=headers).status_code, 409)
            client.delete(path + "a?force=true", headers=headers).raise_for_status()
            self.assertEqual(client.delete(path + "b?force=true", headers=headers).status_code, 409)
            self.assertEqual(self.build_router().readiness(include_rotation=True)["rotation"][provider]["profiles"], ["b"])

    def test_panel_auth_validation_persistence_and_windows(self):
        r = self.router
        client = TestClient(create_app(self.cfg, router=r))
        body = {"provider": "codex", "enabled": True, "profiles": ["a", "b"]}
        self.assertEqual(client.post(ROTATION, headers=CSRF, json=body).status_code, 401)
        client.post("/panel/api/auth/login", headers=CSRF, json={"password": self.cfg.panel_password}).raise_for_status()
        self.assertEqual(client.post(ROTATION, json=body).status_code, 403)
        for names in ([], ["missing"], ["a", "a"]):
            self.assertEqual(client.post(ROTATION, headers=CSRF, json={**body, "profiles": names}).status_code, 400)
        for provider, path in [("codex", "/panel/api/profiles"), ("agy", "/panel/api/agy/profiles")]:
            resp = client.post(ROTATION, headers=CSRF, json={**body, "provider": provider})
            self.assertEqual(resp.status_code, 200)
            self.assertIsNone(resp.json()["next_profile"])
            self.assertEqual(resp.json()["available"], 0)
            self.assertEqual(client.get(path).json()["rotation"], resp.json())
        client.get("/panel/api/agy/usage?profile=a&force_refresh=true").raise_for_status()
        self.chat()
        overview = client.get("/panel/api/overview").json()["readiness"]["rotation"]
        self.assertEqual(overview["codex"]["next_profile"], "b")
        self.assertEqual(overview["agy"]["next_profile"], "a")
        r = self.build_router()
        self.assertEqual(r.chat(provider="agy", messages=MESSAGES, model="agy/gemini-test").profile, "a")
        with patch.object(Path, "replace", side_effect=OSError("read-only")), self.assertRaises(ProviderTransientError):
            r.set_rotation("codex", enabled=False, profiles=[])
        self.assertEqual(r.chat(provider="codex", messages=MESSAGES, model=MODEL).profile, "a")
        windows = ProviderRouter(self.cfg, agy=FakeAccount("agy", "host"), agy_profiles_supported=False)
        with self.assertRaises(BadRequestError):
            windows.set_rotation("agy", enabled=True, profiles=["a"])
        self.assertIsNone(windows.chat(provider="agy", messages=MESSAGES, model="agy/gemini-test").profile)
