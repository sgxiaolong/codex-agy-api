"""Offline tests for AGY manual profile isolation, optional proxy, official `/usage` quota, and login wizard."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from codex_agy_api.agy_profiles import (
    AgyLoginManager,
    AgyProfile,
    AgyProfileStore,
    build_agy_env,
    mask_proxy_url,
    normalize_proxy_url,
    score_agy_usage,
    test_proxy_connectivity,
)
from codex_agy_api.app import create_app
from codex_agy_api.cli import main as cli_main
from codex_agy_api.config import Settings
from codex_agy_api.errors import (
    BadRequestError,
    ConflictError,
    ProviderConfigurationError,
    ProviderQuotaExceededError,
)
from codex_agy_api.panel import PanelAuthManager
from codex_agy_api.process import active_process_count
from codex_agy_api.profiles import CodexProfileStore
from codex_agy_api.providers.agy import AgyProvider
from codex_agy_api.providers.base import CatalogResult, ChatMessage, ChatResult, ModelEntry
from codex_agy_api.router import ProviderRouter


def _sample_usage_payload(*, claude_frac: float = 0.75, gemini_frac: float = 0.5, reset_in_sec: int = 7200) -> dict[str, Any]:
    reset_iso = (datetime.now(timezone.utc) + timedelta(seconds=reset_in_sec)).isoformat().replace("+00:00", "Z")
    return {
        "ok": True,
        "authenticated": True,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "cached": False,
        "error": None,
        "groups": [
            {
                "name": "Gemini Models",
                "description": "",
                "buckets": [
                    {
                        "id": "gemini-5h",
                        "window": "5h",
                        "name": "5-hour",
                        "remaining_fraction": gemini_frac,
                        "remaining_percent": round(gemini_frac * 100, 1),
                        "reset_time": reset_iso,
                        "disabled": False,
                        "description": "",
                    }
                ],
            },
            {
                "name": "Claude and GPT models",
                "description": "",
                "buckets": [
                    {
                        "id": "claude-5h",
                        "window": "5h",
                        "name": "5-hour",
                        "remaining_fraction": claude_frac,
                        "remaining_percent": round(claude_frac * 100, 1),
                        "reset_time": reset_iso,
                        "disabled": False,
                        "description": "",
                    },
                    {
                        "id": "claude-disabled",
                        "window": "weekly",
                        "name": "Weekly",
                        "remaining_fraction": 0.0,
                        "remaining_percent": None,
                        "reset_time": (datetime.now(timezone.utc) + timedelta(days=5)).isoformat().replace("+00:00", "Z"),
                        "disabled": True,
                        "description": "",
                    },
                ],
            },
        ],
    }


def _fake_login_popen_factory(script: str):
    """返回把假 `agy acp --login` 命令替换为内联 Python 脚本文本的 Popen 工厂。"""
    def _factory(_command: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        return subprocess.Popen([sys.executable, "-X", "utf8", "-u", "-c", script], **kwargs)

    return _factory


class _FakeCodexProvider:
    name = "codex"

    def is_available(self) -> bool:
        return True

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        return CatalogResult(models=[ModelEntry("gpt-6.1-sol", "GPT 6.1", "codex")], source="live")

    def chat(self, request):
        return ChatResult(content="codex-ok", provider="codex", model=request.model or "gpt-6.1-sol")

    def stream_chat(self, request):
        yield "codex-ok"


class _FakeAgyProvider:
    name = "agy"

    def __init__(
        self,
        profile_name: str = "host",
        *,
        usage_payload: dict[str, Any] | None = None,
        raise_quota: bool = False,
        quota_retry_after: float | None = None,
        running: bool = False,
    ) -> None:
        self.profile_name = profile_name
        self.usage_payload = usage_payload or _sample_usage_payload()
        self.raise_quota = raise_quota
        self.quota_retry_after = quota_retry_after
        self._running = running
        self.active_sessions = 0
        self.close_count = 0
        self.chat_calls = 0
        self.usage_calls = 0
        self._usage_cache: dict[str, Any] | None = None

    def is_available(self) -> bool:
        return True

    def is_acp_running(self) -> bool:
        return self._running

    def active_acp_sessions(self) -> int:
        return self.active_sessions

    def close(self) -> None:
        self.close_count += 1
        self._running = False

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        return CatalogResult(
            models=[ModelEntry("gemini-4-carbon-medium", "Gemini 4 Carbon", "agy")],
            source="live",
        )

    def chat(self, request):
        self.chat_calls += 1
        self._running = True
        if self.raise_quota:
            raise ProviderQuotaExceededError(
                f"quota exhausted on {self.profile_name}",
                provider="agy",
                retry_after_seconds=self.quota_retry_after,
            )
        return ChatResult(
            content=f"agy-{self.profile_name}-ok",
            provider="agy",
            model=request.model or "gemini-4-carbon-medium",
            prompt_tokens=10,
            completion_tokens=5,
        )

    def stream_chat(self, request):
        self.chat_calls += 1
        self._running = True
        yield f"agy-{self.profile_name}-ok"

    def get_usage(self, *, force_refresh: bool = False) -> dict[str, Any]:
        if not force_refresh and self._usage_cache is not None:
            return {**self._usage_cache, "cached": True}
        self.usage_calls += 1
        self._usage_cache = dict(self.usage_payload)
        return {**self.usage_payload, "cached": False}


class ProxyAndEnvTests(unittest.TestCase):
    def test_normalize_and_mask_proxy_url(self) -> None:
        self.assertEqual(normalize_proxy_url(""), "")
        self.assertEqual(normalize_proxy_url("  "), "")
        self.assertEqual(
            normalize_proxy_url("socks5h://user:s3cr3t@proxy.example.com:1080"),
            "socks5h://user:s3cr3t@proxy.example.com:1080",
        )
        self.assertEqual(
            mask_proxy_url("http://alice:super-secret@10.0.0.2:8080"),
            "http://10.0.0.2:8080",
        )
        self.assertEqual(mask_proxy_url("https://proxy.example.com"), "https://proxy.example.com")
        self.assertEqual(mask_proxy_url("socks5://[::1]:1080"), "socks5://[::1]:1080")
        self.assertEqual(mask_proxy_url(""), "")

        for bad in (
            "ftp://example.com:21",
            "http://bad host:8080",
            "http://example.com:99999",
            "http://:8080",
            "not-a-url",
        ):
            with self.assertRaises(BadRequestError):
                normalize_proxy_url(bad)

    def test_build_agy_env_isolates_home_and_unsets_dbus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "p1"
            with patch.dict(os.environ, {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/tmp/fake", "NO_PROXY": ""}, clear=False):
                env = build_agy_env(profile_home=home, proxy_url="http://u:p@127.0.0.1:7890")
            self.assertEqual(env["HOME"], str(home))
            self.assertNotIn("DBUS_SESSION_BUS_ADDRESS", env)
            for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
                self.assertEqual(env[key], "http://u:p@127.0.0.1:7890")
            self.assertIn("127.0.0.1", env["NO_PROXY"])
            self.assertIn("localhost", env["NO_PROXY"])

    def test_proxy_connectivity_tcp_only(self) -> None:
        empty = test_proxy_connectivity("")
        self.assertFalse(empty["ok"])

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            res = test_proxy_connectivity(f"http://user:pw@127.0.0.1:{port}", timeout_seconds=2.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["proxy"], f"http://127.0.0.1:{port}")
        self.assertNotIn("pw", json.dumps(res))
        self.assertIsNotNone(res["latency_ms"])

        # 已关闭的端口应快速返回 ok=False
        closed = test_proxy_connectivity(f"http://127.0.0.1:{port}", timeout_seconds=0.8)
        self.assertFalse(closed["ok"])
        self.assertTrue(closed["error"])


class AgyProfileStoreTests(unittest.TestCase):
    def test_crud_reload_proxy_and_active_delete_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "agy-profiles"
            state_file = Path(tmp) / "agy-profiles.json"
            store = AgyProfileStore(root, state_file=state_file)
            self.assertIsNone(store.get_active_profile())
            self.assertEqual(store.list_profiles(), [])

            p1 = store.create_profile("Team-A", activate=True, proxy_url="http://u:pw@127.0.0.1:8888")
            self.assertEqual(p1.name, "team-a")
            self.assertTrue(p1.active)
            self.assertTrue(p1.gemini_dir.is_dir())
            self.assertEqual(p1.masked_proxy, "http://127.0.0.1:8888")
            if os.name != "nt":
                self.assertEqual(state_file.stat().st_mode & 0o777, 0o600)

            with self.assertRaises(ConflictError):
                store.create_profile("team-a")

            with self.assertRaises(ConflictError):
                store.delete_profile("team-a", force=False)

            p1_updated = store.set_proxy("team-a", "")
            self.assertEqual(p1_updated.proxy_url, "")
            self.assertEqual(p1_updated.masked_proxy, "")

            # 跨实例重载应保持一致
            reloaded = AgyProfileStore(root, state_file=state_file)
            active = reloaded.get_active_profile()
            assert active is not None
            self.assertEqual(active.name, "team-a")

            reloaded.deactivate_profile()
            self.assertIsNone(reloaded.get_active_profile())
            reloaded.activate_profile("team-a")

            removed = reloaded.delete_profile("team-a", force=True)
            self.assertEqual(removed.name, "team-a")
            self.assertFalse(removed.home_dir.exists())
            self.assertIsNone(reloaded.get_active_profile())


class AgyUsageParsingTests(unittest.TestCase):
    def test_get_usage_parses_caches_and_handles_auth_error(self) -> None:
        reset_iso = (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat().replace("+00:00", "Z")
        envelope = {
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {"id": "g5h", "window": "5h", "remaining_fraction": 0.42, "reset_time": reset_iso}
                            ],
                        },
                        {
                            "name": "Claude and GPT models",
                            "buckets": [
                                {"id": "c5h", "window": "5h", "remaining_fraction": 0.0, "reset_time": reset_iso},
                                {"id": "cw", "window": "weekly", "remaining_fraction": 0.0, "disabled": True},
                            ],
                        },
                    ]
                }
            },
        }
        payload_json = json.dumps(envelope)
        call_counter = {"n": 0}
        ok_script = f"import sys; sys.stdout.write({payload_json!r})"
        err_script = "import sys; sys.stderr.write('Error: You are not logged into Antigravity'); sys.exit(1)"
        mode = {"script": ok_script}

        real_popen = subprocess.Popen

        def _fake_popen(_cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
            call_counter["n"] += 1
            return real_popen([sys.executable, "-X", "utf8", "-c", mode["script"]], **kwargs)

        provider = AgyProvider(cli_path="agy", transport="headless", usage_cache_ttl_seconds=600.0)
        with patch("codex_agy_api.providers.agy.find_agy_executable", return_value="agy"), patch(
            "codex_agy_api.providers.agy.subprocess.Popen", side_effect=_fake_popen
        ):
            first = provider.get_usage()
            second = provider.get_usage()
            third = provider.get_usage(force_refresh=True)
            mode["script"] = ok_script + "; sys.exit(1)"
            invalid = provider.get_usage(force_refresh=True)
            self.assertFalse(invalid["ok"])
            self.assertIsNone(invalid["authenticated"])
            mode["script"] = err_script
            failed = provider.get_usage(force_refresh=True)

        self.assertTrue(first["ok"])
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertFalse(third["cached"])
        self.assertEqual(call_counter["n"], 4)
        self.assertEqual(first["groups"][0]["buckets"][0]["remaining_percent"], 42.0)
        self.assertTrue(first["groups"][1]["buckets"][1]["disabled"])
        self.assertIsNone(first["groups"][1]["buckets"][1]["remaining_percent"])

        self.assertFalse(failed["ok"])
        self.assertFalse(failed["authenticated"])
        self.assertEqual(failed["groups"], [])
        self.assertEqual(active_process_count(), 0)

    def test_extract_exhausted_reset_seconds_matches_group(self) -> None:
        now = datetime.now(timezone.utc)
        usage = {
            "ok": True,
            "groups": [
                {
                    "name": "Gemini Models",
                    "buckets": [
                        {
                            "window": "5h",
                            "remaining_fraction": 0.0,
                            "reset_time": (now + timedelta(seconds=1800)).isoformat(),
                            "disabled": False,
                        }
                    ],
                },
                {
                    "name": "Claude and GPT models",
                    "buckets": [
                        {
                            "window": "5h",
                            "remaining_fraction": 0.0,
                            "reset_time": (now + timedelta(seconds=5400)).isoformat(),
                            "disabled": False,
                        },
                        {
                            "window": "weekly",
                            "remaining_fraction": 0.0,
                            "reset_time": (now + timedelta(days=3)).isoformat(),
                            "disabled": True,
                        },
                    ],
                },
            ],
        }
        claude_sec = AgyProvider.extract_exhausted_reset_seconds(usage, model="claude-sonnet-5-5-medium")
        gemini_sec = AgyProvider.extract_exhausted_reset_seconds(usage, model="gemini-4-carbon-medium")
        assert claude_sec is not None and gemini_sec is not None
        self.assertTrue(5350 <= claude_sec <= 5410)
        self.assertTrue(1750 <= gemini_sec <= 1810)

        healthy = _sample_usage_payload(claude_frac=0.9, gemini_frac=0.8)
        self.assertIsNone(AgyProvider.extract_exhausted_reset_seconds(healthy, model="claude-sonnet-5-5"))


class RouterAgyProfileTests(unittest.TestCase):
    def test_automatic_acp_capacity_sequential_rotation_and_overview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Settings(state_dir=Path(tmp), agy_api_key="test-agy")
            accounts = {n: _FakeAgyProvider(n) for n in "abcd"}
            router = ProviderRouter(cfg, agy_profiles_supported=True, agy_factory=lambda p: accounts[p.name])
            for n in accounts:
                router.create_agy_profile(n)
            router.set_rotation("agy", enabled=True, profiles=list(accounts))
            for n in accounts:
                router.get_agy_usage(agy_profile=n, force_refresh=True)
            for index, name in enumerate("abcd" * 5):
                result = router.chat(provider="agy", messages=(ChatMessage("user", "hi"),), model="gemini-test")
                self.assertEqual(result.profile, name)
                if index == 0:
                    meta = router.readiness(include_rotation=True)
                    self.assertEqual(meta["rotation"]["agy"]["next_profile"], "b")
                    self.assertTrue(meta["agy"]["acp_running"])
                    self.assertEqual(meta["agy"]["acp_running_count"], 1)
            self.assertEqual(sum(item.close_count for item in accounts.values()), 0)
            self.assertEqual(router.readiness()["agy"]["acp_running_count"], 4)
            accounts["a"].active_sessions = 1
            router.set_acp_limit(1)
            self.assertTrue(accounts["a"].is_acp_running())
            self.assertEqual(router.readiness()["agy"]["acp_running_count"], 1)
            self.assertEqual(router.set_acp_limit(0)["effective"], 4)
            router.set_rotation("agy", enabled=False, profiles=[])
            self.assertEqual(router.readiness()["agy"]["acp_limit"], 3)

    def test_group_reset_hint_does_not_borrow_another_models_reset(self) -> None:
        usage = _sample_usage_payload(gemini_frac=0.0, claude_frac=0.8, reset_in_sec=300)
        self.assertIsNone(AgyProvider.extract_exhausted_reset_seconds(usage, model="claude-test"))
        self.assertIsNotNone(AgyProvider.extract_exhausted_reset_seconds(usage, model="gemini-test"))

    def test_linux_strict_isolation_no_auto_rotation_usage_cooldown_and_lru(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            settings = Settings(
                state_dir=state_dir,

                agy_max_active_acp_profiles=2,
                provider_cooldown_seconds=3600,
            )
            store = AgyProfileStore(state_dir / "agy-profiles", state_file=state_dir / "agy-profiles.json")
            created: dict[str, _FakeAgyProvider] = {}

            def _factory(profile: AgyProfile) -> _FakeAgyProvider:
                inst = _FakeAgyProvider(profile.name)
                created[profile.name] = inst
                return inst

            router = ProviderRouter(
                settings,
                codex=_FakeCodexProvider(),
                agy_profile_store=store,
                agy_factory=_factory,
                agy_profiles_supported=True,
            )
            with patch("codex_agy_api.router.find_agy_executable", return_value="agy"):
                self.assertFalse(router.readiness()["checks"]["agy"])

            from codex_agy_api.providers.base import ChatMessage

            # 未激活任何 AGY Profile 时必须直接报错，绝不回退 ~/.gemini
            with self.assertRaises(ProviderConfigurationError):
                router.chat(provider="agy", messages=(ChatMessage(role="user", content="hi"),), model="agy/gemini-4-carbon-medium")

            router.create_agy_profile("p1", activate=True)
            router.create_agy_profile("p2", activate=False)
            router.create_agy_profile("p3", activate=False)

            res1 = router.chat(provider="agy", messages=(ChatMessage(role="user", content="hi"),), model="agy/gemini-4-carbon-medium")
            self.assertEqual(res1.content, "agy-p1-ok")
            self.assertEqual(res1.profile, "p1")

            # 显式头切换到 p2（不改变全局活跃 p1）
            res2 = router.chat(
                provider="agy",
                messages=(ChatMessage(role="user", content="hi"),),
                model="agy/gemini-4-carbon-medium",
                agy_profile="p2",
            )
            self.assertEqual(res2.profile, "p2")
            self.assertTrue(created["p1"].is_acp_running())
            self.assertTrue(created["p2"].is_acp_running())

            # LRU 上限为 2：使用 p3 时应关闭最早空闲的 p1
            res3 = router.chat(
                provider="agy",
                messages=(ChatMessage(role="user", content="hi"),),
                model="agy/gemini-4-carbon-medium",
                agy_profile="p3",
            )
            self.assertEqual(res3.profile, "p3")
            self.assertFalse(created["p1"].is_acp_running())
            self.assertTrue(created["p2"].is_acp_running())

            # p2 正在处理活跃会话时不应被 LRU 驱逐
            created["p2"].active_sessions = 1
            router.chat(provider="agy", messages=(ChatMessage(role="user", content="hi"),), model="agy/gemini-4-carbon-medium", agy_profile="p1")
            self.assertTrue(created["p2"].is_acp_running())
            created["p2"].active_sessions = 0

            # 额度耗尽且缺少 retry_after 时，回查 `/usage` 的 reset_time，且绝不自动切到 p2/p3
            p1_inst = created["p1"]
            p1_inst.raise_quota = True
            p1_inst.quota_retry_after = None
            p1_inst.usage_payload = _sample_usage_payload(gemini_frac=0.0, reset_in_sec=1200)
            p2_before = created["p2"].chat_calls
            p3_before = created["p3"].chat_calls
            with self.assertRaises(ProviderQuotaExceededError) as ctx:
                router.chat(provider="agy", messages=(ChatMessage(role="user", content="hi"),), model="agy/gemini-4-carbon-medium")
            self.assertEqual(created["p2"].chat_calls, p2_before)
            self.assertEqual(created["p3"].chat_calls, p3_before)
            assert ctx.exception.retry_after_seconds is not None
            self.assertTrue(1150 <= ctx.exception.retry_after_seconds <= 1210)
            self.assertGreater(router.cooldowns.remaining("agy:p1:gemini"), 1150)

            self.assertEqual(router.cooldowns.remaining("agy:p1"), 0)
            # 非 force 删除活跃 Profile 应抛 409 且不误杀正在运行的 ACP 进程
            created["p1"]._running = True
            with self.assertRaises(ConflictError):
                router.delete_agy_profile("p1", force=False)
            self.assertTrue(created["p1"].is_acp_running())

            # 改代理会关闭并驱逐旧实例
            router.set_agy_profile_proxy("p2", "http://u:pw@127.0.0.1:7890")
            self.assertFalse(created["p2"].is_acp_running())

            # 切换活跃与停用会关闭旧的空闲 ACP 进程
            router.activate_agy_profile("p2")
            self.assertFalse(created["p1"].is_acp_running())
            router.deactivate_agy_profile()
            self.assertIsNone(store.get_active_profile())

            # 强制删除清理目录与冷却
            router.delete_agy_profile("p1", force=True)
            self.assertEqual(router.cooldowns.remaining("agy:p1:gemini"), 0.0)

    def test_windows_rejects_profiles_but_keeps_host_account(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(state_dir=Path(tmp))
            host_agy = _FakeAgyProvider("host")
            router = ProviderRouter(
                settings,
                codex=_FakeCodexProvider(),
                agy=host_agy,
                agy_profiles_supported=False,
            )
            with self.assertRaises(BadRequestError) as ctx1:
                router.create_agy_profile("team-a")
            self.assertEqual(ctx1.exception.error_code, "agy_profiles_unsupported")

            from codex_agy_api.providers.base import ChatMessage

            with self.assertRaises(BadRequestError) as ctx2:
                router.chat(provider="agy", messages=(ChatMessage(role="user", content="hi"),), agy_profile="team-a")
            self.assertEqual(ctx2.exception.error_code, "agy_profiles_unsupported")

            res = router.chat(provider="agy", messages=(ChatMessage(role="user", content="hi"),), model="agy/gemini-4-carbon-medium")
            self.assertEqual(res.content, "agy-host-ok")
            usage = router.get_agy_usage()
            self.assertTrue(usage["ok"])
            self.assertIsNone(usage["profile"])


class AgyLoginManagerTests(unittest.TestCase):
    def test_login_wizard_start_finish_and_cancel(self) -> None:
        ok_script = (
            "import sys\n"
            "sys.stdout.write('\\x1b[32mOpen https://accounts.google.com/o/oauth2/auth?client_id=abc)\\x1b[0m\\n')\n"
            "sys.stdout.flush()\n"
            "line = sys.stdin.readline().strip()\n"
            "print('GOT=' + line, flush=True)\n"
            "sys.exit(0 if line == 'my-code-123' else 2)\n"
        )
        hang_script = (
            "import sys, time\n"
            "print('Waiting https://accounts.google.com/o/oauth2/auth?state=hang', flush=True)\n"
            "time.sleep(60)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            profile = AgyProfile(name="main", home_dir=Path(tmp) / "main", created_at="2026-01-01T00:00:00Z", active=True)
            mgr = AgyLoginManager(
                executable_resolver=lambda: "agy",
                popen_factory=_fake_login_popen_factory(ok_script),
                use_pty=False,
            )
            try:
                started = mgr.start(profile, wait_url_seconds=5.0)
                self.assertEqual(started["auth_url"], "https://accounts.google.com/o/oauth2/auth?client_id=abc")
                self.assertFalse(started["done"])

                with self.assertRaises(BadRequestError):
                    mgr.finish("main", "line1\nline2")

                finished = mgr.finish("main", "my-code-123", wait_seconds=5.0)
                self.assertTrue(finished["done"])
                self.assertEqual(finished["returncode"], 0)
            finally:
                mgr.close_all()
            self.assertEqual(active_process_count(), 0)

            mgr2 = AgyLoginManager(
                executable_resolver=lambda: "agy",
                popen_factory=_fake_login_popen_factory(hang_script),
                use_pty=False,
            )
            try:
                s2 = mgr2.start(profile, wait_url_seconds=5.0)
                self.assertIn("state=hang", s2["auth_url"])
                self.assertTrue(mgr2.cancel("main"))
                self.assertFalse(mgr2.cancel("main"))
            finally:
                mgr2.close_all()
            self.assertEqual(active_process_count(), 0)


class HttpPanelAndCliTests(unittest.TestCase):
    def test_http_v1_and_panel_agy_profile_routes(self) -> None:
        login_script = (
            "import sys\n"
            "print('Visit https://accounts.google.com/o/oauth2/auth?foo=bar', flush=True)\n"
            "code = sys.stdin.readline().strip()\n"
            "print('DONE' if code == 'ok-code' else 'BAD', flush=True)\n"
            "sys.exit(0 if code == 'ok-code' else 1)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            settings = Settings(
                state_dir=state_dir,
                agy_api_key="test-agy",
                panel_enabled=True,
                panel_password="admin-password-123",
                panel_update_check_hours=0,
                sse_heartbeat_seconds=0,
            )
            store = AgyProfileStore(state_dir / "agy-profiles", state_file=state_dir / "agy-profiles.json")
            router = ProviderRouter(
                settings,
                codex=_FakeCodexProvider(),
                agy_profile_store=store,
                agy_factory=lambda p: _FakeAgyProvider(p.name),
                agy_profiles_supported=True,
            )
            login_mgr = AgyLoginManager(
                executable_resolver=lambda: "agy",
                popen_factory=_fake_login_popen_factory(login_script),
                use_pty=False,
            )
            app = create_app(
                settings,
                router=router,
                panel_auth=PanelAuthManager(configured_password="admin-password-123", state_dir=state_dir),
                agy_login_manager=login_mgr,
            )
            with TestClient(app, headers={"x-api-key": "test-agy"}) as client:
                # 1. /agy/v1/profiles 创建、脱敏、代理更新、查额度、激活
                r_create = client.post(
                    "/agy/v1/profiles",
                    json={"name": "alpha", "activate": True, "proxy_url": "http://u:TOPSECRET@127.0.0.1:9999"},
                )
                self.assertEqual(r_create.status_code, 201)
                self.assertEqual(r_create.json()["proxy"], "http://127.0.0.1:9999")
                self.assertTrue(r_create.json()["has_proxy"])
                self.assertNotIn("TOPSECRET", r_create.text)

                client.post("/agy/v1/profiles", json={"name": "beta"})
                r_list = client.get("/agy/v1/profiles?include_usage=true")
                self.assertEqual(r_list.status_code, 200)
                self.assertTrue(r_list.json()["supported"])
                self.assertEqual(len(r_list.json()["profiles"]), 2)
                self.assertNotIn("TOPSECRET", r_list.text)

                r_usage = client.get("/agy/v1/usage", headers={"X-Agy-Profile": "beta"})
                self.assertEqual(r_usage.status_code, 200)
                self.assertEqual(r_usage.json()["profile"], "beta")

                # 2. X-Agy-Profile 请求头与响应头在三大对话端点上均生效
                r_chat = client.post(
                    "/agy/v1/chat/completions",
                    headers={"X-Agy-Profile": "beta"},
                    json={"model": "agy/gemini-4-carbon-medium", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(r_chat.status_code, 200)
                self.assertEqual(r_chat.headers.get("X-Agy-Profile"), "beta")
                self.assertIsNone(r_chat.headers.get("X-Codex-Profile"))
                self.assertEqual(r_chat.json()["choices"][0]["message"]["content"], "agy-beta-ok")

                r_resp = client.post(
                    "/agy/v1/responses",
                    headers={"X-Agy-Profile": "alpha"},
                    json={"model": "agy/gemini-4-carbon-medium", "input": "hi"},
                )
                self.assertEqual(r_resp.status_code, 200)
                self.assertEqual(r_resp.headers.get("X-Agy-Profile"), "alpha")

                r_ant = client.post(
                    "/agy/v1/messages",
                    headers={"X-Agy-Profile": "beta"},
                    json={"model": "agy/claude-sonnet-5-5-medium", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(r_ant.status_code, 200)
                self.assertEqual(r_ant.headers.get("X-Agy-Profile"), "beta")

                # 3. 面板登录与登录向导路由
                self.assertEqual(client.get("/panel/api/agy/profiles").status_code, 401)
                self.assertEqual(
                    client.post(
                        "/panel/api/auth/login",
                        headers={"X-Panel-CSRF": "1"},
                        json={"password": "admin-password-123"},
                    ).status_code,
                    200,
                )
                p_list = client.get("/panel/api/agy/profiles")
                self.assertEqual(p_list.status_code, 200)
                self.assertTrue(p_list.json()["supported"])
                self.assertNotIn("TOPSECRET", p_list.text)

                p_start = client.post("/panel/api/agy/profiles/alpha/login/start", headers={"X-Panel-CSRF": "1"})
                self.assertEqual(p_start.status_code, 200)
                self.assertIn("foo=bar", p_start.json()["auth_url"])

                p_stat = client.get("/panel/api/agy/profiles/alpha/login/status")
                self.assertEqual(p_stat.status_code, 200)
                self.assertTrue(p_stat.json()["active"])
                self.assertEqual(router.account_state("agy:alpha"), "logging_in")

                p_fin = client.post(
                    "/panel/api/agy/profiles/alpha/login/finish",
                    headers={"X-Panel-CSRF": "1"},
                    json={"code": "ok-code"},
                )
                self.assertEqual(p_fin.status_code, 200)
                self.assertTrue(p_fin.json()["done"])
                self.assertEqual(p_fin.json()["returncode"], 0)
                self.assertEqual(client.get("/panel/api/agy/profiles").json()["rotation"]["states"]["alpha"], "logging_in")

                verified = client.get("/panel/api/agy/usage?profile=alpha&force_refresh=true").json()
                self.assertEqual(verified["state"], "verified")
                client.get("/panel/api/agy/profiles/alpha/login/status").raise_for_status()
                self.assertEqual(router.account_state("agy:alpha"), "verified")

                # 清空代理 & 停用 & 删除
                self.assertEqual(
                    client.put("/agy/v1/profiles/alpha/proxy", json={"proxy_url": ""}).json()["has_proxy"],
                    False,
                )
                self.assertEqual(client.post("/agy/v1/profiles/beta/activate").json()["active"], True)
                self.assertEqual(client.delete("/agy/v1/profiles/alpha").json()["deleted"], "alpha")
                self.assertEqual(client.post("/agy/v1/profiles/deactivate").json()["active_profile"], None)
            self.assertEqual(active_process_count(), 0)

    def test_windows_panel_and_v1_graceful_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(
                agy_api_key="test-agy",
                state_dir=Path(tmp),
                panel_enabled=True,
                panel_password="admin-password-123",
                panel_update_check_hours=0,
            )
            router = ProviderRouter(
                settings,
                codex=_FakeCodexProvider(),
                agy=_FakeAgyProvider("host"),
                agy_profiles_supported=False,
            )
            app = create_app(settings, router=router)
            with TestClient(app, headers={"x-api-key": "test-agy"}) as client:
                r_list = client.get("/agy/v1/profiles")
                self.assertEqual(r_list.status_code, 200)
                self.assertFalse(r_list.json()["supported"])
                self.assertEqual(client.post("/agy/v1/profiles", json={"name": "x"}).status_code, 400)
                self.assertEqual(client.get("/agy/v1/usage").json()["ok"], True)

                client.post(
                    "/panel/api/auth/login",
                    headers={"X-Panel-CSRF": "1"},
                    json={"password": "admin-password-123"},
                )
                p_list = client.get("/panel/api/agy/profiles")
                self.assertEqual(p_list.status_code, 200)
                self.assertFalse(p_list.json()["supported"])
                self.assertTrue(p_list.json()["reason"])

    def test_settings_env_and_cli_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_dir = Path(tmp) / "custom-agy"
            with patch.dict(
                os.environ,
                {
                    "STATE_DIR": tmp,
                    "AGY_PROFILES_DIR": str(custom_dir),
                    "AGY_MAX_ACTIVE_ACP_PROFILES": "5",
                },
                clear=False,
            ):
                cfg = Settings.from_env()
                self.assertEqual(cfg.resolved_agy_profiles_dir, custom_dir)
                self.assertEqual(cfg.agy_max_active_acp_profiles, 5)

                with patch("codex_agy_api.cli.supports_isolated_agy_profiles", return_value=True):
                    self.assertEqual(cli_main(["agy-profiles", "create", "dev", "--activate", "--proxy", "http://127.0.0.1:8080"]), 0)
                    self.assertEqual(cli_main(["agy-profiles", "list", "--json"]), 0)
                    self.assertEqual(cli_main(["agy-profiles", "proxy", "dev", "clear"]), 0)
                    self.assertEqual(cli_main(["agy-profiles", "deactivate"]), 0)
                    self.assertEqual(cli_main(["agy-profiles", "use", "dev"]), 0)
                    self.assertEqual(cli_main(["agy-profiles", "delete", "dev", "--force"]), 0)

                with patch("codex_agy_api.cli.supports_isolated_agy_profiles", return_value=False):
                    self.assertEqual(cli_main(["agy-profiles", "create", "win"]), 1)


class ManualSwitchHelperTests(unittest.TestCase):
    def test_score_agy_usage_handles_groups_bottleneck_and_disabled(self) -> None:
        self.assertIsNone(score_agy_usage(None))
        self.assertIsNone(score_agy_usage({"ok": False, "error": "err"}))
        self.assertIsNone(score_agy_usage({"ok": True, "authenticated": False, "groups": []}))
        with self.assertRaises(BadRequestError):
            score_agy_usage(_sample_usage_payload(), group="invalid")

        # 同组内 weekly=0% 时即使 5h=80% 也视为该组已耗尽
        blocked_weekly = {
            "ok": True,
            "authenticated": True,
            "groups": [
                {
                    "name": "Gemini Models",
                    "buckets": [
                        {"window": "5h", "remaining_fraction": 0.8, "disabled": False},
                        {"window": "weekly", "remaining_fraction": 0.0, "disabled": False},
                    ],
                },
                {
                    "name": "Claude and GPT models",
                    "buckets": [
                        {"window": "5h", "remaining_fraction": 0.0, "disabled": True},
                        {"window": "weekly", "remaining_fraction": 0.65, "disabled": False},
                    ],
                },
            ],
        }
        self.assertIsNone(score_agy_usage(blocked_weekly, group="gemini"))
        claude_score = score_agy_usage(blocked_weekly, group="claude")
        assert claude_score is not None
        self.assertEqual(claude_score.remaining_percent, 65.0)
        all_score = score_agy_usage(blocked_weekly, group="all")
        assert all_score is not None
        self.assertEqual(all_score.group_name, "Claude and GPT models")
        self.assertEqual(all_score.remaining_percent, 65.0)

    def test_router_activate_best_agy_cache_first_auto_refresh_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            settings = Settings(state_dir=state_dir)
            store = AgyProfileStore(state_dir / "agy-profiles", state_file=state_dir / "agy-profiles.json")
            instances: dict[str, _FakeAgyProvider] = {
                "p1": _FakeAgyProvider("p1", usage_payload=_sample_usage_payload(claude_frac=0.99, gemini_frac=0.99), running=True),
                "p2": _FakeAgyProvider("p2", usage_payload=_sample_usage_payload(claude_frac=0.9, gemini_frac=0.1)),
                "p3": _FakeAgyProvider("p3", usage_payload=_sample_usage_payload(claude_frac=0.2, gemini_frac=0.8)),
                "p4": _FakeAgyProvider("p4", usage_payload=_sample_usage_payload(claude_frac=0.95, gemini_frac=0.95)),
            }
            router = ProviderRouter(
                settings,
                codex=_FakeCodexProvider(),
                agy_profile_store=store,
                agy_factory=lambda p: instances[p.name],
                agy_profiles_supported=True,
            )
            router.create_agy_profile("p1", activate=True)
            with self.assertRaises(ConflictError):
                router.activate_best_agy_profile()

            for name in ("p2", "p3", "p4"):
                router.create_agy_profile(name)
            # 先把 p1 缓存进 router 以便验证切换后会关闭其空闲 ACP；把 p4 放入冷却以验证跳过
            router._get_or_create_agy_provider(store.get_profile("p1"), evict_others=False)
            router.cooldowns.mark_exhausted("agy:p4", 600.0)

            # 首次无任何缓存 → 自动并行刷新 `/usage`；group=gemini 应选中 p3 (80%)
            activated, prev, score, refreshed = router.activate_best_agy_profile(group="gemini")
            self.assertEqual(prev, "p1")
            self.assertEqual(activated.profile.name, "p3")
            self.assertEqual(score.remaining_percent, 80.0)
            self.assertTrue(refreshed)
            self.assertFalse(instances["p1"].is_acp_running())
            self.assertEqual(instances["p4"].usage_calls, 0)

            # 再次切 group=claude → p1 还未缓存，但 p2 已缓存 90%，直接命中缓存秒切不重刷
            p2_calls_before = instances["p2"].usage_calls
            p1_calls_before = instances["p1"].usage_calls
            activated2, prev2, score2, refreshed2 = router.activate_best_agy_profile(group="claude")
            self.assertEqual(prev2, "p3")
            self.assertEqual(activated2.profile.name, "p2")
            self.assertEqual(score2.remaining_percent, 90.0)
            self.assertFalse(refreshed2)
            self.assertEqual(instances["p2"].usage_calls, p2_calls_before)
            self.assertEqual(instances["p1"].usage_calls, p1_calls_before)

            # 其余候选全部耗尽时，先刷新再抛 ConflictError
            for name in ("p1", "p3"):
                instances[name].usage_payload = _sample_usage_payload(claude_frac=0.0, gemini_frac=0.0)
                instances[name]._usage_cache = dict(instances[name].usage_payload)
            with self.assertRaises(ConflictError):
                router.activate_best_agy_profile(group="all")

    def test_router_activate_next_codex_wraps_and_skips_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            settings = Settings(state_dir=state_dir)
            cstore = CodexProfileStore(state_dir / "codex-profiles", state_file=state_dir / "codex-profiles.json")
            router = ProviderRouter(settings, agy=_FakeAgyProvider("host"), profile_store=cstore)
            router.create_codex_profile("a", activate=True)
            with self.assertRaises(ConflictError):
                router.activate_next_codex_profile()
            router.create_codex_profile("b")
            router.create_codex_profile("c")
            router.cooldowns.mark_exhausted("codex:b", 300.0)

            act1, prev1 = router.activate_next_codex_profile()
            self.assertEqual((prev1, act1.profile.name), ("a", "c"))
            # 绕回 a
            act2, prev2 = router.activate_next_codex_profile()
            self.assertEqual((prev2, act2.profile.name), ("c", "a"))

            router.cooldowns.mark_exhausted("codex:c", 300.0)
            with self.assertRaises(ConflictError):
                router.activate_next_codex_profile()

    def test_panel_endpoints_and_cli_use_best_use_next(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            settings = Settings(
                state_dir=state_dir,
                panel_enabled=True,
                panel_password="admin-password-123",
                panel_update_check_hours=0,
            )
            astore = AgyProfileStore(state_dir / "agy-profiles", state_file=state_dir / "agy-profiles.json")
            cstore = CodexProfileStore(state_dir / "codex-profiles", state_file=state_dir / "codex-profiles.json")
            agy_map = {
                "a1": _FakeAgyProvider("a1", usage_payload=_sample_usage_payload(claude_frac=0.0, gemini_frac=0.0)),
                "a2": _FakeAgyProvider("a2", usage_payload=_sample_usage_payload(claude_frac=0.4, gemini_frac=0.4)),
                "a3": _FakeAgyProvider("a3", usage_payload=_sample_usage_payload(claude_frac=0.85, gemini_frac=0.85)),
            }
            router = ProviderRouter(
                settings,
                profile_store=cstore,
                codex_factory=lambda _p: _FakeCodexProvider(),
                agy_profile_store=astore,
                agy_factory=lambda p: agy_map[p.name],
                agy_profiles_supported=True,
            )
            router.create_agy_profile("a1", activate=True)
            router.create_agy_profile("a2")
            router.create_agy_profile("a3")
            router.create_codex_profile("c1", activate=True)
            router.create_codex_profile("c2")

            app = create_app(settings, router=router)
            with TestClient(app) as client:
                client.post(
                    "/panel/api/auth/login",
                    headers={"X-Panel-CSRF": "1"},
                    json={"password": "admin-password-123"},
                )
                r_best = client.post(
                    "/panel/api/agy/profiles/activate-best",
                    headers={"X-Panel-CSRF": "1"},
                    json={"group": "all"},
                )
                self.assertEqual(r_best.status_code, 200)
                self.assertEqual(r_best.json()["profile"]["name"], "a3")
                self.assertEqual(r_best.json()["previous_profile"], "a1")

                r_next = client.post("/panel/api/profiles/activate-next", headers={"X-Panel-CSRF": "1"})
                self.assertEqual(r_next.status_code, 200)
                self.assertEqual(r_next.json()["profile"]["name"], "c2")

            # CLI `profiles use-next` 与 `agy-profiles use-best`
            with patch.dict(os.environ, {"STATE_DIR": tmp}, clear=False), patch(
                "codex_agy_api.cli.supports_isolated_agy_profiles", return_value=True
            ), patch(
                "codex_agy_api.providers.agy.AgyProvider.get_usage",
                side_effect=lambda self=None, force_refresh=False: _sample_usage_payload(claude_frac=0.5, gemini_frac=0.5),
            ):
                self.assertEqual(cli_main(["profiles", "use-next"]), 0)
                self.assertEqual(cli_main(["agy-profiles", "use-best", "--group", "gemini"]), 0)
            self.assertEqual(cstore.get_active_profile().name, "c1")  # type: ignore[union-attr]
            # a3 原为活跃，a1 与 a2 同分时按字典序稳定选 a1
            self.assertEqual(astore.get_active_profile().name, "a1")  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
