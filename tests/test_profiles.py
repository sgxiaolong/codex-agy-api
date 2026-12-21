"""Offline unit tests for explicit manual Codex profile management."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from codex_agy_api.app import create_app
from codex_agy_api.cli import main as cli_main
from codex_agy_api.config import Settings
from codex_agy_api.cooldown import CooldownStore
from codex_agy_api.errors import (
    BadRequestError,
    ConflictError,
    ProviderConfigurationError,
    ProviderQuotaExceededError,
)
from codex_agy_api.profiles import CodexProfile, CodexProfileStore
from codex_agy_api.providers.base import CatalogResult, ChatMessage, ChatResult, ImageResult, ModelEntry
from codex_agy_api.router import ProviderRouter


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "navy").save(buf, format="PNG")
    return buf.getvalue()


class _FakeProfileCodexProvider:
    def __init__(self, profile: CodexProfile, *, quota: bool = False, ready: bool = True) -> None:
        self.name = "codex"
        self.profile = profile
        self.codex_home = profile.codex_home
        self.quota = quota
        self.ready = ready
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return self.ready

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        return CatalogResult(
            models=[ModelEntry(f"gpt-{self.profile.name}", f"GPT {self.profile.name}", "codex")],
            source="live",
        )

    def chat(self, request):
        self.calls.append(f"chat:{request.model}")
        if self.quota:
            raise ProviderQuotaExceededError("limit", provider="codex", retry_after_seconds=120)
        return ChatResult(content=f"reply-from-{self.profile.name}", provider="codex", model=request.model)

    def stream_chat(self, request):
        self.calls.append(f"stream:{request.model}")
        if self.quota:
            raise ProviderQuotaExceededError("limit", provider="codex", retry_after_seconds=120)
        yield f"chunk-{self.profile.name}"

    def generate_image(self, request):
        self.calls.append(f"image:{request.model}")
        if self.quota:
            raise ProviderQuotaExceededError("limit", provider="codex", retry_after_seconds=120)
        return ImageResult(
            png_bytes=_png_bytes(),
            provider="codex",
            model=request.model,
            size=(64, 64),
            raw_size=(64, 64),
        )


class _FakeAgyProvider:
    name = "agy"

    def __init__(self, *, ready: bool = True) -> None:
        self.ready = ready
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return self.ready

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        return CatalogResult(models=[ModelEntry("gemini-test", "Gemini Test", "agy")], source="live")

    def chat(self, request):
        self.calls.append(f"chat:{request.model}")
        return ChatResult(content="reply-from-agy", provider="agy", model=request.model)

    def stream_chat(self, request):
        self.calls.append(f"stream:{request.model}")
        yield "chunk-agy"

    def generate_image(self, request):
        self.calls.append(f"image:{request.model}")
        return ImageResult(
            png_bytes=_png_bytes(),
            provider="agy",
            model=request.model,
            size=(64, 64),
            raw_size=(64, 64),
        )


class CodexProfileStoreTests(unittest.TestCase):
    def test_no_default_profile_and_lazy_directory_creation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "codex-profiles"
            state = Path(tmp) / "codex-profiles.json"
            store = CodexProfileStore(root, state_file=state)
            self.assertFalse(root.exists())
            self.assertFalse(state.exists())
            self.assertEqual(store.list_profiles(), [])
            self.assertIsNone(store.get_active_profile())

            created = store.create_profile("Work")
            self.assertEqual(created.name, "work")
            self.assertFalse(created.active)
            self.assertTrue((root / "work").is_dir())
            self.assertTrue(state.is_file())

    def test_rejects_invalid_and_reserved_names_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CodexProfileStore(Path(tmp) / "profiles", state_file=Path(tmp) / "state.json")
            for bad in ("", "   ", "../escape", "a/b", "a\\b", ".hidden", "active", "deactivate", "CON", "nul", "x.", "a" * 65):
                with self.subTest(name=bad), self.assertRaises(BadRequestError):
                    store.create_profile(bad)

            store.create_profile("Alpha")
            with self.assertRaises(ConflictError):
                store.create_profile("alpha")

    def test_cross_instance_reload_and_active_delete_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "profiles"
            state = Path(tmp) / "state.json"
            server_store = CodexProfileStore(root, state_file=state)
            cli_store = CodexProfileStore(root, state_file=state)

            cli_store.create_profile("aa", activate=True)
            cli_store.create_profile("bb")
            self.assertEqual(server_store.get_active_profile().name, "aa")

            # 等长名称快速切换，确保不依赖低精度 mtime
            cli_store.activate_profile("bb")
            self.assertEqual(server_store.get_active_profile().name, "bb")

            with self.assertRaises(ConflictError):
                server_store.delete_profile("bb")

            removed = server_store.delete_profile("bb", force=True)
            self.assertEqual(removed.name, "bb")
            self.assertFalse((root / "bb").exists())
            self.assertIsNone(server_store.get_active_profile())
            self.assertIsNone(cli_store.get_active_profile())

    def test_settings_env_uses_profiles_dir_and_ignores_codex_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            custom_dir = Path(tmp) / "custom-profiles"
            env = {
                "PYTHON_DOTENV_DISABLED": "1",
                "STATE_DIR": str(state_dir),
                "CODEX_HOME": str(Path(tmp) / "legacy-home"),
                "CODEX_PROFILES_DIR": "",
            }
            with patch.dict(os.environ, env, clear=False):
                cfg = Settings.from_env(load_dotenv_file=False)
            self.assertEqual(cfg.resolved_codex_profiles_dir, state_dir / "codex-profiles")
            self.assertEqual(cfg.resolved_codex_profiles_state_file, state_dir / "codex-profiles.json")
            self.assertFalse(hasattr(cfg, "codex_home"))

            env_override = {
                "PYTHON_DOTENV_DISABLED": "1",
                "STATE_DIR": "",
                "CODEX_PROFILES_DIR": str(custom_dir),
            }
            with patch.dict(os.environ, env_override, clear=False):
                cfg_override = Settings.from_env(load_dotenv_file=False)
            self.assertEqual(cfg_override.resolved_codex_profiles_dir, custom_dir)
            self.assertEqual(cfg_override.resolved_codex_profiles_state_file, custom_dir / ".profiles.json")


class CodexProfileRoutingAndApiTests(unittest.TestCase):
    def _build_env(self, tmp: str, *, api_key: str = "", host: str = "127.0.0.1"):
        state_dir = Path(tmp) / "state"
        settings = Settings(host=host, codex_api_key=api_key or "test-codex", agy_api_key="test-agy", state_dir=state_dir)
        providers: dict[str, _FakeProfileCodexProvider] = {}
        agy = _FakeAgyProvider()

        def factory(profile: CodexProfile) -> _FakeProfileCodexProvider:
            inst = _FakeProfileCodexProvider(profile)
            providers[profile.name] = inst
            return inst

        router = ProviderRouter(settings, agy=agy, codex_factory=factory)
        client = TestClient(create_app(settings, router=router))
        if not api_key:
            client.headers["x-api-key"] = "test-codex"
        return settings, router, client, providers, agy

    def test_requires_explicit_profile_for_codex_but_allows_agy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, router, client, providers, agy = self._build_env(tmp)
            self.assertEqual(client.get("/readiness").status_code, 503)
            router.health.observe_usage("agy", {"ok": True, "authenticated": True})
            ready = client.get("/readiness")
            self.assertEqual(ready.status_code, 200)
            self.assertFalse(ready.json()["checks"]["codex"])
            self.assertEqual(ready.json()["codex"], {"active_profile": None, "profiles_count": 0})

            # 未激活 Profile 时调用 Codex 直接 400，且不悄悄回退到 agy
            with self.assertRaises(ProviderConfigurationError):
                router.chat(provider="codex", messages=(ChatMessage("user", "hi"),))
            self.assertEqual(agy.calls, [])
            self.assertEqual(providers, {})

            # 显式调用 agy 依然可用
            agy_resp = client.post(
                "/agy/v1/chat/completions", headers={"x-api-key": "test-agy"},
                json={"model": "agy/gemini-test", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(agy_resp.status_code, 200)
            self.assertEqual(agy_resp.headers["x-provider"], "agy")
            self.assertNotIn("x-codex-profile", agy_resp.headers)

            # /codex/v1/models 不崩溃，标记 codex 无活跃 profile
            models_resp = client.get("/codex/v1/models")
            self.assertEqual(models_resp.status_code, 200)
            self.assertIsNone(models_resp.json()["providers"]["codex"]["profile"])

    def test_manual_switch_and_header_override_never_auto_failover_across_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, _, client, providers, agy = self._build_env(tmp)

            r_work = client.post("/codex/v1/profiles", json={"name": "work", "activate": True})
            self.assertEqual(r_work.status_code, 201)
            self.assertTrue(r_work.json()["active"])
            self.assertIn("profiles login work", r_work.json()["login_command"])

            r_personal = client.post("/codex/v1/profiles", json={"name": "personal", "activate": False})
            self.assertEqual(r_personal.status_code, 201)
            self.assertFalse(r_personal.json()["active"])

            # 默认命中当前活跃 Profile: work
            resp1 = client.post(
                "/codex/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(resp1.status_code, 200)
            self.assertEqual(resp1.json()["choices"][0]["message"]["content"], "reply-from-work")
            self.assertEqual(resp1.headers["x-codex-profile"], "work")

            # 单次请求通过 X-Codex-Profile 显式指定 personal（覆盖 chat / stream / image / models）
            resp2 = client.post(
                "/codex/v1/chat/completions",
                headers={"X-Codex-Profile": "personal"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(resp2.json()["choices"][0]["message"]["content"], "reply-from-personal")
            self.assertEqual(resp2.headers["x-codex-profile"], "personal")

            stream_resp = client.post(
                "/codex/v1/chat/completions",
                headers={"X-Codex-Profile": "personal"},
                json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(stream_resp.status_code, 200)
            self.assertEqual(stream_resp.headers["x-codex-profile"], "personal")
            self.assertIn("chunk-personal", stream_resp.text)

            img_resp = client.post(
                "/codex/v1/images/generations",
                headers={"X-Codex-Profile": "personal"},
                json={"prompt": "sun", "model": "gpt-image-2"},
            )
            self.assertEqual(img_resp.status_code, 200)
            self.assertEqual(img_resp.headers["x-codex-profile"], "personal")

            models_personal = client.get("/codex/v1/models?provider=codex", headers={"X-Codex-Profile": "personal"})
            self.assertEqual(models_personal.status_code, 200)
            self.assertEqual(models_personal.json()["providers"]["codex"]["profile"], "personal")

            # 不存在的 X-Codex-Profile 立即 404
            missing = client.post(
                "/codex/v1/chat/completions",
                headers={"X-Codex-Profile": "ghost"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(missing.status_code, 404)

            # work 额度耗尽且禁用 agy 时，必须返回 429，绝不自动切到 personal
            providers["work"].quota = True
            personal_calls_before = len(providers["personal"].calls)
            exhausted = client.post(
                "/codex/v1/chat/completions",
                headers={"X-Provider-Priority": "codex"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(exhausted.status_code, 429)
            self.assertEqual(len(providers["personal"].calls), personal_calls_before)

            # 冷却期间也必须留在 Codex 渠道。
            repeated = client.post(
                "/codex/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(repeated.status_code, 429)
            self.assertEqual(len(providers["personal"].calls), personal_calls_before)
            self.assertEqual(agy.calls, [])

            # 手动激活 personal 后，不受 work 的冷却影响
            act = client.post("/codex/v1/profiles/personal/activate")
            self.assertEqual(act.status_code, 200)
            self.assertTrue(act.json()["active"])
            resp3 = client.post(
                "/codex/v1/chat/completions",
                headers={"X-Provider-Priority": "codex"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(resp3.status_code, 200)
            self.assertEqual(resp3.headers["x-codex-profile"], "personal")

            # 删除 work 时清理其模型缓存与冷却记录
            cache_file = settings.resolved_state_dir / "codex-models-work.json"
            cache_file.write_text("{}", encoding="utf-8")
            deleted = client.delete("/codex/v1/profiles/work")
            self.assertEqual(deleted.status_code, 200)
            self.assertFalse(cache_file.exists())
            ready_after = client.get("/readiness").json()
            self.assertNotIn("codex:work", ready_after["cooldowns_seconds"])

            # 删除活跃 personal 需 force=true
            self.assertEqual(client.delete("/codex/v1/profiles/personal").status_code, 409)
            self.assertEqual(client.delete("/codex/v1/profiles/personal?force=true").status_code, 200)
            self.assertIsNone(client.get("/codex/v1/profiles").json()["active_profile"])

    def test_profile_endpoints_respect_api_key_and_deactivate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, _, client, _, _ = self._build_env(tmp, api_key="secret")
            self.assertEqual(client.get("/codex/v1/profiles").status_code, 401)
            headers = {"Authorization": "Bearer secret"}
            self.assertEqual(
                client.post("/codex/v1/profiles", headers=headers, json={"name": "dev", "activate": True}).status_code,
                201,
            )
            with patch("codex_agy_api.router.check_codex_login_status", return_value="Logged in using ChatGPT"):
                listed = client.get("/codex/v1/profiles?check_login=true", headers=headers)
            self.assertEqual(listed.status_code, 200)
            self.assertTrue(listed.json()["profiles"][0]["logged_in"])

            deact = client.post("/codex/v1/profiles/deactivate", headers=headers)
            self.assertEqual(deact.status_code, 200)
            self.assertIsNone(deact.json()["active_profile"])


class CodexProfileCliTests(unittest.TestCase):
    def _run_cli(self, argv: list[str], env_extra: dict[str, str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1", **env_extra}, clear=False), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = cli_main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_cli_lifecycle_and_login_passthrough(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            env = {"STATE_DIR": str(state_dir), "CODEX_PROFILES_DIR": ""}

            code, out, _ = self._run_cli(["profiles", "create", "work", "--activate"], env)
            self.assertEqual(code, 0)
            expected_home = state_dir / "codex-profiles" / "work"
            self.assertTrue(expected_home.is_dir())
            self.assertIn("work", out)

            code, out, _ = self._run_cli(["profiles", "list", "--no-status", "--json"], env)
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertEqual(data["active_profile"], "work")
            self.assertEqual(len(data["profiles"]), 1)

            captured: dict[str, object] = {}

            def fake_run(cmd, *, env, shell, check):
                captured["cmd"] = cmd
                captured["codex_home"] = env["CODEX_HOME"]
                return subprocess.CompletedProcess(cmd, 0)

            with patch("codex_agy_api.cli.find_codex_executable", return_value="fake-codex"), \
                    patch("codex_agy_api.cli.subprocess.run", side_effect=fake_run):
                code, _, _ = self._run_cli(["profiles", "login", "work", "--", "--device-auth"], env)
            self.assertEqual(code, 0)
            self.assertEqual(captured["cmd"], ["fake-codex", "login", "--device-auth"])
            self.assertEqual(Path(str(captured["codex_home"])), expected_home.resolve())

            with patch("codex_agy_api.cli.check_codex_login_status", return_value="Logged in using API key"):
                code, out, _ = self._run_cli(["profiles", "status"], env)
            self.assertEqual(code, 0)
            self.assertIn("Logged in using API key", out)

            # 写入假缓存与冷却，验证 CLI delete --force 会一并清理
            cache_file = state_dir / "codex-models-work.json"
            cache_file.write_text("{}", encoding="utf-8")
            CooldownStore(state_file=state_dir / "cooldowns.json").mark_exhausted("codex:work", 300)

            code, _, err = self._run_cli(["profiles", "delete", "work"], env)
            self.assertEqual(code, 1)
            self.assertIn("currently active", err)

            code, _, _ = self._run_cli(["profiles", "delete", "work", "--force"], env)
            self.assertEqual(code, 0)
            self.assertFalse(expected_home.exists())
            self.assertFalse(cache_file.exists())
            self.assertNotIn("codex:work", CooldownStore(state_file=state_dir / "cooldowns.json").snapshot())


if __name__ == "__main__":
    unittest.main()
