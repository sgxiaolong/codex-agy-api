"""Offline tests for the built-in Web management panel, auth, event log, live concurrency, updater, and scripts."""
from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from codex_agy_api.app import create_app
from codex_agy_api.config import Settings, get_project_root
from codex_agy_api.events import EventLog
from codex_agy_api.panel import PanelAuthManager
from codex_agy_api.profiles import CodexProfileStore
from codex_agy_api.providers.base import CatalogResult, ChatResult, ImageResult, ModelEntry
from codex_agy_api.router import ProviderRouter
from codex_agy_api.updater import UpdateManager, parse_latest_changelog_entry, parse_semver


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "green").save(buf, format="PNG")
    return buf.getvalue()


class _StubProvider:
    def __init__(self, name: str):
        self.name = name

    def is_available(self) -> bool:
        return True

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        return CatalogResult(models=[ModelEntry(f"{self.name}-m", f"{self.name} M", self.name)], source="live")

    def chat(self, request):
        return ChatResult(
            content="panel reply",
            reasoning="panel thought",
            provider=self.name,
            model=request.model or f"{self.name}-m",
            prompt_tokens=8,
            completion_tokens=4,
        )

    def stream_chat(self, request):
        yield "panel reply"

    def generate_image(self, request):
        return ImageResult(png_bytes=_png_bytes(), provider=self.name, model="gpt-image-2", size=(64, 64), raw_size=(64, 64))


class EventLogAndAuthTests(unittest.TestCase):
    def test_event_log_ring_buffer_and_filtering(self) -> None:
        log = EventLog(max_entries=10)
        for idx in range(15):
            log.record("failover" if idx % 2 == 0 else "system", f"msg-{idx}")
        recent = log.recent(limit=20)
        self.assertEqual(len(recent), 10)
        self.assertEqual(recent[0]["message"], "msg-14")
        filtered = log.recent(limit=20, category="failover")
        self.assertTrue(all(item["category"] == "failover" for item in filtered))

    def test_panel_auth_initial_password_change_and_rate_limit(self) -> None:
        now = {"t": 1000.0}
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            auth = PanelAuthManager(state_dir=state_dir, clock=lambda: now["t"])
            init_file = auth.initial_password_file
            assert init_file is not None and init_file.is_file()
            initial_pwd = init_file.read_text(encoding="utf-8").strip()
            self.assertTrue(auth.using_initial_password)

            tok1, _ = auth.login(initial_pwd, client_ip="10.0.0.1")
            tok2, _ = auth.login(initial_pwd, client_ip="10.0.0.2")
            assert tok1 and tok2
            auth.change_password(initial_pwd, "new-strong-pass-123", keep_token=tok1)
            self.assertFalse(init_file.exists())
            self.assertFalse(auth.using_initial_password)
            self.assertTrue(auth.is_authenticated(tok1))
            self.assertFalse(auth.is_authenticated(tok2))

            # 重启加载哈希，新密码仍有效
            reloaded = PanelAuthManager(state_dir=state_dir, clock=lambda: now["t"])
            tok3, _ = reloaded.login("new-strong-pass-123", client_ip="10.0.0.1")
            self.assertIsNotNone(tok3)

            # 连续失败 10 次触发 IP 限流
            for _ in range(10):
                tok, _ = reloaded.login("wrong-password", client_ip="10.0.0.9")
                self.assertIsNone(tok)
            tok_blocked, wait = reloaded.login("new-strong-pass-123", client_ip="10.0.0.9")
            self.assertIsNone(tok_blocked)
            self.assertGreater(wait, 0)


class PanelHttpApiTests(unittest.TestCase):
    def test_panel_login_csrf_overview_concurrency_profiles_and_playground(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            settings = Settings(
                state_dir=state_dir,
                panel_enabled=True,
                panel_password="",
                panel_update_check_hours=0,
                sse_heartbeat_seconds=0,
                codex_text_concurrency=2,
                codex_image_concurrency=2,
            )
            store = CodexProfileStore(state_dir / "codex-profiles", state_file=state_dir / "codex-profiles.json")
            router = ProviderRouter(
                settings,
                agy=_StubProvider("agy"),
                profile_store=store,
                codex_factory=lambda _p: _StubProvider("codex"),
            )
            updater = UpdateManager(
                repo="example/repo",
                check_interval_hours=0,
                enable_self_update=False,
                current_version="0.1.1",
                fetch_fn=lambda _u: "# Changelog\n\n## [0.2.0] - 2026-12-20\n- New stuff\n",
            )
            app = create_app(settings, router=router, updater=updater)
            client = TestClient(app)
            init_pwd = (state_dir / "panel-initial-password.txt").read_text(encoding="utf-8").strip()

            # 内容协商：JSON 客户端拿到状态 JSON，浏览器拿到 HTML 面板
            json_root = client.get("/", headers={"Accept": "application/json"})
            self.assertEqual(json_root.status_code, 200)
            self.assertEqual(json_root.json()["panel"], "/panel")
            html_root = client.get("/", headers={"Accept": "text/html"})
            self.assertEqual(html_root.status_code, 200)
            self.assertIn("codex-agy-api", html_root.text)

            # 未登录访问返回 401；缺 CSRF 头 POST 返回 403
            self.assertEqual(client.get("/panel/api/overview").status_code, 401)
            self.assertEqual(client.post("/panel/api/auth/login", json={"password": init_pwd}).status_code, 403)

            csrf = {"X-Panel-CSRF": "1"}
            login = client.post("/panel/api/auth/login", headers=csrf, json={"password": init_pwd})
            self.assertEqual(login.status_code, 200)
            set_cookie = login.headers.get("set-cookie", "").lower()
            self.assertIn("httponly", set_cookie)
            self.assertIn("samesite=strict", set_cookie)

            overview = client.get("/panel/api/overview").json()
            self.assertIn("uptime_s", overview["resources"])
            self.assertEqual(set(overview["performance"]), {"codex", "agy"})
            self.assertEqual(overview["performance"]["codex"]["image"]["samples"], 0)

            # 实时修改并发上限并验证持久化
            conc = client.post(
                "/panel/api/settings/concurrency",
                headers=csrf,
                json={"provider": "codex", "text_concurrency": 6, "image_concurrency": 4},
            )
            self.assertEqual(conc.status_code, 200)
            self.assertEqual(router.gates["codex"]["text"].stats()["limit"], 6)
            self.assertEqual(router.gates["agy"]["text"].limit, 2)
            client.post("/panel/api/settings/concurrency", headers=csrf,
                        json={"provider": "agy", "text_concurrency": 3, "image_concurrency": 1}).raise_for_status()
            reloaded_router = ProviderRouter(settings, codex=_StubProvider("codex"), agy=_StubProvider("agy"))
            self.assertEqual(reloaded_router.gates["codex"]["text"].stats()["limit"], 6)
            self.assertEqual(reloaded_router.gates["codex"]["image"].stats()["limit"], 4)
            self.assertEqual(reloaded_router.gates["agy"]["text"].limit, 3)
            self.assertEqual(reloaded_router.gates["agy"]["image"].limit, 1)

            # Profile 创建/列出/切换/删除
            self.assertEqual(
                client.post("/panel/api/profiles", headers=csrf, json={"name": "work", "activate": True}).status_code,
                200,
            )
            listed = client.get("/panel/api/profiles").json()
            self.assertEqual(listed["active_profile"], "work")
            self.assertEqual(client.delete("/panel/api/profiles/work?force=true", headers=csrf).status_code, 200)

            # 冷却清除
            router.cooldowns.mark_exhausted("agy", 300)
            self.assertEqual(client.post("/panel/api/cooldowns/agy/reset", headers=csrf).json()["cooldowns_seconds"], {})

            # Playground 对话与生图
            pg_chat = client.post("/panel/api/playground/chat", headers=csrf, json={"provider": "agy", "model": "agy/agy-m", "prompt": "hi"})
            self.assertEqual(pg_chat.status_code, 200)
            self.assertEqual(pg_chat.json()["content"], "panel reply")
            self.assertEqual(pg_chat.json()["reasoning"], "panel thought")

            pg_img = client.post("/panel/api/playground/image", headers=csrf, json={"provider": "agy", "model": "agy/agy-m", "prompt": "cat"})
            self.assertEqual(pg_img.status_code, 200)
            self.assertTrue(pg_img.json()["data_url"].startswith("data:image/png;base64,"))

            # 检查更新 & 默认禁止自更新
            upd = client.post("/panel/api/update/check", headers=csrf).json()
            self.assertTrue(upd["update_available"])
            self.assertEqual(upd["latest_version"], "0.2.0")
            self.assertEqual(client.post("/panel/api/update/apply", headers=csrf).status_code, 403)

            # 事件日志记录了操作
            events = client.get("/panel/api/events").json()["events"]
            self.assertGreaterEqual(len(events), 3)

            # 退出后失效
            self.assertEqual(client.post("/panel/api/auth/logout", headers=csrf).status_code, 200)
            self.assertEqual(client.get("/panel/api/overview").status_code, 401)


class UpdaterAndPackagingTests(unittest.TestCase):
    def test_semver_and_changelog_parsing(self) -> None:
        self.assertGreater(parse_semver("0.2.0"), parse_semver("0.1.9"))
        self.assertGreater(parse_semver("1.0.0"), parse_semver("1.0.0-rc1"))
        ver, notes = parse_latest_changelog_entry("# Changelog\n## [1.2.3] - 2026-12-19\n- Fixed bug\n## [1.2.2]\n- Old\n")
        self.assertEqual(ver, "1.2.3")
        self.assertEqual(notes, "- Fixed bug")

    def test_self_update_gates_and_happy_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp)
            (repo_dir / ".git").mkdir()

            def git_clean(_cwd, *args, **_kw):
                if args[:2] == ("symbolic-ref", "--short"):
                    return 0, "main", ""
                if args[:2] == ("status", "--porcelain"):
                    return 0, "", ""
                if args[:2] == ("rev-parse", "HEAD"):
                    return 0, "abc123", ""
                if args[0] == "pull":
                    return 0, "Already up to date.", ""
                return 0, "", ""

            # 脏工作区被拒绝
            dirty_mgr = UpdateManager(
                enable_self_update=True,
                repo_root=repo_dir,
                platform_name="posix",
                is_docker_fn=lambda: False,
                is_systemd_fn=lambda: True,
                git_runner=lambda _c, *a, **_k: (0, " M app.py", "") if a[0] == "status" else (0, "main", ""),
            )
            ok, reason = dirty_mgr.evaluate_self_update()
            self.assertFalse(ok)
            self.assertIn("uncommitted", (reason or "").lower())

            # 满足条件时完整执行 pull -> pip -> drain -> on_before_restart -> restart
            calls: list[str] = []
            mgr = UpdateManager(
                enable_self_update=True,
                repo_root=repo_dir,
                platform_name="posix",
                is_docker_fn=lambda: False,
                is_systemd_fn=lambda: True,
                git_runner=git_clean,
                pip_runner=lambda args, _cwd: (calls.append(f"pip:{' '.join(args)}"), (0, "ok"))[1],
                inflight_counter=lambda: 0,
                on_before_restart=lambda: calls.append("before_restart"),
                restart_fn=lambda: calls.append("restart"),
            )
            mgr.trigger_self_update(drain_timeout=1.0, background=False)
            self.assertIn("before_restart", calls)
            self.assertEqual(calls[-1], "restart")
            self.assertTrue(any(item.startswith("pip:install") for item in calls))

    def test_install_sh_uses_lf_and_workflow_targets_multi_arch(self) -> None:
        root = get_project_root()
        install_bytes = (root / "install.sh").read_bytes()
        self.assertNotIn(b"\r\n", install_bytes)
        install_text = install_bytes.decode("utf-8")
        self.assertIn("set -euo pipefail", install_text)
        self.assertIn("--user", install_text)
        self.assertIn("chmod 600", install_text)

        wf_text = (root / ".github" / "workflows" / "docker-publish.yml").read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch", wf_text)
        self.assertIn("linux/amd64,linux/arm64", wf_text)

        with patch.dict(
            os.environ,
            {
                "PANEL_ENABLED": "false",
                "PANEL_PASSWORD": "secret",
                "PANEL_UPDATE_REPO": "me/fork",
                "PANEL_UPDATE_CHECK_HOURS": "12",
                "PANEL_ENABLE_SELF_UPDATE": "true",
            },
            clear=False,
        ):
            cfg = Settings.from_env(load_dotenv_file=False)
        self.assertFalse(cfg.panel_enabled)
        self.assertEqual(cfg.panel_password, "secret")
        self.assertEqual(cfg.panel_update_repo, "me/fork")
        self.assertEqual(cfg.panel_update_check_hours, 12.0)
        self.assertTrue(cfg.panel_enable_self_update)

    def test_panel_client_key_masked_in_overview_and_revealed_only_on_post(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(
                state_dir=Path(tmp),
                codex_api_key="sk-secret-company-9999",
                agy_api_key="sk-test-second-1122",
                panel_enabled=True,
                panel_password="admin-password-123",
                panel_update_check_hours=0,
            )
            router = ProviderRouter(settings, codex=_StubProvider("codex"), agy=_StubProvider("agy"))
            app = create_app(settings, router=router)
            with TestClient(app) as client:
                self.assertEqual(
                    client.post("/panel/api/client-key/reveal?provider=codex", headers={"X-Panel-CSRF": "1"}).status_code,
                    401,
                )
                client.post(
                    "/panel/api/auth/login",
                    headers={"X-Panel-CSRF": "1"},
                    json={"password": "admin-password-123"},
                )
                ov = client.get("/panel/api/overview")
                self.assertEqual(ov.status_code, 200)
                self.assertNotIn("sk-secret-company-9999", ov.text)
                self.assertNotIn("sk-test-second-1122", ov.text)
                self.assertEqual(ov.json()["config"]["channels"]["codex"]["api_key_masked"], "sk-s…9999")

                # 缺少 CSRF 头应返回 403
                self.assertEqual(client.post("/panel/api/client-key/reveal?provider=codex").status_code, 403)
                rev = client.post("/panel/api/client-key/reveal?provider=codex", headers={"X-Panel-CSRF": "1"})
                self.assertEqual(rev.status_code, 200)
                self.assertEqual(rev.headers.get("cache-control"), "no-store")
                self.assertEqual(rev.json()["api_key"], "sk-secret-company-9999")
                self.assertNotIn("sk-test-second-1122", rev.text)
                second = client.post("/panel/api/client-key/reveal?provider=agy", headers={"X-Panel-CSRF": "1"})
                self.assertEqual(second.json()["api_key"], "sk-test-second-1122")
                self.assertNotIn("sk-secret-company-9999", second.text)


if __name__ == "__main__":
    unittest.main()
