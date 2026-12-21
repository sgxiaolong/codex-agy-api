"""Offline tests for the periodic zero-quota account patrol manager and panel endpoints."""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from codex_agy_api.agy_profiles import AgyProfileStore
from codex_agy_api.app import create_app
from codex_agy_api.config import Settings
from codex_agy_api.patrol import AccountPatrolManager
from codex_agy_api.profiles import CodexProfileStore
from codex_agy_api.router import ProviderRouter


class _FakeAgy:
    def __init__(self, usage: dict[str, Any], *, available: bool = True, delay_event: threading.Event | None = None):
        self.usage = usage
        self._available = available
        self._delay_event = delay_event
        self.running = True
        self.closed = 0
        self.calls = 0

    def is_available(self) -> bool:
        return self._available

    def is_acp_running(self) -> bool:
        return self.running

    def active_acp_sessions(self) -> int:
        return 0

    def close(self) -> None:
        self.closed += 1
        self.running = False

    def get_usage(self, *, force_refresh: bool = False) -> dict[str, Any]:
        self.calls += 1
        if self._delay_event is not None:
            self._delay_event.wait(timeout=5.0)
        return dict(self.usage)


class AccountPatrolTests(unittest.TestCase):
    def test_settings_env_patrol_interval(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PATROL_INTERVAL_HOURS", None)
            self.assertEqual(Settings.from_env().patrol_interval_hours, 6.0)
        with patch.dict(os.environ, {"PATROL_INTERVAL_HOURS": "0"}, clear=False):
            self.assertEqual(Settings.from_env().patrol_interval_hours, 0.0)
        with patch.dict(os.environ, {"PATROL_INTERVAL_HOURS": "2.5"}, clear=False):
            self.assertEqual(Settings.from_env().patrol_interval_hours, 2.5)

    def test_patrol_classifies_agy_and_codex_dedupes_warnings_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            settings = Settings(state_dir=state_dir, agy_max_active_acp_profiles=1)
            astore = AgyProfileStore(state_dir / "agy-profiles", state_file=state_dir / "agy-profiles.json")
            cstore = CodexProfileStore(state_dir / "codex-profiles", state_file=state_dir / "codex-profiles.json")
            agy_map: dict[str, _FakeAgy] = {
                "a-ok": _FakeAgy(
                    {
                        "ok": True,
                        "authenticated": True,
                        "groups": [
                            {"name": "Gemini Models", "buckets": [{"window": "5h", "remaining_fraction": 0.6}]}
                        ],
                    }
                ),
                "a-empty": _FakeAgy(
                    {
                        "ok": True,
                        "authenticated": True,
                        "groups": [
                            {"name": "Gemini Models", "buckets": [{"window": "5h", "remaining_fraction": 0.0}]}
                        ],
                    }
                ),
                "a-auth": _FakeAgy(
                    {"ok": False, "authenticated": False, "groups": [], "error": "You are not logged into Antigravity"}
                ),
                "a-err": _FakeAgy({"ok": False, "authenticated": True, "groups": [], "error": "proxy refused"}),
            }
            router = ProviderRouter(
                settings,
                profile_store=cstore,
                agy_profile_store=astore,
                agy_factory=lambda p: agy_map[p.name],
                agy_profiles_supported=True,
            )
            for name in agy_map:
                router.create_agy_profile(name, activate=(name == "a-ok"))
                router.health.observe_login(f"agy:{name}", True)
            # 先把 a-ok 缓存在 router 内，验证巡检不会因 agy_max_active_acp_profiles=1 驱逐它
            router._get_or_create_agy_provider(astore.get_profile("a-ok"), evict_others=False)

            router.create_codex_profile("c-ok", activate=True)
            router.create_codex_profile("c-out")
            router.create_codex_profile("c-gone")
            shutil.rmtree(cstore.get_profile("c-gone").codex_home)

            codex_states = {"c-ok": "Logged in using ChatGPT", "c-out": None}

            def _fake_codex_login(*, codex_home: Path, cli_path: str = "codex", **kwargs) -> str | None:
                return codex_states.get(codex_home.name)

            patrol = AccountPatrolManager(router=router, interval_hours=6.0)
            with patch("codex_agy_api.patrol.find_codex_executable", return_value="codex"), patch(
                "codex_agy_api.router.check_codex_login_status", side_effect=_fake_codex_login
            ):
                r1 = patrol.run_now(trigger="scheduled")
                self.assertEqual(r1["summary"], {"total": 7, "ok": 3, "issues": 3, "waiting": 1})
                by_key = {item["key"]: item for item in r1["results"]}
                self.assertEqual(by_key["agy:a-ok"]["status"], "ok")
                self.assertEqual(by_key["agy:a-empty"]["status"], "exhausted")
                self.assertTrue(by_key["agy:a-empty"]["ok"])
                self.assertEqual(by_key["agy:a-auth"]["status"], "expired")
                self.assertEqual(router.health.reason("agy:a-auth"), "login")
                self.assertEqual(router.health.reason("codex:c-out"), "login")
                self.assertIsNone(router.health.reason("agy:a-err"))
                self.assertEqual(by_key["agy:a-err"]["status"], "error")
                self.assertEqual(by_key["codex:c-ok"]["status"], "ok")
                self.assertEqual(by_key["codex:c-out"]["status"], "unauthenticated")
                self.assertEqual(by_key["codex:c-gone"]["status"], "missing")
                self.assertEqual(agy_map["a-ok"].closed, 0)

                # 活跃账号绝对不会被巡检自动切换
                self.assertEqual(astore.get_active_profile().name, "a-ok")  # type: ignore[union-attr]

                # 再次定时巡检：相同错误不重复发 warning 事件（仅追加 1 条总结 warning）
                events_before = len(router.events.recent(limit=200, category="patrol"))
                patrol.run_now(trigger="scheduled")
                events_after = len(router.events.recent(limit=200, category="patrol"))
                self.assertEqual(events_after - events_before, 1)

                # a-err 恢复后应记录一条 recovered info 事件
                agy_map["a-err"].usage = {
                    "ok": True,
                    "authenticated": True,
                    "groups": [{"name": "Gemini Models", "buckets": [{"window": "5h", "remaining_fraction": 0.9}]}],
                }
                r3 = patrol.run_now(trigger="scheduled")
                self.assertEqual(r3["summary"]["issues"], 2)
                recent_msgs = [e["message"] for e in router.events.recent(limit=20, category="patrol")]
                self.assertTrue(any("Patrol [agy:a-err] recovered" in m for m in recent_msgs))

    def test_concurrent_run_and_windows_static_host_and_panel_routes(self) -> None:
        gate = threading.Event()
        slow_agy = _FakeAgy(
            {"ok": True, "authenticated": True, "groups": [{"name": "Gemini Models", "buckets": [{"window": "5h", "remaining_fraction": 0.5}]}]},
            delay_event=gate,
        )
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(
                state_dir=Path(tmp),
                panel_enabled=True,
                panel_password="admin-password-123",
                panel_update_check_hours=0,
                patrol_interval_hours=6.0,
            )
            router = ProviderRouter(settings, agy=slow_agy, agy_profiles_supported=False)
            router.health.observe_login("agy", True)
            patrol = AccountPatrolManager(router=router, interval_hours=6.0)

            first_holder: dict[str, Any] = {}

            def _bg() -> None:
                first_holder["res"] = patrol.run_now(trigger="manual")

            t = threading.Thread(target=_bg)
            t.start()
            while not patrol.status()["running"] and t.is_alive():
                pass
            second = patrol.run_now(trigger="manual")
            self.assertTrue(second["already_running"])
            gate.set()
            t.join(timeout=5.0)
            self.assertFalse(first_holder["res"]["already_running"])
            self.assertEqual(slow_agy.calls, 1)

            app = create_app(settings, router=router, patrol=patrol)
            with TestClient(app) as client:
                self.assertEqual(client.get("/panel/api/patrol/status").status_code, 401)
                client.post(
                    "/panel/api/auth/login",
                    headers={"X-Panel-CSRF": "1"},
                    json={"password": "admin-password-123"},
                )
                ov = client.get("/panel/api/overview").json()
                self.assertEqual(ov["config"]["patrol_interval_hours"], 6.0)
                self.assertEqual(ov["patrol"]["summary"]["ok"], 1)

                r_run = client.post("/panel/api/patrol/run", headers={"X-Panel-CSRF": "1"})
                self.assertEqual(r_run.status_code, 200)
                self.assertEqual(r_run.json()["summary"]["total"], 1)
                self.assertEqual(r_run.json()["results"][0]["key"], "agy")


if __name__ == "__main__":
    unittest.main()
