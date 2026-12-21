"""Official device login subprocess replaced by a local fixture. No network or real tokens."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from codex_agy_api.app import create_app
from codex_agy_api.config import Settings
from codex_agy_api.process import active_process_count
from codex_agy_api.router import ProviderRouter


_PATH = "/panel/api/profiles/one/login/"
_CSRF = {"X-Panel-CSRF": "1"}
_POPEN = subprocess.Popen
_SCRIPT = r"""
import os, sys, time
from pathlib import Path
home = Path(os.environ["CODEX_HOME"])
assert home.name == "one"
assert not any(os.environ.get(k) for k in ("CODEX_API_KEY","AGY_API_KEY","OPENAI_API_KEY","PANEL_PASSWORD"))
print("ignored-private-output", flush=True)
print("https://auth.openai.com/codex/device", file=sys.stderr, flush=True)
print("  \x1b[1mDEMO-00000\x1b[0m", file=sys.stderr, flush=True)
while not (home / "finish").exists(): time.sleep(.02)
"""


class DeviceLoginTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        settings = Settings(state_dir=Path(tmp.name), panel_password="example-local-test",
                            panel_update_check_hours=0, patrol_interval_hours=0, codex_cli_path=sys.executable)
        self.router = ProviderRouter(settings)
        item = self.router.create_codex_profile("one", activate=False)
        self.home = item.profile.codex_home
        self.router.health.pause("codex:one", "login")
        self.app = create_app(settings, router=self.router)
        self.client = self.enterContext(TestClient(self.app))
        self.baseline = active_process_count()
        self.enterContext(patch.dict(os.environ, {k: "not-for-cli" for k in
                                                  ("PANEL_PASSWORD","CODEX_API_KEY","AGY_API_KEY","OPENAI_API_KEY")}))
        self.script = _SCRIPT
        self.launches = 0

        def spawn(args, **kwargs):
            self.assertEqual(args[1:], ["login", "--device-auth"])
            self.assertFalse(kwargs["shell"])
            self.launches += 1
            return _POPEN([sys.executable, "-B", "-c", self.script], **kwargs)

        self.enterContext(patch("codex_agy_api.codex_login.subprocess.Popen", side_effect=spawn))
        self.probe = self.enterContext(patch("codex_agy_api.codex_login.check_codex_login_status",
                                             return_value="logged in"))

    def login(self):
        res = self.client.post("/panel/api/auth/login", headers=_CSRF, json={"password":"example-local-test"})
        self.assertEqual(res.status_code, 200)

    def start(self):
        self.login()
        self.assertEqual(self.client.post(_PATH+"start", headers=_CSRF).status_code, 200)
        snap = self.wait_for("waiting")
        self.assertEqual(snap["device_code"], "DEMO-00000")
        self.assertEqual(snap["auth_url"], "https://auth.openai.com/codex/device")
        self.assertTrue(0 < snap["expires_in"] <= 900)

    def wait_for(self, state):
        until = time.monotonic() + 5
        while True:
            r = self.client.get(_PATH+"status")
            self.assertIn("no-store", r.headers["Cache-Control"])
            self.assertNotIn("ignored-private-output", r.text)
            snap = r.json()
            if snap["state"] == state:
                if state != "waiting":
                    self.assertNotIn("device_code", snap)
                return snap
            if time.monotonic() > until:
                self.fail(f"expected {state}, got {snap['state']}")
            time.sleep(.03)

    def test_admin_recovery_after_cookie_loss(self):
        self.router.create_codex_profile("second")
        self.start()
        conflict = self.client.post(_PATH.replace("/one/", "/second/")+"start", headers=_CSRF)
        self.assertEqual(conflict.status_code, 409)
        self.assertIn("one", conflict.text)
        self.client.cookies.clear()
        self.assertEqual(self.client.post(_PATH+"force-cancel", headers=_CSRF).status_code, 401)
        self.login()
        self.assertEqual(self.client.get("/panel/api/profiles").json()["login_in_progress"], ["one"])
        self.assertEqual(self.client.post(_PATH+"force-cancel").status_code, 403)
        manager = self.router.codex_login
        from codex_agy_api.process import wait_safely
        def wait_outside_lock(*args, **kwargs):
            self.assertFalse(manager._lock.locked())
            wait_safely(*args, **kwargs)
        with patch("codex_agy_api.codex_login.wait_safely", side_effect=wait_outside_lock) as wait:
            result = self.client.post(_PATH+"force-cancel", headers=_CSRF)
            wait.assert_called_once()
        self.assertEqual(result.json(), {"profile": "one", "state": "cancelled"})
        self.assertEqual(active_process_count(), self.baseline)
        self.assertEqual(self.client.post(_PATH+"start", headers=_CSRF).status_code, 200)
        self.wait_for("waiting")

    def test_password_rotation_reaps_only_revoked_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Settings(state_dir=Path(tmp), panel_password="", panel_update_check_hours=0,
                           patrol_interval_hours=0, codex_cli_path=sys.executable)
            router = ProviderRouter(cfg)
            router.create_codex_profile("one")
            with TestClient(create_app(cfg, router=router)) as c:
                password = (Path(tmp)/"panel-initial-password.txt").read_text().strip()
                def login():
                    c.post("/panel/api/auth/login", headers=_CSRF, json={"password":password}).raise_for_status()
                login()
                c.post(_PATH+"start", headers=_CSRF).raise_for_status()
                process = router.codex_login._jobs["one"].process
                old = dict(c.cookies)
                c.cookies.clear()
                login()
                c.post("/panel/api/auth/password", headers=_CSRF, json={
                    "current_password":password, "new_password":"changed-test-password"}).raise_for_status()
                self.assertIsNotNone(process.poll())
                self.assertEqual(router.codex_login.active_profiles(), [])
                c.post(_PATH+"start", headers=_CSRF).raise_for_status()
                c.cookies.clear()
                c.cookies.update(old)
                self.assertEqual(c.get(_PATH+"status").status_code, 401)

    def test_access_and_session_isolation(self):
        self.assertEqual(self.client.get(_PATH+"status").status_code, 401)
        self.assertEqual(self.client.post(_PATH+"start", headers=_CSRF).status_code, 401)
        self.start()
        self.assertEqual(self.client.post(_PATH+"cancel").status_code, 403)
        self.assertEqual(self.client.post(_PATH+"start", headers=_CSRF).json()["state"], "waiting")
        self.assertEqual(self.launches, 1)
        self.assertEqual(self.client.delete("/panel/api/profiles/one?force=true", headers=_CSRF).status_code, 409)
        original = dict(self.client.cookies)
        self.client.cookies.clear()
        self.login()
        self.wait_for("idle")
        self.assertEqual(self.client.post(_PATH+"start", headers=_CSRF).status_code, 409)
        self.assertEqual(self.client.post(_PATH+"cancel", headers=_CSRF).json()["state"], "idle")
        self.client.cookies.clear()
        self.client.cookies.update(original)
        self.assertEqual(self.client.post(_PATH+"cancel", headers=_CSRF).json()["state"], "cancelled")
        self.wait_for("cancelled")
        self.assertEqual(active_process_count(), self.baseline)
        self.assertNotIn("DEMO-00000", str(self.router.events.recent()))

    def test_success_verifies_correct_home_without_changing_membership(self):
        self.start()
        (self.home / "finish").touch()
        self.wait_for("success")
        self.probe.assert_called_once_with(codex_home=self.home, cli_path=sys.executable)
        self.assertIsNone(self.router.health.reason("codex:one"))
        self.assertIsNone(self.router.profile_store.get_active_profile())
        self.assertFalse(self.router.rotation_status("codex", self.router.profile_store.list_profiles())["enabled"])
        self.assertNotIn("DEMO-00000", str(self.router.events.recent()))

    def test_exit_code_alone_is_not_success(self):
        self.probe.return_value = None
        self.start()
        (self.home / "finish").touch()
        self.wait_for("failed")
        self.assertEqual(self.router.health.reason("codex:one"), "login")

    def test_untrusted_url_rejected(self):
        self.script = _SCRIPT.replace("auth.openai.com", "auth.openai.com.example.org")
        (self.home / "finish").touch()
        self.login()
        self.client.post(_PATH+"start", headers=_CSRF)
        self.wait_for("failed")
        self.probe.assert_not_called()

    def test_expiry_restart_and_logout(self):
        self.start()
        manager = self.router.codex_login
        job = manager._jobs["one"]
        manager._expire(job, job.deadline)
        self.wait_for("expired")
        self.assertIsNotNone(job.process.poll())
        self.client.post(_PATH+"start", headers=_CSRF)
        self.wait_for("waiting")
        self.client.post("/panel/api/auth/logout", headers=_CSRF)
        self.assertEqual(active_process_count(), self.baseline)
        self.assertFalse(manager._jobs)
