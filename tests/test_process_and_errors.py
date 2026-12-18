"""Unit tests for CLI login probing, error classification, and reset-time parsing."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codex_agy_api.errors import (
    is_auth_message,
    is_quota_message,
    is_transient_message,
    parse_reset_cooldown_seconds,
)
from codex_agy_api.process import check_codex_login_status


class ProcessAndErrorsTests(unittest.TestCase):
    def test_check_codex_login_status_handles_stderr_stdout_and_logged_out(self) -> None:
        actual_popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with patch("codex_agy_api.process.find_codex_executable", return_value=None):
                self.assertIsNone(check_codex_login_status(codex_home=home, cli_path="codex"))

            for script, expected in (
                ("import sys; sys.stderr.write('Logged in using ChatGPT\\n')", "Logged in using ChatGPT"),
                ("import sys; sys.stdout.write('Logged in using API key\\n')", "Logged in using API key"),
                ("import sys; sys.stderr.write('Not logged in\\n'); sys.exit(1)", None),
            ):
                with self.subTest(expected=expected), \
                        patch("codex_agy_api.process.find_codex_executable", return_value="fake-codex"), \
                        patch(
                            "codex_agy_api.process.subprocess.Popen",
                            side_effect=lambda cmd, s=script, **kw: actual_popen([sys.executable, "-c", s], **kw),
                        ):
                    self.assertEqual(check_codex_login_status(codex_home=home, cli_path="codex"), expected)

    def test_quota_and_auth_classification_avoids_false_positive_429(self) -> None:
        self.assertTrue(is_quota_message("You've hit your usage limit. Try again later."))
        self.assertTrue(is_quota_message("HTTP 429: too many requests"))
        self.assertTrue(is_quota_message("usage_limit_exceeded"))
        self.assertFalse(is_quota_message("unexpected error request_id=14290"))
        self.assertFalse(is_quota_message("timestamp 2026-12-18T12:00:00.429Z"))

        self.assertTrue(is_auth_message("Not logged in. Run codex login."))
        self.assertTrue(is_auth_message("status: 401 unauthorized"))
        self.assertTrue(is_transient_message("stream disconnected: HTTP 503"))

    def test_parse_reset_cooldown_seconds(self) -> None:
        self.assertEqual(parse_reset_cooldown_seconds("retry after 120s"), 120.0)
        self.assertEqual(parse_reset_cooldown_seconds("quota will reset in 2h15m"), 8100.0)
        self.assertEqual(parse_reset_cooldown_seconds('AGY_ERROR: {"retry_after": 45}'), 45.0)
        self.assertIsNone(parse_reset_cooldown_seconds("plain failure without duration"))


if __name__ == "__main__":
    unittest.main()
