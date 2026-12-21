"""Unit tests for CLI login probing, error classification, and reset-time parsing."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codex_agy_api.errors import (
    ProviderAuthenticationError,
    ProviderContentBlockedError,
    ProviderQuotaExceededError,
    ProviderVerificationRequiredError,
    could_be_agy_soft_error,
    detect_agy_soft_error,
    is_auth_message,
    is_quota_message,
    is_transient_message,
    parse_reset_cooldown_seconds,
)
from codex_agy_api.process import check_codex_login_status


class ProcessAndErrorsTests(unittest.TestCase):
    def test_probe_timeout_distinct_from_signed_out(self):
        with patch("codex_agy_api.process.find_codex_executable", return_value="fake"), patch(
            "codex_agy_api.process.subprocess.Popen"
        ) as popen, patch("codex_agy_api.process.kill_process_tree"), patch("codex_agy_api.process.wait_safely"):
            popen.return_value.wait.side_effect = subprocess.TimeoutExpired("codex", 5)
            with self.assertRaises(TimeoutError):
                check_codex_login_status(codex_home=Path("."), cli_path="codex", raise_probe_errors=True)
            self.assertIsNone(check_codex_login_status(codex_home=Path("."), cli_path="codex"))

    def test_status_probe_does_not_inherit_host_credentials(self):
        import os
        actual_popen = subprocess.Popen
        def run_probe(cmd, **kwargs):
            self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
            self.assertNotIn("IMAGE_URL_PROXY", kwargs["env"])
            return actual_popen([sys.executable, "-c", "print('Logged in using ChatGPT')"], **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "OPENAI_API_KEY": "offline-test", "IMAGE_URL_PROXY": "test"
        }), patch("codex_agy_api.process.find_codex_executable", return_value="fake"), patch(
            "codex_agy_api.process.subprocess.Popen", side_effect=run_probe
        ):
            self.assertTrue(check_codex_login_status(codex_home=Path(tmp), cli_path="codex"))

    def test_check_codex_login_status_handles_stderr_stdout_and_logged_out(self) -> None:
        actual_popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with patch("codex_agy_api.process.find_codex_executable", return_value=None):
                self.assertIsNone(check_codex_login_status(codex_home=home, cli_path="codex"))

            for script, expected in (
                ("import sys; sys.stderr.write('Logged in using ChatGPT\\n')", "Logged in using ChatGPT"),
                ("import sys; sys.stdout.write('Logged in using API key\\n')", "Logged in using API key"),
                ("pass", None),
                ("print('Not logged in')", None),
                ("print('Warning: config version changed')", None),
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
        self.assertEqual(parse_reset_cooldown_seconds("resets in 1d 2h"), 93600.0)
        self.assertEqual(parse_reset_cooldown_seconds('AGY_ERROR: {"retry_after": 45}'), 45.0)
        self.assertIsNone(parse_reset_cooldown_seconds("plain failure without duration"))

    def test_agy_soft_error_detection_and_streaming_prefix_gate(self) -> None:
        # 正常文本开头可立即零延迟放行
        self.assertFalse(could_be_agy_soft_error("Hello, here is your answer"))
        self.assertTrue(could_be_agy_soft_error("The prompt could"))
        self.assertTrue(could_be_agy_soft_error("⚠"))

        # 流式半行 `⚠` 不提前误判；换行或 final=True 时正确分类
        self.assertIsNone(detect_agy_soft_error("⚠ API error (attempt 1): RESOURCE_EXHAUSTED", final=False))
        quota = detect_agy_soft_error(
            "⚠ API error (attempt 1): RESOURCE_EXHAUSTED (code 429): retry after 75s\n",
            final=False,
        )
        self.assertIsInstance(quota, ProviderQuotaExceededError)
        assert isinstance(quota, ProviderQuotaExceededError)
        self.assertEqual(quota.retry_after_seconds, 75.0)

        blocked = detect_agy_soft_error("The prompt could not be submitted due to Generative AI Prohibited Use policy.")
        self.assertIsInstance(blocked, ProviderContentBlockedError)

        verify = detect_agy_soft_error("⚠ Verification Required\nVerify your account to continue.")
        self.assertIsInstance(verify, ProviderVerificationRequiredError)

        licensed = detect_agy_soft_error("⚠ You do not have a valid license of this product (#3501)")
        self.assertIsInstance(licensed, ProviderAuthenticationError)
        assert licensed is not None
        self.assertEqual(licensed.error_code, "license_required")

        # 正常回答中段出现 ⚠ / 429 不会被误伤
        self.assertIsNone(detect_agy_soft_error("Here is how HTTP 429 works:\n⚠ Keep backoff enabled."))


if __name__ == "__main__":
    unittest.main()
