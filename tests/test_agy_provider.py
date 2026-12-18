"""Offline tests for AgyProvider using local Python subprocess fixtures."""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from codex_agy_api.errors import ProviderQuotaExceededError
from codex_agy_api.providers.agy import AgyProvider
from codex_agy_api.providers.base import ChatMessage, ChatRequest, ImageRequest


def _png(size: tuple[int, int] = (400, 400)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "orange").save(buf, format="PNG")
    return buf.getvalue()


class AgyProviderTests(unittest.TestCase):
    def _patch_popen(self, handler):
        actual_popen = subprocess.Popen
        return (
            patch("codex_agy_api.providers.agy.find_agy_executable", return_value="fake-agy"),
            patch(
                "codex_agy_api.providers.agy.subprocess.Popen",
                side_effect=lambda cmd, **kw: actual_popen([sys.executable, "-X", "utf8", "-c", handler(cmd)], **kw),
            ),
        )

    def test_chat_and_structured_output(self) -> None:
        envelope = {"status": "SUCCESS", "structured_output": {"ok": True}, "response": '{"ok": true}'}
        script = f"import json; print('warning: benign'); print(json.dumps({envelope!r}))"
        provider = AgyProvider()
        p1, p2 = self._patch_popen(lambda _cmd: script)
        with p1, p2:
            result = provider.chat(
                ChatRequest(
                    messages=(ChatMessage("user", "ping"),),
                    model="gemini-3.8-flash-high",
                    response_mode="json_schema",
                    json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
                )
            )
        self.assertEqual(json.loads(result.content), {"ok": True})

    def test_generate_image_completes_early_on_valid_handoff(self) -> None:
        payload_hex = _png((512, 512)).hex()

        def handler(cmd: list[str]) -> str:
            prompt = cmd[cmd.index("-p") + 1]
            handoff = re.search(r"Handoff destination path:\n([^\n]+)", prompt).group(1).strip()
            return (
                "import pathlib, time\n"
                f"pathlib.Path({handoff!r}).write_bytes(bytes.fromhex({payload_hex!r}))\n"
                "time.sleep(10)\n"
            )

        provider = AgyProvider(timeout_seconds=10)
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.png"
            ref.write_bytes(_png((32, 32)))
            p1, p2 = self._patch_popen(handler)
            with p1, p2:
                result = provider.generate_image(
                    ImageRequest(prompt="restyle", model="gemini-3.8-flash-high", source_paths=(ref,))
                )
        self.assertEqual(result.size, (512, 512))
        self.assertEqual(result.provider, "agy")

    def test_realtime_quota_interception_raises_immediately(self) -> None:
        script = (
            "import sys, time\n"
            "sys.stderr.write('AGY_ERROR: {\"status_code\": 429, \"retry_after\": 90}\\n')\n"
            "sys.stderr.flush()\n"
            "time.sleep(10)\n"
        )
        provider = AgyProvider(timeout_seconds=10)
        p1, p2 = self._patch_popen(lambda _cmd: script)
        with p1, p2, self.assertRaises(ProviderQuotaExceededError) as raised:
            provider.chat(ChatRequest((ChatMessage("user", "hi"),), "gemini-3.8-flash-high"))
        self.assertEqual(raised.exception.retry_after_seconds, 90.0)


if __name__ == "__main__":
    unittest.main()
