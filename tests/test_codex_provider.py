"""Offline tests for CodexProvider using local Python subprocess fixtures."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from codex_agy_api.errors import ProviderQuotaExceededError, ProviderTimeoutError
from codex_agy_api.process import active_process_count
from codex_agy_api.providers.base import ChatMessage, ChatRequest, ImageRequest
from codex_agy_api.providers.codex import CodexProvider


def _png(size: tuple[int, int] = (512, 512), color: str = "blue") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class CodexProviderTests(unittest.TestCase):
    def _patch_popen(self, script: str, captured: list[dict] | None = None):
        actual_popen = subprocess.Popen

        def launch(command, **kwargs):
            if captured is not None:
                captured.append({"command": list(command), "cwd": Path(kwargs["cwd"]), "env": dict(kwargs["env"])})
            return actual_popen([sys.executable, "-X", "utf8", "-c", script, *command[1:]], **kwargs)

        return (
            patch("codex_agy_api.providers.codex.find_codex_executable", return_value="fake-codex"),
            patch("codex_agy_api.providers.codex.subprocess.Popen", side_effect=launch),
        )

    def test_chat_json_schema_and_hardened_flags(self) -> None:
        wrapped = {"result_json": json.dumps({"city": "Tokyo"})}
        script = (
            "import json, pathlib, sys\n"
            "prompt = sys.stdin.buffer.read().decode('utf-8')\n"
            "assert 'Tokyo' in prompt\n"
            "ans = pathlib.Path(sys.argv[sys.argv.index('--output-last-message') + 1])\n"
            f"ans.write_text({json.dumps(wrapped)!r}, encoding='utf-8')\n"
            "print(json.dumps({'type': 'thread.started', 'thread_id': 't-1'}))\n"
            "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 12, 'output_tokens': 5}}))\n"
        )
        captured: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            provider = CodexProvider(codex_home=Path(tmp) / "home")
            p1, p2 = self._patch_popen(script, captured)
            with p1, p2:
                result = provider.chat(
                    ChatRequest(
                        messages=(ChatMessage("user", "Extract city: Tokyo"),),
                        model="gpt-6.1-sol",
                        response_mode="json_schema",
                        json_schema={
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                            "additionalProperties": False,
                        },
                    )
                )
        self.assertEqual(json.loads(result.content), {"city": "Tokyo"})
        self.assertEqual((result.prompt_tokens, result.completion_tokens), (12, 5))
        cmd = captured[0]["command"]
        self.assertEqual(cmd[cmd.index("--sandbox") + 1], "read-only")
        self.assertIn("features.image_generation=false", cmd)
        self.assertIn("features.shell_tool=false", cmd)
        self.assertFalse(captured[0]["cwd"].exists())

    def test_stream_chat_deduplicates_updated_and_completed_items(self) -> None:
        script = (
            "import json, sys\n"
            "sys.stdin.buffer.read()\n"
            "for ev in [\n"
            "  {'type': 'thread.started', 'thread_id': 't-2'},\n"
            "  {'type': 'item.updated', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'Hel'}},\n"
            "  {'type': 'item.updated', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'Hello '}},\n"
            "  {'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'Hello world'}},\n"
            "  {'type': 'turn.completed'},\n"
            "]:\n"
            "  print(json.dumps(ev), flush=True)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            provider = CodexProvider(codex_home=Path(tmp) / "home")
            p1, p2 = self._patch_popen(script)
            with p1, p2:
                chunks = list(provider.stream_chat(ChatRequest((ChatMessage("user", "hi"),), "gpt-6.1-sol")))
        self.assertEqual(chunks, ["Hel", "lo ", "world"])
        self.assertEqual(active_process_count(), 0)

    def test_generate_image_reads_thread_artifact_and_cleans_up(self) -> None:
        payload_hex = _png((640, 480), "green").hex()
        script = (
            "import json, os, pathlib, sys\n"
            "sys.stdin.buffer.read()\n"
            "out = pathlib.Path(os.environ['CODEX_HOME']) / 'generated_images' / 'tid-123' / 'exec-1.png'\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            f"out.write_bytes(bytes.fromhex({payload_hex!r}))\n"
            "print(json.dumps({'type': 'thread.started', 'thread_id': 'tid-123'}))\n"
            "print(json.dumps({'type': 'item.completed', 'item': {'id': 'w1', 'type': 'error', 'message': 'warning'}}))\n"
            "print(json.dumps({'type': 'turn.completed'}))\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            provider = CodexProvider(codex_home=home)
            p1, p2 = self._patch_popen(script)
            with p1, p2:
                result = provider.generate_image(
                    ImageRequest(prompt="a leaf", model="gpt-6.1-sol", expected_size=(300, 300), resize_mode="fit")
                )
            self.assertEqual(result.raw_size, (640, 480))
            self.assertEqual(result.size, (300, 300))
            self.assertFalse((home / "generated_images" / "tid-123").exists())

    def test_generate_image_timeout_cleans_thread_artifact_only(self) -> None:
        payload = _png((128, 128), "red")
        payload_hex = payload.hex()
        script = (
            "import json, os, pathlib, sys, time\n"
            "sys.stdin.buffer.read()\n"
            "print(json.dumps({'type': 'thread.started', 'thread_id': 'tid-timeout'}), flush=True)\n"
            "out = pathlib.Path(os.environ['CODEX_HOME']) / 'generated_images' / 'tid-timeout' / 'exec-1.png'\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            f"out.write_bytes(bytes.fromhex({payload_hex!r}))\n"
            "time.sleep(5)\n"
        )
        captured_bytes: list[bytes] = []
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            sibling = home / "generated_images" / "tid-other" / "keep.png"
            sibling.parent.mkdir(parents=True, exist_ok=True)
            sibling.write_bytes(b"keep")
            provider = CodexProvider(codex_home=home, image_timeout_seconds=0.5)
            p1, p2 = self._patch_popen(script)
            with p1, p2, self.assertRaises(ProviderTimeoutError):
                provider.generate_image(
                    ImageRequest(prompt="a red circle", model="gpt-6.1-sol"),
                    on_failure_artifact=lambda path: captured_bytes.append(path.read_bytes()),
                )
            self.assertEqual(captured_bytes, [payload])
            self.assertFalse((home / "generated_images" / "tid-timeout").exists())
            self.assertTrue(sibling.is_file())
            self.assertEqual(active_process_count(), 0)

    def test_quota_and_timeout_and_catalog_gating(self) -> None:
        quota_script = (
            "import json, sys\n"
            "sys.stdin.buffer.read()\n"
            "print(json.dumps({'type': 'turn.failed', 'error': {'message': \"You've hit your usage limit\"}}))\n"
            "sys.exit(1)\n"
        )
        timeout_script = "import sys, time; sys.stdin.buffer.read(); time.sleep(5)"
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            provider = CodexProvider(codex_home=home, text_timeout_seconds=1.0, fallback_models=("fallback-m",))
            p1, p2 = self._patch_popen(quota_script)
            with p1, p2, self.assertRaises(ProviderQuotaExceededError):
                provider.chat(ChatRequest((ChatMessage("user", "hi"),), "gpt-6.1-sol"))

            provider.text_timeout_seconds = 0.2
            p1, p2 = self._patch_popen(timeout_script)
            with p1, p2, self.assertRaises(ProviderTimeoutError):
                provider.chat(ChatRequest((ChatMessage("user", "hi"),), "gpt-6.1-sol"))
            self.assertEqual(active_process_count(), 0)

            with patch("codex_agy_api.providers.codex.check_codex_login_status", return_value=None):
                catalog = provider.list_models(force_refresh=True)
            self.assertEqual(catalog.source, "fallback")
            self.assertEqual([m.model_id for m in catalog.models], ["fallback-m"])

            # 路径穿越防护
            safe_dir = provider._session_artifact_dir("../../etc")
            self.assertIsNotNone(safe_dir)
            self.assertEqual(safe_dir.name, "______etc")

    def test_on_failure_artifact_and_native_tool_rejection(self) -> None:
        bad_img_script = (
            "import json, os, pathlib, sys\n"
            "sys.stdin.buffer.read()\n"
            "out = pathlib.Path(os.environ['CODEX_HOME']) / 'generated_images' / 'tid-bad' / 'x.png'\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "out.write_bytes(b'corrupt')\n"
            "print(json.dumps({'type': 'thread.started', 'thread_id': 'tid-bad'}))\n"
            "print(json.dumps({'type': 'turn.completed'}))\n"
        )
        tool_script = (
            "import json, pathlib, sys\n"
            "sys.stdin.buffer.read()\n"
            "ans = pathlib.Path(sys.argv[sys.argv.index('--output-last-message') + 1])\n"
            "ans.write_text(json.dumps({'result_json': '{\"ok\": true}'}), encoding='utf-8')\n"
            "print(json.dumps({'type': 'item.completed', 'item': {'type': 'command_execution'}}))\n"
            "print(json.dumps({'type': 'turn.completed'}))\n"
        )
        captured_bytes: list[bytes] = []
        with tempfile.TemporaryDirectory() as tmp:
            provider = CodexProvider(codex_home=Path(tmp) / "home")
            p1, p2 = self._patch_popen(bad_img_script)
            with p1, p2, self.assertRaises(Exception):
                provider.generate_image(
                    ImageRequest(prompt="test", model="gpt-6.1-sol"),
                    on_failure_artifact=lambda path: captured_bytes.append(path.read_bytes()),
                )
            self.assertEqual(captured_bytes, [b"corrupt"])

            p1, p2 = self._patch_popen(tool_script)
            with p1, p2, self.assertRaises(Exception):
                provider.chat(
                    ChatRequest(
                        messages=(ChatMessage("user", "hi"),),
                        model="gpt-6.1-sol",
                        response_mode="json_object",
                    ),
                    timeout_seconds=5.0,
                )


if __name__ == "__main__":
    unittest.main()
