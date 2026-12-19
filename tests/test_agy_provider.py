"""Offline tests for AgyProvider (headless & persistent ACP) using local Python subprocess fixtures."""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from codex_agy_api.errors import (
    ProviderConfigurationError,
    ProviderContentBlockedError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderVerificationRequiredError,
    ProviderAuthenticationError,
    ProviderTransientError,
)
from codex_agy_api.providers.agy import AgyProvider
from codex_agy_api.providers.agy_acp import AcpUsage
from codex_agy_api.providers.base import ChatMessage, ChatRequest, ImageRequest
from codex_agy_api.tools import ToolDefinition


def _png(size: tuple[int, int] = (400, 400)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "orange").save(buf, format="PNG")
    return buf.getvalue()


_FAKE_ACP_SERVER = textwrap.dedent(
    r"""
    import json, os, sys
    from pathlib import Path

    log_path = Path(sys.argv[sys.argv.index("--state-file") + 1])

    def record(entry):
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def send(obj):
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    counter = 0
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line)
        method = msg.get("method")
        rid = msg.get("id")
        if method == "initialize":
            record({"event": "initialize", "pid": os.getpid()})
            send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1}})
        elif method == "session/new":
            counter += 1
            sid = f"sess-{counter}"
            meta = (msg.get("params") or {}).get("_meta") or {}
            record({"event": "session/new", "sid": sid, "meta": meta})
            send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "sessionId": sid,
                    "configOptions": [
                        {
                            "id": "model",
                            "category": "model",
                            "currentValue": "gemini-4-neon",
                            "options": [
                                {"value": "gemini-4-neon", "name": "Gemini Neon"},
                                {"value": "gemini-4-carbon", "name": "Gemini Carbon"},
                            ],
                        },
                        {
                            "id": "thought_level",
                            "category": "thought_level",
                            "currentValue": "high",
                            "options": [
                                {"value": "low", "name": "Low"},
                                {"value": "medium", "name": "Medium"},
                                {"value": "high", "name": "High"},
                            ],
                        },
                    ],
                },
            })
        elif method == "session/set_config_option":
            params = msg.get("params") or {}
            record({"event": "set_config", "configId": params.get("configId"), "value": params.get("value")})
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "session/close":
            record({"event": "session/close", "sid": (msg.get("params") or {}).get("sessionId")})
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "session/cancel":
            record({"event": "session/cancel", "sid": (msg.get("params") or {}).get("sessionId")})
        elif method == "session/prompt":
            params = msg.get("params") or {}
            sid = params.get("sessionId")
            prompt_text = ((params.get("prompt") or [{}])[0]).get("text", "")
            record({"event": "session/prompt", "sid": sid, "text": prompt_text})
            if "CRASH_ONCE" in prompt_text:
                crash_flag = log_path.with_suffix(".crashed")
                if not crash_flag.exists():
                    crash_flag.write_text("1", encoding="utf-8")
                    sys.exit(1)
            if "ASK_PERMISSION" in prompt_text:
                send({
                    "jsonrpc": "2.0",
                    "id": 9001,
                    "method": "session/request_permission",
                    "params": {"sessionId": sid, "toolCall": {"name": "run_command"}},
                })
                reply_line = sys.stdin.readline()
                record({"event": "permission_reply", "reply": json.loads(reply_line)})
            def emit(text):
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}},
                    },
                })
            if "THINK_AND_CONTINUE" in prompt_text:
                turn_flag = log_path.with_suffix(".cont")
                if not turn_flag.exists():
                    turn_flag.write_text("1", encoding="utf-8")
                    send({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": sid,
                            "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "plan "}},
                        },
                    })
                    emit("Part 1 ")
                    send({
                        "jsonrpc": "2.0",
                        "id": rid,
                        "result": {"stopReason": "max_tokens", "usage": {"inputTokens": 10, "outputTokens": 4}},
                    })
                    continue
            elif "Continue exactly where you stopped" in prompt_text:
                emit("Part 2")
                send({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2, "outputTokens": 3}},
                })
                continue
            elif "SHOW_IMAGE_COUNT" in prompt_text:
                blocks = params.get("prompt") or []
                img_count = sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "image")
                emit(f"images={img_count}")
            elif "SOFT_BLOCK" in prompt_text:
                emit("The prompt could not be submitted because of Generative AI Prohibited Use policy.")
            elif "SOFT_VERIFY" in prompt_text:
                emit("⚠ Verification Required\nVerify your account to continue.")
            elif "SOFT_QUOTA" in prompt_text:
                emit("⚠")
                emit(" API error (attempt 1): RESOURCE_EXHAUSTED (code 429): retry after 45s\n")
            elif "REFUSE" in prompt_text:
                send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "refusal"}})
                continue
            elif "TOOL_CALL_WITH_HALLUCINATION" in prompt_text:
                emit('Checking...\n<tool_calls>\n[{"name":"echo","arguments":{"text":"literal </tool_calls> ok"}}]\n</tool_calls>')
                emit("\n<tool_result>hallucinated</tool_result>")
            elif "FENCED_JSON" in prompt_text:
                emit('```json\n{"ok": true, "n": 2}\n```')
            elif "BAD_JSON" in prompt_text:
                emit("not valid json")
            else:
                emit("Hello ")
                emit("ACP ")
                emit("world!")
            send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 12, "cachedReadTokens": 3, "outputTokens": 7}},
            })
    """
)


def _read_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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

    def _patch_acp(self, script_path: Path, state_path: Path, *, spawn_counter: list[list[str]] | None = None):
        actual_popen = subprocess.Popen

        def fake_popen(cmd, **kw):
            if spawn_counter is not None:
                spawn_counter.append(list(cmd))
            return actual_popen(
                [sys.executable, "-X", "utf8", "-u", str(script_path), "--state-file", str(state_path)],
                **kw,
            )

        return (
            patch("codex_agy_api.providers.agy.find_agy_executable", return_value="fake-agy"),
            patch("codex_agy_api.providers.agy.subprocess.Popen", side_effect=fake_popen),
        )

    def test_headless_account_failures_match_acp(self) -> None:
        provider = AgyProvider(transport="headless")
        for text, kind in (("invalid_grant", ProviderAuthenticationError),
                           ("Verify your account to continue", ProviderVerificationRequiredError),
                           ("Connection reset", ProviderTransientError)):
            self.assertIsInstance(provider._classify_failure(1, text), kind)

    def test_headless_chat_and_structured_output(self) -> None:
        envelope = {"status": "SUCCESS", "structured_output": {"ok": True}, "response": '{"ok": true}'}
        script = f"import json; print('warning: benign'); print(json.dumps({envelope!r}))"
        provider = AgyProvider(transport="headless")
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

    def test_headless_soft_error_raises_instead_of_text(self) -> None:
        envelope = {
            "status": "SUCCESS",
            "response": "The prompt could not be submitted due to Generative AI Prohibited Use policy.",
        }
        script = f"import json; print(json.dumps({envelope!r}))"
        provider = AgyProvider(transport="headless")
        p1, p2 = self._patch_popen(lambda _cmd: script)
        with p1, p2, self.assertRaises(ProviderContentBlockedError):
            provider.chat(ChatRequest((ChatMessage("user", "ping"),), "gemini-4-carbon-medium"))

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
        provider = AgyProvider(transport="headless", timeout_seconds=10)
        p1, p2 = self._patch_popen(lambda _cmd: script)
        with p1, p2, self.assertRaises(ProviderQuotaExceededError) as raised:
            provider.chat(ChatRequest((ChatMessage("user", "hi"),), "gemini-3.8-flash-high"))
        self.assertEqual(raised.exception.retry_after_seconds, 90.0)

    def test_acp_persistent_reuse_true_streaming_and_model_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "fake_acp.py"
            state_path = Path(tmp) / "state.jsonl"
            script_path.write_text(_FAKE_ACP_SERVER, encoding="utf-8")
            spawns: list[list[str]] = []
            provider = AgyProvider(transport="acp", timeout_seconds=10)
            p1, p2 = self._patch_acp(script_path, state_path, spawn_counter=spawns)
            try:
                with p1, p2:
                    # 预热一次空会话（不消耗额度）后，复用同一长驻进程
                    self.assertTrue(provider.prewarm())
                    usage = AcpUsage()
                    chunks = list(
                        provider.stream_chat(
                            ChatRequest(
                                messages=(ChatMessage("user", "hi 1"),),
                                model="gemini-4-carbon-medium",
                            ),
                            usage_out=usage,
                        )
                    )
                    self.assertEqual(chunks, ["Hello ", "ACP ", "world!"])
                    self.assertEqual((usage.prompt_tokens, usage.completion_tokens), (15, 7))

                    # 第二次请求复用同一个长驻进程，不重复 Popen
                    second = provider.chat(
                        ChatRequest(
                            messages=(ChatMessage("user", "ASK_PERMISSION"),),
                            model="gemini-4-neon",
                            reasoning_effort="low",
                        )
                    )
                    self.assertEqual(second.content, "Hello ACP world!")
            finally:
                provider.close()

            self.assertEqual(len(spawns), 1)
            self.assertIn("--sandbox", spawns[0])
            self.assertIn("--include-default-customizations=false", spawns[0])
            self.assertIn("--agent", spawns[0])
            self.assertEqual(spawns[0][spawns[0].index("--agent") + 1], "codex-agy-bridge")
            self.assertNotIn("--dangerously-skip-permissions", spawns[0])

            records = _read_records(state_path)
            config_events = [(r["configId"], r["value"]) for r in records if r["event"] == "set_config"]
            self.assertEqual(config_events, [("model", "gemini-4-carbon"), ("thought_level", "medium"), ("thought_level", "low")])
            perm_replies = [r["reply"] for r in records if r["event"] == "permission_reply"]
            self.assertEqual(perm_replies[0]["result"]["outcome"]["outcome"], "cancelled")
            closes = [r["sid"] for r in records if r["event"] == "session/close"]
            self.assertEqual(len(closes), 3)

    def test_acp_soft_errors_refusal_and_unknown_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "fake_acp.py"
            state_path = Path(tmp) / "state.jsonl"
            script_path.write_text(_FAKE_ACP_SERVER, encoding="utf-8")
            provider = AgyProvider(transport="acp", timeout_seconds=10)
            p1, p2 = self._patch_acp(script_path, state_path)
            try:
                with p1, p2:
                    with self.assertRaises(ProviderContentBlockedError):
                        list(provider.stream_chat(ChatRequest((ChatMessage("user", "SOFT_BLOCK"),), "gemini-4-neon")))
                    with self.assertRaises(ProviderVerificationRequiredError):
                        list(provider.stream_chat(ChatRequest((ChatMessage("user", "SOFT_VERIFY"),), "gemini-4-neon")))
                    with self.assertRaises(ProviderQuotaExceededError) as quota_exc:
                        list(provider.stream_chat(ChatRequest((ChatMessage("user", "SOFT_QUOTA"),), "gemini-4-neon")))
                    self.assertEqual(quota_exc.exception.retry_after_seconds, 45.0)
                    with self.assertRaises(ProviderContentBlockedError):
                        provider.chat(ChatRequest((ChatMessage("user", "REFUSE"),), "gemini-4-neon"))
                    with self.assertRaises(ProviderConfigurationError):
                        provider.chat(ChatRequest((ChatMessage("user", "hi"),), "does-not-exist"))
            finally:
                provider.close()

            records = _read_records(state_path)
            self.assertGreaterEqual(len([r for r in records if r["event"] == "session/cancel"]), 3)

    def test_acp_tool_call_stops_early_and_ignores_embedded_closing_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "fake_acp.py"
            state_path = Path(tmp) / "state.jsonl"
            script_path.write_text(_FAKE_ACP_SERVER, encoding="utf-8")
            provider = AgyProvider(transport="acp", timeout_seconds=10)
            p1, p2 = self._patch_acp(script_path, state_path)
            try:
                with p1, p2:
                    req = ChatRequest(
                        messages=(ChatMessage("user", "TOOL_CALL_WITH_HALLUCINATION"),),
                        model="gemini-4-neon",
                        tools=(ToolDefinition(name="echo", parameters={"type": "object"}),),
                    )
                    output = "".join(provider.stream_chat(req))
            finally:
                provider.close()

            self.assertNotIn("hallucinated", output)
            self.assertIn("literal </tool_calls> ok", output)
            self.assertTrue(output.endswith("</tool_calls>"))
            records = _read_records(state_path)
            self.assertEqual(len([r for r in records if r["event"] == "session/cancel"]), 1)

    def test_acp_crash_auto_restart_structured_json_and_recycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "fake_acp.py"
            state_path = Path(tmp) / "state.jsonl"
            script_path.write_text(_FAKE_ACP_SERVER, encoding="utf-8")
            spawns: list[list[str]] = []
            provider = AgyProvider(transport="acp", acp_recycle_sessions=2, timeout_seconds=10)
            p1, p2 = self._patch_acp(script_path, state_path, spawn_counter=spawns)
            try:
                with p1, p2:
                    # 首次崩溃自动重启并重试成功（共 2 次 spawn）
                    res = provider.chat(ChatRequest((ChatMessage("user", "CRASH_ONCE"),), "gemini-4-neon"))
                    self.assertEqual(res.content, "Hello ACP world!")
                    self.assertEqual(len(spawns), 2)

                    # 第 2 次 session 触发 json_schema 校验，并在完成后因达到 recycle=2 空闲回收
                    structured = provider.chat(
                        ChatRequest(
                            messages=(ChatMessage("user", "FENCED_JSON"),),
                            model="gemini-4-neon",
                            response_mode="json_schema",
                            json_schema={
                                "type": "object",
                                "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer"}},
                                "required": ["ok", "n"],
                            },
                        )
                    )
                    self.assertEqual(json.loads(structured.content), {"ok": True, "n": 2})
                    self.assertFalse(provider._acp.is_running())

                    # 第 3 次请求重新拉起进程（第 3 次 spawn），且非法 JSON 抛出 ProviderError
                    with self.assertRaises(ProviderError):
                        provider.chat(
                            ChatRequest(
                                messages=(ChatMessage("user", "BAD_JSON"),),
                                model="gemini-4-neon",
                                response_mode="json_object",
                            )
                        )
                    self.assertEqual(len(spawns), 3)
            finally:
                provider.close()

    def test_acp_thoughts_auto_continue_alias_level_fallback_images_and_session_hook(self) -> None:
        import base64
        from codex_agy_api.media import ImageAttachment
        from codex_agy_api.providers.base import StreamDelta

        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "fake_acp.py"
            state_path = Path(tmp) / "state.jsonl"
            script_path.write_text(_FAKE_ACP_SERVER, encoding="utf-8")
            closed_sessions: list[str] = []
            provider = AgyProvider(
                transport="acp",
                max_continue=2,
                model_aliases={"fast": "gemini-4-carbon-20261201"},
                on_session_closed=closed_sessions.append,
                timeout_seconds=10,
            )
            p1, p2 = self._patch_acp(script_path, state_path)
            try:
                with p1, p2:
                    usage = AcpUsage()
                    deltas = list(
                        provider.stream_chat(
                            ChatRequest(
                                messages=(ChatMessage("user", "THINK_AND_CONTINUE"),),
                                model="fast",
                                reasoning_effort="xhigh",
                            ),
                            usage_out=usage,
                            include_thoughts=True,
                        )
                    )
                    self.assertEqual(deltas[0], StreamDelta("thought", "plan "))
                    self.assertEqual("".join(d.text for d in deltas if d.kind == "text"), "Part 1 Part 2")
                    self.assertEqual((usage.prompt_tokens, usage.completion_tokens), (12, 7))

                    att = ImageAttachment(mime_type="image/png", data_b64=base64.b64encode(_png((16, 16))).decode("ascii"))
                    img_res = provider.chat(
                        ChatRequest(
                            messages=(ChatMessage("user", "SHOW_IMAGE_COUNT", images=(att,)),),
                            model="gemini-4-neon-20261218",
                        )
                    )
                    self.assertEqual(img_res.content, "images=1")
            finally:
                provider.close()

            self.assertEqual(len(closed_sessions), 2)
            records = _read_records(state_path)
            config_events = [(r["configId"], r["value"]) for r in records if r["event"] == "set_config"]
            self.assertEqual(config_events, [("model", "gemini-4-carbon")])

    def test_acp_toolless_agent_files_and_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "fake_acp.py"
            state_path = Path(tmp) / "state.jsonl"
            script_path.write_text(_FAKE_ACP_SERVER, encoding="utf-8")
            observed: list[tuple[list[str], bool, bool]] = []
            actual_popen = subprocess.Popen

            def fake_popen(cmd, **kw):
                cwd = Path(kw["cwd"])
                observed.append(
                    (
                        list(cmd),
                        (cwd / ".git").is_dir(),
                        (cwd / ".agents" / "agents" / "codex-agy-bridge.md").is_file(),
                    )
                )
                return actual_popen(
                    [sys.executable, "-X", "utf8", "-u", str(script_path), "--state-file", str(state_path)],
                    **kw,
                )

            with patch("codex_agy_api.providers.agy.find_agy_executable", return_value="fake-agy"), \
                    patch("codex_agy_api.providers.agy.subprocess.Popen", side_effect=fake_popen):
                enabled = AgyProvider(transport="acp", acp_toolless_agent=True, timeout_seconds=10)
                try:
                    self.assertTrue(enabled.prewarm())
                finally:
                    enabled.close()
                disabled = AgyProvider(transport="acp", acp_toolless_agent=False, timeout_seconds=10)
                try:
                    self.assertTrue(disabled.prewarm())
                finally:
                    disabled.close()

            cmd_on, git_on, agent_on = observed[0]
            cmd_off, git_off, agent_off = observed[1]
            self.assertTrue(git_on and agent_on)
            self.assertIn("--agent", cmd_on)
            self.assertTrue(git_off and not agent_off)
            self.assertNotIn("--agent", cmd_off)


if __name__ == "__main__":
    unittest.main()
