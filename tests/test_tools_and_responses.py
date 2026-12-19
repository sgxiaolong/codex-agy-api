"""Tests for tool calling protocol, /v1/responses endpoint, and streaming tool filters."""
from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from codex_agy_api.app import create_app
from codex_agy_api.config import Settings
from codex_agy_api.errors import ProviderQuotaExceededError
from codex_agy_api.providers.base import CatalogResult, ChatMessage, ChatRequest, ChatResult, ModelEntry
from codex_agy_api.providers.codex import CodexProvider
from codex_agy_api.router import ProviderRouter
from codex_agy_api.tools import ToolCallStreamFilter, ToolDefinition, find_tool_calls_end, parse_tool_calls


def _parse_sse_events(raw_text: str) -> list[tuple[str | None, dict | str]]:
    events: list[tuple[str | None, dict | str]] = []
    for block in raw_text.strip().split("\n\n"):
        event_name: str | None = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if not data_lines:
            continue
        payload = "\n".join(data_lines)
        if payload == "[DONE]":
            events.append((event_name, "[DONE]"))
        else:
            events.append((event_name, json.loads(payload)))
    return events


class _ProgrammableStub:
    def __init__(self, name: str, *, reply: str = "ok", chunks: list[str] | None = None, quota: bool = False):
        self.name = name
        self.reply = reply
        self.chunks = chunks
        self.quota = quota
        self.last_request: ChatRequest | None = None

    def is_available(self) -> bool:
        return True

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        return CatalogResult(models=[ModelEntry(f"{self.name}-m", f"{self.name}-m", self.name)], source="live")

    def chat(self, request: ChatRequest) -> ChatResult:
        self.last_request = request
        if self.quota:
            raise ProviderQuotaExceededError("limit", provider=self.name, retry_after_seconds=25)
        return ChatResult(
            content=self.reply,
            provider=self.name,
            model=request.model or f"{self.name}-m",
            prompt_tokens=10,
            completion_tokens=5,
        )

    def stream_chat(self, request: ChatRequest):
        self.last_request = request
        if self.quota:
            raise ProviderQuotaExceededError("limit", provider=self.name, retry_after_seconds=25)
        for chunk in (self.chunks if self.chunks is not None else [self.reply]):
            yield chunk


class ToolProtocolTests(unittest.TestCase):
    def test_parse_tool_calls_with_prefix_embedded_tag_and_custom_tool(self) -> None:
        raw = (
            "Let me patch that.\n"
            "<tool_calls>\n"
            '[{"name": "read", "arguments": {"path": "a.py", "note": "has </tool_calls> inside"}}, '
            '{"name": "apply_patch", "arguments": {"input": "*** Begin Patch"}}]\n'
            "</tool_calls>\n"
            "ignored trailing text"
        )
        end = find_tool_calls_end(raw)
        self.assertIsNotNone(end)
        assert end is not None
        self.assertTrue(raw[:end].endswith("</tool_calls>"))
        self.assertNotIn("ignored trailing text", raw[:end])

        prefix, calls = parse_tool_calls(raw, custom_tool_names=frozenset({"apply_patch"}))
        self.assertEqual(prefix, "Let me patch that.")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "read")
        self.assertEqual(json.loads(calls[0].arguments)["note"], "has </tool_calls> inside")
        self.assertEqual(calls[1].kind, "custom")
        self.assertEqual(calls[1].raw_input, "*** Begin Patch")

    def test_stream_filter_hides_split_opening_tag(self) -> None:
        flt = ToolCallStreamFilter(enabled=True)
        visible_parts = [
            flt.feed("Hi <to"),
            flt.feed("ol_calls>[{\"name\":\"ping\",\"arguments\":{}}]"),
            flt.feed("</tool_calls>"),
        ]
        tail, calls = flt.finish()
        self.assertEqual("".join(visible_parts), "Hi ")
        self.assertEqual(tail, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "ping")

    def test_codex_instructions_include_external_tools(self) -> None:
        req = ChatRequest(
            messages=(ChatMessage("user", "check"),),
            model="gpt-6.1-sol",
            tools=(ToolDefinition(name="get_time", description="Return UTC time", parameters={"type": "object"}),),
            tool_choice="required",
        )
        instructions, schema = CodexProvider._build_chat_instructions(req, "Base sys.")
        self.assertIsNone(schema)
        self.assertIn("<tool_calls>", instructions)
        self.assertIn("get_time", instructions)
        self.assertIn("MUST call at least one tool", instructions)


class ChatAndResponsesApiTests(unittest.TestCase):
    def _client(self, *, codex=None, agy=None):
        settings = Settings(state_dir=None, codex_api_key="test-codex", agy_api_key="test-agy")
        router = ProviderRouter(
            settings,
            codex=codex or _ProgrammableStub("codex"),
            agy=agy or _ProgrammableStub("agy"),
        )
        return TestClient(create_app(settings, router=router), headers={"x-api-key": "test-codex"})

    def test_chat_completions_tool_calling_json_and_stream_and_replay(self) -> None:
        stub = _ProgrammableStub(
            "codex",
            reply='Sure.\n<tool_calls>\n[{"name":"get_weather","arguments":{"city":"Tokyo"}}]\n</tool_calls>',
            chunks=['Sure.\n<tool_', 'calls>[{"name":"get_weather","arguments":{"city":"Tokyo"}}]</tool_calls>'],
        )
        client = self._client(codex=stub)
        tools_payload = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]

        # 非流式
        resp = client.post(
            "/codex/v1/chat/completions",
            json={"model": "codex/gpt-6.1-sol", "messages": [{"role": "user", "content": "weather?"}], "tools": tools_payload},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "Sure.")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "get_weather")
        call_id = choice["message"]["tool_calls"][0]["id"]

        # 流式不泄漏 `<tool_calls>` 原文
        sresp = client.post(
            "/codex/v1/chat/completions",
            json={
                "model": "codex/gpt-6.1-sol",
                "stream": True,
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools_payload,
            },
        )
        self.assertEqual(sresp.status_code, 200)
        self.assertNotIn("<tool_calls>", sresp.text)
        events = _parse_sse_events(sresp.text)
        self.assertEqual(events[-1][1], "[DONE]")
        deltas = [ev[1]["choices"][0] for ev in events[:-1] if isinstance(ev[1], dict)]
        self.assertTrue(any("tool_calls" in d["delta"] for d in deltas))
        self.assertEqual(deltas[-1]["finish_reason"], "tool_calls")

        # 多轮历史回放（含 content=None 的 assistant 与 role=tool 自动补全 name）
        stub.reply = "It is sunny in Tokyo."
        replay = client.post(
            "/codex/v1/chat/completions",
            json={
                "model": "codex/gpt-6.1-sol",
                "tools": tools_payload,
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": choice["message"]["tool_calls"],
                    },
                    {"role": "tool", "tool_call_id": call_id, "content": '{"temp": 22}'},
                ],
            },
        )
        self.assertEqual(replay.status_code, 200)
        self.assertNotIn("tool_calls", replay.json()["choices"][0]["message"])
        assert stub.last_request is not None
        self.assertEqual(stub.last_request.messages[2].name, "get_weather")

    def test_responses_endpoint_json_stream_and_custom_tools(self) -> None:
        agy = _ProgrammableStub(
            "agy",
            reply='Working.\n<tool_calls>[{"name":"shell","arguments":{"cmd":"ls"}},{"name":"apply_patch","arguments":{"input":"diff"}}]</tool_calls>',
            chunks=['Work', 'ing.\n<to', 'ol_calls>[{"name":"apply_patch","arguments":{"input":"diff"}}]</tool_calls>'],
        )
        client = self._client(agy=agy)
        client.headers["x-api-key"] = "test-agy"
        tools_payload = [
            {"type": "function", "name": "shell", "parameters": {"type": "object"}},
            {"type": "custom", "name": "apply_patch", "description": "Apply patch"},
        ]

        # 非流式 Responses API
        resp = client.post(
            "/agy/v1/responses",
            json={
                "model": "agy/gemini-4-carbon-medium",
                "instructions": "Be helpful.",
                "reasoning": {"effort": "low"},
                "input": [
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix it"}]},
                    {"type": "function_call", "call_id": "call_prev", "name": "shell", "arguments": '{"cmd":"pwd"}'},
                    {"type": "function_call_output", "call_id": "call_prev", "output": "/repo"},
                ],
                "tools": tools_payload,
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["x-provider"], "agy")
        body = resp.json()
        self.assertEqual(body["object"], "response")
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["output_text"], "Working.")
        self.assertEqual([item["type"] for item in body["output"]], ["message", "function_call", "custom_tool_call"])
        self.assertEqual(body["output"][2]["input"], "diff")
        self.assertEqual(body["usage"]["total_tokens"], 15)
        assert agy.last_request is not None
        self.assertEqual(agy.last_request.reasoning_effort, "low")
        self.assertEqual(agy.last_request.messages[3].name, "shell")

        # 流式 Responses API
        sresp = client.post(
            "/agy/v1/responses",
            json={
                "model": "agy/gemini-4-carbon-medium",
                "stream": True,
                "input": "patch it",
                "tools": tools_payload,
            },
        )
        self.assertEqual(sresp.status_code, 200)
        self.assertNotIn("<tool_calls>", sresp.text)
        events = _parse_sse_events(sresp.text)
        names = [name for name, _ in events]
        self.assertEqual(names[0], "response.created")
        self.assertEqual(names[1], "response.in_progress")
        self.assertIn("response.output_text.delta", names)
        self.assertIn("response.custom_tool_call_input.done", names)
        self.assertEqual(names[-1], "response.completed")
        seqs = [payload["sequence_number"] for _, payload in events if isinstance(payload, dict)]
        self.assertEqual(seqs, list(range(len(seqs))))

    def test_responses_validation_and_quota_isolation(self) -> None:
        client = self._client(
            codex=_ProgrammableStub("codex", quota=True),
            agy=_ProgrammableStub("agy", chunks=["from agy"]),
        )
        bad_part = client.post(
            "/codex/v1/responses",
            json={
                "model": "auto",
                "input": [{"role": "user", "content": [{"type": "input_audio", "data": "abc"}]}],
            },
        )
        self.assertEqual(bad_part.status_code, 400)

        bad_effort = client.post(
            "/codex/v1/responses",
            json={"model": "auto", "input": "hi", "reasoning": {"effort": "turbo"}},
        )
        self.assertEqual(bad_effort.status_code, 400)

        # 首块前用完额度，直接返回 429，即使 AGY 仍可用。
        limited = client.post("/codex/v1/responses", json={"model": "auto", "stream": True, "input": "hi"})
        self.assertEqual(limited.status_code, 429)
        self.assertEqual(limited.headers["retry-after"], "25")
        self.assertNotIn("from agy", limited.text)

        # 全部耗尽返回 429 + Retry-After
        exhausted = self._client(
            codex=_ProgrammableStub("codex", quota=True),
            agy=_ProgrammableStub("agy", quota=True),
        )
        r429 = exhausted.post("/codex/v1/responses", json={"model": "auto", "input": "hi"})
        self.assertEqual(r429.status_code, 429)
        self.assertEqual(r429.headers["retry-after"], "25")

    def test_settings_from_env_parses_agy_acp_options(self) -> None:
        env = {
            "AGY_TRANSPORT": "headless",
            "AGY_ACP_RECYCLE_SESSIONS": "42",
            "AGY_ACP_PREWARM": "true",
            "AGY_ACP_TOOLLESS_AGENT": "false",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = Settings.from_env(load_dotenv_file=False)
        self.assertEqual(cfg.agy_transport, "headless")
        self.assertEqual(cfg.agy_acp_recycle_sessions, 42)
        self.assertTrue(cfg.agy_acp_prewarm)
        self.assertFalse(cfg.agy_acp_toolless_agent)

        with patch.dict(os.environ, {"AGY_TRANSPORT": "invalid"}, clear=False):
            with self.assertRaises(ValueError):
                Settings.from_env(load_dotenv_file=False)


if __name__ == "__main__":
    unittest.main()
