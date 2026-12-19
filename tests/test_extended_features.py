"""Offline tests for Anthropic API, multimodal inputs, history pruning, SSE heartbeats, cleanup, and stats/admin."""
from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from codex_agy_api.app import create_app
from codex_agy_api.config import Settings
from codex_agy_api.errors import BadRequestError, ProviderQuotaExceededError
from codex_agy_api.media import ImageAttachment, parse_image_reference
from codex_agy_api.providers.agy_acp import normalize_agy_model_name, select_nearest_thought_level
from codex_agy_api.providers.base import CatalogResult, ChatMessage, ChatRequest, ChatResult, ModelEntry, StreamDelta, prepare_conversation
from codex_agy_api.router import ProviderRouter
from codex_agy_api.session_cleanup import AgySessionTracker
from codex_agy_api.sse import ANTHROPIC_SSE_PING, OPENAI_SSE_PING, with_sse_heartbeat
from codex_agy_api.stats import UsageStatsStore


def _png_b64(size: tuple[int, int] = (16, 16)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, "blue").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _StubWithThoughts:
    def __init__(self, name: str, *, reply: str = "ok", reasoning: str = "", chunks=None, quota: bool = False):
        self.name = name
        self.reply = reply
        self.reasoning = reasoning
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
            raise ProviderQuotaExceededError("limit", provider=self.name, retry_after_seconds=60)
        return ChatResult(
            content=self.reply,
            reasoning=self.reasoning,
            provider=self.name,
            model=request.model or f"{self.name}-m",
            prompt_tokens=20,
            completion_tokens=10,
        )

    def stream_chat(self, request: ChatRequest):
        self.last_request = request
        if self.quota:
            raise ProviderQuotaExceededError("limit", provider=self.name, retry_after_seconds=60)
        for item in (self.chunks if self.chunks is not None else [self.reply]):
            yield item


class MultimodalAndPruningTests(unittest.TestCase):
    def test_history_pruning_clips_old_tool_then_drops_oldest_keeping_current_whole(self) -> None:
        msgs = (
            ChatMessage("system", "sys"),
            ChatMessage("user", "old question " + "A" * 100),
            ChatMessage("assistant", "calling tool"),
            ChatMessage("tool", "T" * 1200, name="search"),
            ChatMessage("assistant", "old answer"),
            ChatMessage("user", "LATEST_QUESTION_MUST_STAY"),
        )
        # 阶段 1：截短旧 tool 输出后即可满足预算，无需丢弃历史消息
        clipped_only = prepare_conversation(msgs, max_prompt_chars=900, history_tool_result_chars=200)
        self.assertEqual(clipped_only.omitted_messages, 0)
        self.assertIn("earlier tool output omitted", clipped_only.user_prompt)
        self.assertIn("LATEST_QUESTION_MUST_STAY", clipped_only.user_prompt)

        # 阶段 2：预算更紧时，截短后继续从最早历史开始丢弃，但最新提问保持完整
        prepared = prepare_conversation(msgs, max_prompt_chars=450, history_tool_result_chars=200)
        self.assertIn("LATEST_QUESTION_MUST_STAY", prepared.user_prompt)
        self.assertGreaterEqual(prepared.omitted_messages, 1)
        self.assertIn("earlier message(s) were omitted", prepared.user_prompt)

    def test_image_limit_rejects_excess_current_and_drops_oldest_history(self) -> None:
        img = ImageAttachment("image/png", _png_b64())
        with self.assertRaises(BadRequestError):
            prepare_conversation((ChatMessage("user", "look", images=(img, img, img)),), max_images=2)

        msgs = (
            ChatMessage("user", "turn 1", images=(img, img)),
            ChatMessage("assistant", "ok"),
            ChatMessage("user", "turn 2", images=(img,)),
        )
        prepared = prepare_conversation(msgs, max_images=2)
        self.assertEqual(len(prepared.images), 2)
        self.assertIn("earlier image was omitted", prepared.user_prompt)

    def test_private_image_url_blocked_by_default(self) -> None:
        with self.assertRaises(BadRequestError) as exc:
            parse_image_reference("http://127.0.0.1/secret.png", where="test", fetch_remote=True, allow_private=False)
        self.assertEqual(exc.exception.error_code, "blocked_image_url")


class ModelNormalizationTests(unittest.TestCase):
    def test_alias_date_suffix_display_name_and_nearest_level(self) -> None:
        self.assertEqual(normalize_agy_model_name("claude-sonnet-5-5-20261201"), "claude-sonnet-5-5")
        self.assertEqual(normalize_agy_model_name("gemini-4-carbon-latest"), "gemini-4-carbon")
        self.assertEqual(normalize_agy_model_name("Gemini Neon (High)"), "gemini-4-neon-high")
        self.assertEqual(
            normalize_agy_model_name("fast", {"fast": "gemini-4-carbon-low"}),
            "gemini-4-carbon-low",
        )
        self.assertEqual(select_nearest_thought_level("xhigh", ["low", "medium", "high"]), "high")
        self.assertEqual(select_nearest_thought_level("medium", ["low", "high"]), "low")
        self.assertEqual(select_nearest_thought_level("high", ["low", "high"]), "high")


class HeartbeatCleanupAndStatsTests(unittest.TestCase):
    def test_sse_heartbeat_emits_ping_while_idle(self) -> None:
        def slow_source():
            time.sleep(0.18)
            yield b"data: hi\n\n"

        frames = list(with_sse_heartbeat(slow_source(), interval_seconds=0.05, ping=OPENAI_SSE_PING))
        self.assertIn(OPENAI_SSE_PING, frames)
        self.assertEqual(frames[-1], b"data: hi\n\n")

        # 禁用心跳时直接透传
        direct = list(with_sse_heartbeat(iter([b"a", b"b"]), interval_seconds=0, ping=ANTHROPIC_SSE_PING))
        self.assertEqual(direct, [b"a", b"b"])

    def test_session_tracker_deletes_only_tracked_expired_sessions(self) -> None:
        now = {"t": 1_000_000.0}
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "antigravity-cli"
            state_file = Path(tmp) / "sessions.json"
            for sub in ("conversations", "brain"):
                (app_dir / sub).mkdir(parents=True)
            # 网关创建的旧会话
            (app_dir / "conversations" / "gw-session-1111.db").write_text("x", encoding="utf-8")
            (app_dir / "brain" / "gw-session-1111").mkdir()
            (app_dir / "brain" / "gw-session-1111" / "note.md").write_text("x", encoding="utf-8")
            # 用户自己的个人会话（绝不能删）
            (app_dir / "conversations" / "user-personal-9999.db").write_text("keep", encoding="utf-8")

            tracker = AgySessionTracker(
                app_data_dir=app_dir,
                state_file=state_file,
                retention_hours=2.0,
                clock=lambda: now["t"],
            )
            tracker.record_session("gw-session-1111")
            self.assertEqual(tracker.cleanup_expired(), 0)
            self.assertTrue((app_dir / "conversations" / "gw-session-1111.db").exists())

            now["t"] += 2.0 * 3600 + 10
            self.assertEqual(tracker.cleanup_expired(), 1)
            self.assertFalse((app_dir / "conversations" / "gw-session-1111.db").exists())
            self.assertFalse((app_dir / "brain" / "gw-session-1111").exists())
            self.assertTrue((app_dir / "conversations" / "user-personal-9999.db").exists())

    def test_usage_stats_retention_and_persistence(self) -> None:
        now = {"t": 1_797_638_400.0}  # 2026-12-19 UTC
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stats.json"
            store = UsageStatsStore(state_file=path, clock=lambda: now["t"])
            store.record("agy", success=True, prompt_tokens=100, completion_tokens=50)
            store.record("agy", success=False)
            now["t"] += 8 * 86400
            reloaded = UsageStatsStore(state_file=path, clock=lambda: now["t"])
            snap = reloaded.snapshot()
            self.assertEqual(snap["totals_7_days"]["requests"], 0)
            reloaded.record("codex:work", success=True, prompt_tokens=12, completion_tokens=8)
            snap2 = reloaded.snapshot()
            self.assertEqual(snap2["today"]["codex:work"]["total_tokens"], 20)


class AnthropicAndAdminApiTests(unittest.TestCase):
    def _client(self, *, codex=None, agy=None, api_key: str = ""):
        settings = Settings(state_dir=None, codex_api_key="test-codex", agy_api_key=api_key or "test-agy", sse_heartbeat_seconds=0)
        router = ProviderRouter(
            settings,
            codex=codex or _StubWithThoughts("codex"),
            agy=agy or _StubWithThoughts("agy"),
        )
        client = TestClient(create_app(settings, router=router))
        if not api_key:
            client.headers["x-api-key"] = "test-agy"
        return client, router

    def test_anthropic_messages_json_stream_tools_thinking_and_count_tokens(self) -> None:
        agy = _StubWithThoughts(
            "agy",
            reasoning="step by step",
            reply='Checking.\n<tool_calls>[{"name":"read_file","arguments":{"path":"README.md"}}]</tool_calls>',
            chunks=[
                StreamDelta("thought", "step "),
                StreamDelta("thought", "2"),
                StreamDelta("text", "Checking.\n<tool_"),
                StreamDelta("text", 'calls>[{"name":"read_file","arguments":{"path":"README.md"}}]</tool_calls>'),
            ],
        )
        client, _ = self._client(agy=agy)
        img_b64 = _png_b64()
        txt_b64 = base64.b64encode(b"hello file").decode("ascii")
        body = {
            "model": "claude-sonnet-5-5-20261201",
            "system": [{"type": "text", "text": "Be concise."}],
            "thinking": {"type": "enabled", "budget_tokens": 12000},
            "tools": [{"name": "read_file", "description": "Read a file", "input_schema": {"type": "object"}}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "inspect"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
                        {"type": "document", "title": "a.txt", "source": {"type": "base64", "media_type": "text/plain", "data": txt_b64}},
                    ],
                }
            ],
        }
        # count_tokens 不下载远程图片
        count_resp = client.post(
            "/agy/v1/messages/count_tokens",
            json={
                "model": "claude-sonnet-5-5",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "你好世界"},
                            {"type": "image", "source": {"type": "url", "url": "http://127.0.0.1/never-fetched.png"}},
                        ],
                    }
                ],
            },
        )
        self.assertEqual(count_resp.status_code, 200)
        self.assertGreater(count_resp.json()["input_tokens"], 256)

        # 非流式
        resp = client.post("/agy/v1/messages", json=body)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["type"], "message")
        self.assertEqual(data["stop_reason"], "tool_use")
        self.assertEqual([b["type"] for b in data["content"]], ["thinking", "text", "tool_use"])
        self.assertEqual(data["content"][0]["thinking"], "step by step")
        self.assertEqual(data["content"][2]["input"], {"path": "README.md"})
        assert agy.last_request is not None
        self.assertEqual(agy.last_request.reasoning_effort, "high")
        self.assertEqual(len(agy.last_request.messages[1].images), 1)
        self.assertIn("[file a.txt]", agy.last_request.messages[1].content)

        # 流式（含 thinking_delta 与 input_json_delta，且不泄漏 `<tool_calls>`）
        sresp = client.post("/agy/v1/messages", json={**body, "stream": True})
        self.assertEqual(sresp.status_code, 200)
        self.assertNotIn("<tool_calls>", sresp.text)
        self.assertIn("event: message_start", sresp.text)
        self.assertIn('"type": "thinking_delta"', sresp.text)
        self.assertIn('"type": "input_json_delta"', sresp.text)
        self.assertIn('"stop_reason": "tool_use"', sresp.text)
        self.assertIn("event: message_stop", sresp.text)

    def test_anthropic_error_envelope_and_chat_multimodal_and_reasoning(self) -> None:
        agy = _StubWithThoughts("agy", reply="answer", reasoning="thought", chunks=[StreamDelta("thought", "t"), StreamDelta("text", "a")])
        client, _ = self._client(agy=agy, api_key="k1")
        unauth = client.post("/agy/v1/messages", json={"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(unauth.status_code, 401)
        self.assertEqual(unauth.json()["type"], "error")
        self.assertEqual(unauth.json()["error"]["type"], "authentication_error")

        # Chat Completions 多模态图片 + 纯文本 file + reasoning_content
        headers = {"Authorization": "Bearer k1"}
        img_uri = f"data:image/png;base64,{_png_b64()}"
        csv_b64 = base64.b64encode(b"a,b\n1,2").decode("ascii")
        csv_uri = f"data:text/csv;base64,{csv_b64}"
        chat_resp = client.post(
            "/agy/v1/chat/completions",
            headers=headers,
            json={
                "model": "agy/gemini-4-neon",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "check"},
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "file", "file": {"filename": "d.csv", "file_data": csv_uri}},
                        ],
                    }
                ],
            },
        )
        self.assertEqual(chat_resp.status_code, 200)
        msg = chat_resp.json()["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "thought")
        assert agy.last_request is not None
        self.assertEqual(len(agy.last_request.messages[0].images), 1)
        self.assertIn("[file d.csv]", agy.last_request.messages[0].content)

        # Responses API 多模态 input_image + reasoning 输出
        resp_resp = client.post(
            "/agy/v1/responses",
            headers=headers,
            json={
                "model": "agy/gemini-4-neon",
                "input": [{"role": "user", "content": [{"type": "input_image", "image_url": img_uri}]}],
            },
        )
        self.assertEqual(resp_resp.status_code, 200)
        self.assertEqual([item["type"] for item in resp_resp.json()["output"]], ["reasoning", "message"])

    def test_admin_stats_and_cooldown_reset(self) -> None:
        client, router = self._client(
            codex=_StubWithThoughts("codex", quota=True),
            agy=_StubWithThoughts("agy", reply="ok"),
        )
        codex = {"x-api-key": "test-codex"}
        body = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        r = client.post("/codex/v1/chat/completions", headers=codex, json=body)
        self.assertEqual(r.status_code, 429)
        self.assertIn("codex", router.cooldowns.snapshot())
        self.assertEqual(client.post("/agy/v1/chat/completions", json=body).status_code, 200)
        stats = client.get("/codex/v1/admin/stats", headers=codex).json()
        self.assertEqual(stats["today"]["codex"]["failure"], 1)
        self.assertNotIn("agy", stats["today"])
        self.assertEqual(stats["totals_7_days"]["success"], 0)
        agy_stats = client.get("/agy/v1/admin/stats").json()
        self.assertEqual(agy_stats["today"]["agy"]["success"], 1)
        self.assertEqual(agy_stats["today"]["agy"]["total_tokens"], 30)
        self.assertEqual(agy_stats["cooldowns_seconds"], {})
        self.assertEqual(client.post("/agy/v1/admin/cooldowns/codex/reset").status_code, 400)
        reset_one = client.post("/codex/v1/admin/cooldowns/codex/reset", headers=codex).json()
        self.assertTrue(reset_one["cleared"])
        self.assertEqual(reset_one["cooldowns_seconds"], {})
        router.cooldowns.mark_exhausted("agy", 120)
        router.cooldowns.mark_exhausted("codex:work", 120)
        reset_all = client.post("/agy/v1/admin/cooldowns/reset").json()
        self.assertEqual(reset_all["cleared"], ["agy"])
        self.assertEqual(reset_all["cooldowns_seconds"], {})
        self.assertIn("codex:work", router.cooldowns.snapshot())

    def test_settings_env_parses_new_extended_options(self) -> None:
        env = {
            "AGY_MAX_PROMPT_CHARS": "80000",
            "AGY_HISTORY_TOOL_RESULT_CHARS": "2000",
            "AGY_MAX_IMAGES": "50",
            "AGY_MAX_CONTINUE": "5",
            "AGY_CONVERSATION_RETENTION_HOURS": "12",
            "AGY_MODEL_ALIASES": "sonnet=claude-sonnet-5-5-medium, fast = gemini-4-carbon-low",
            "SSE_HEARTBEAT_SECONDS": "20",
            "ALLOW_PRIVATE_IMAGE_URLS": "true",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = Settings.from_env(load_dotenv_file=False)
        self.assertEqual(cfg.agy_max_prompt_chars, 80000)
        self.assertEqual(cfg.agy_history_tool_result_chars, 2000)
        self.assertEqual(cfg.agy_max_images, 50)
        self.assertEqual(cfg.agy_max_continue, 5)
        self.assertEqual(cfg.agy_conversation_retention_hours, 12.0)
        self.assertEqual(cfg.agy_model_aliases, {"sonnet": "claude-sonnet-5-5-medium", "fast": "gemini-4-carbon-low"})
        self.assertEqual(cfg.sse_heartbeat_seconds, 20.0)
        self.assertTrue(cfg.allow_private_image_urls)


if __name__ == "__main__":
    unittest.main()
