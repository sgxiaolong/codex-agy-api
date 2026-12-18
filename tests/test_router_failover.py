"""Unit tests for routing, quota-only failover, cooldown persistence, and queue limits."""
from __future__ import annotations

import threading
import time
import unittest

from codex_agy_api.config import Settings
from codex_agy_api.errors import (
    BadRequestError,
    ProviderQuotaExceededError,
    ProviderTimeoutError,
    QueueTimeoutError,
)
from codex_agy_api.providers.base import CatalogResult, ChatMessage, ChatResult, ImageResult, ModelEntry
from codex_agy_api.router import ProviderRouter


class _FakeProvider:
    def __init__(self, name: str, *, chat_error=None, image_error=None, delay: float = 0.0):
        self.name = name
        self.chat_error = chat_error
        self.image_error = image_error
        self.delay = delay
        self.calls: list[str] = []

    def is_available(self) -> bool:
        return True

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        return CatalogResult(models=[ModelEntry(f"{self.name}-m", f"{self.name}-m", self.name)], source="live")

    def chat(self, request):
        self.calls.append(f"chat:{request.model}")
        if self.delay:
            time.sleep(self.delay)
        if self.chat_error:
            raise self.chat_error
        return ChatResult(content=f"from-{self.name}", provider=self.name, model=request.model)

    def stream_chat(self, request):
        self.calls.append(f"stream:{request.model}")
        if self.chat_error:
            raise self.chat_error
        yield f"chunk-{self.name}"

    def generate_image(self, request):
        self.calls.append(f"image:{request.model}")
        if self.image_error:
            raise self.image_error
        return ImageResult(png_bytes=b"png", provider=self.name, model=request.model, size=(64, 64), raw_size=(64, 64))


class RouterFailoverTests(unittest.TestCase):
    def test_resolve_plan_rules(self) -> None:
        settings = Settings(state_dir=None)
        router = ProviderRouter(settings, codex=_FakeProvider("codex"), agy=_FakeProvider("agy"))
        self.assertEqual(router.resolve_plan("text", model="auto"), [("codex", ""), ("agy", "")])
        self.assertEqual(router.resolve_plan("image", model="gpt-image-2")[0][0], "codex")
        self.assertEqual(router.resolve_plan("text", model="agy/gemini-4-neon-high"), [("agy", "gemini-4-neon-high")])
        self.assertEqual(
            router.resolve_plan("text", model="gemini-4-neon-high"),
            [("agy", "gemini-4-neon-high"), ("codex", "")],
        )
        with self.assertRaises(BadRequestError):
            router.resolve_plan("text", model="agy/gemini", priority_override=("codex", "agy"))

    def test_quota_only_failover_and_cooldown_expiry(self) -> None:
        now = {"t": 1000.0}
        codex = _FakeProvider("codex", chat_error=ProviderQuotaExceededError("limit", retry_after_seconds=60))
        agy = _FakeProvider("agy")
        router = ProviderRouter(Settings(state_dir=None), codex=codex, agy=agy, clock=lambda: now["t"])

        first = router.chat(messages=(ChatMessage("user", "hi"),))
        self.assertEqual(first.provider, "agy")
        self.assertEqual(len(codex.calls), 1)

        # 冷却期内跳过 codex
        second = router.chat(messages=(ChatMessage("user", "hi"),))
        self.assertEqual(second.provider, "agy")
        self.assertEqual(len(codex.calls), 1)
        self.assertEqual(second.attempts[0]["status"], "cooldown_skipped")

        # 冷却期满恢复尝试
        now["t"] += 61.0
        codex.chat_error = None
        third = router.chat(messages=(ChatMessage("user", "hi"),))
        self.assertEqual(third.provider, "codex")

    def test_non_quota_error_does_not_failover(self) -> None:
        codex = _FakeProvider("codex", chat_error=ProviderTimeoutError("slow"))
        agy = _FakeProvider("agy")
        router = ProviderRouter(Settings(state_dir=None), codex=codex, agy=agy)
        with self.assertRaises(ProviderTimeoutError):
            router.chat(messages=(ChatMessage("user", "hi"),))
        self.assertEqual(agy.calls, [])

    def test_stream_failover_before_first_chunk(self) -> None:
        codex = _FakeProvider("codex", chat_error=ProviderQuotaExceededError("limit"))
        agy = _FakeProvider("agy")
        router = ProviderRouter(Settings(state_dir=None), codex=codex, agy=agy)
        handle = router.stream_chat(messages=(ChatMessage("user", "hi"),))
        self.assertEqual(handle.provider, "agy")
        self.assertEqual(list(handle.chunks), ["chunk-agy"])
        self.assertEqual(router.text_gate.stats()["active"], 0)

    def test_queue_timeout_rejects_without_calling_provider(self) -> None:
        codex = _FakeProvider("codex", delay=0.5)
        router = ProviderRouter(
            Settings(state_dir=None, text_concurrency=1, queue_timeout_seconds=0.1),
            codex=codex,
            agy=_FakeProvider("agy"),
        )
        t = threading.Thread(target=lambda: router.chat(messages=(ChatMessage("user", "1"),)))
        t.start()
        time.sleep(0.05)
        with self.assertRaises(QueueTimeoutError):
            router.chat(messages=(ChatMessage("user", "2"),))
        t.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
