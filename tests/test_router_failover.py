"""Unit tests for routing, provider isolation, cooldown persistence, and queue limits."""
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
    def test_model_is_resolved_within_channel(self) -> None:
        router = ProviderRouter(Settings(state_dir=None), codex=_FakeProvider("codex"), agy=_FakeProvider("agy"))
        self.assertEqual(router.resolve_model("codex", "text", "auto"), "")
        self.assertEqual(router.resolve_model("agy", "image", "gpt-image-2"), "")
        self.assertEqual(router.resolve_model("agy", "text", "agy/gemini-4-neon-high"), "gemini-4-neon-high")
        with self.assertRaises(BadRequestError):
            router.resolve_model("codex", "text", "agy/gemini")

    def test_quota_isolation_and_cooldown_expiry(self) -> None:
        now = {"t": 1000.0}
        codex = _FakeProvider("codex", chat_error=ProviderQuotaExceededError("limit", retry_after_seconds=60))
        agy = _FakeProvider("agy")
        router = ProviderRouter(Settings(state_dir=None), codex=codex, agy=agy, clock=lambda: now["t"])
        for _ in range(2):
            with self.assertRaises(ProviderQuotaExceededError):
                router.chat(provider="codex", messages=(ChatMessage("user", "hi"),))
        self.assertEqual(len(codex.calls), 1)
        self.assertEqual(router.resources.snapshot()["rate_limits"], {"codex": 1})
        self.assertEqual(agy.calls, [])
        now["t"] += 61.0
        codex.chat_error = None
        third = router.chat(provider="codex", messages=(ChatMessage("user", "hi"),))
        self.assertEqual(third.provider, "codex")

    def test_non_quota_error_does_not_failover(self) -> None:
        codex = _FakeProvider("codex", chat_error=ProviderTimeoutError("slow"))
        agy = _FakeProvider("agy")
        router = ProviderRouter(Settings(state_dir=None), codex=codex, agy=agy)
        with self.assertRaises(ProviderTimeoutError):
            router.chat(provider="codex", messages=(ChatMessage("user", "hi"),))
        self.assertEqual(agy.calls, [])

    def test_stream_quota_before_first_chunk(self) -> None:
        codex = _FakeProvider("codex", chat_error=ProviderQuotaExceededError("limit"))
        agy = _FakeProvider("agy")
        router = ProviderRouter(Settings(state_dir=None), codex=codex, agy=agy)
        with self.assertRaises(ProviderQuotaExceededError):
            router.stream_chat(provider="codex", messages=(ChatMessage("user", "hi"),))
        self.assertEqual(agy.calls, [])
        self.assertEqual(router.gates["codex"]["text"].stats()["active"], 0)

    def test_queue_timeout_rejects_without_calling_provider(self) -> None:
        codex = _FakeProvider("codex", delay=0.5)
        router = ProviderRouter(
            Settings(state_dir=None, codex_text_concurrency=1, queue_timeout_seconds=0.1),
            codex=codex,
            agy=_FakeProvider("agy"),
        )
        t = threading.Thread(target=lambda: router.chat(provider="codex", messages=(ChatMessage("user", "1"),)))
        t.start()
        time.sleep(0.05)
        with self.assertRaises(QueueTimeoutError):
            router.chat(provider="codex", messages=(ChatMessage("user", "2"),))
        t.join(timeout=2)

    def test_text_stream_and_image_limits_are_independent_across_channels(self) -> None:
        router = ProviderRouter(
            Settings(state_dir=None, queue_timeout_seconds=0.1),
            codex=_FakeProvider("codex"), agy=_FakeProvider("agy"),
        )
        for provider, other in (("codex", "agy"), ("agy", "codex")):
            router.set_concurrency(provider, text_concurrency=1, image_concurrency=1)
            messages = (ChatMessage("user", "hi"),)
            stream = router.stream_chat(provider=provider, messages=messages)
            self.assertEqual(next(stream.chunks), f"chunk-{provider}")
            self.assertEqual(router.inflight_count(), 1)
            with self.assertRaises(QueueTimeoutError):
                router.chat(provider=provider, messages=messages)
            self.assertEqual(router.chat(provider=other, messages=messages).provider, other)
            self.assertEqual(router.generate_image(provider=provider, prompt="sky").provider, provider)
            with router.gates[provider]["image"].slot():
                self.assertEqual(router.inflight_count(), 2)
                with self.assertRaises(QueueTimeoutError):
                    router.generate_image(provider=provider, prompt="sky")
                self.assertEqual(router.generate_image(provider=other, prompt="sky").provider, other)
            stream.chunks.close()
            self.assertEqual(router.inflight_count(), 0)
            unopened = router.stream_chat(provider=provider, messages=messages)
            gate = router.gates[provider]["text"]
            before = gate.performance()["samples"]
            unopened.chunks.close()
            self.assertEqual(gate.performance()["samples"], before + 1)
            self.assertEqual(gate.performance()["timeouts"], 1)
            self.assertEqual(gate.performance()["peak_waiting"], 1)
            self.assertEqual(gate.performance()["peak_active"], 1)
            self.assertEqual(router.inflight_count(), 0)


if __name__ == "__main__":
    unittest.main()
