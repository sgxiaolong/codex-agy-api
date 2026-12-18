"""HTTP/OpenAPI contract tests for the FastAPI application."""
from __future__ import annotations

import base64
import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from codex_agy_api.app import create_app
from codex_agy_api.config import Settings
from codex_agy_api.errors import ProviderQuotaExceededError
from codex_agy_api.providers.base import CatalogResult, ChatResult, ImageResult, ModelEntry
from codex_agy_api.router import ProviderRouter


def _png_bytes(size: tuple[int, int] = (128, 128), color: str = "teal") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class _StubProvider:
    def __init__(self, name: str, *, ready: bool = True, quota: bool = False):
        self.name = name
        self.ready = ready
        self.quota = quota
        self.last_image_req = None

    def is_available(self) -> bool:
        return self.ready

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        return CatalogResult(models=[ModelEntry(f"{self.name}-default", f"{self.name} Default", self.name)], source="live")

    def chat(self, request):
        if self.quota:
            raise ProviderQuotaExceededError("limit", provider=self.name, retry_after_seconds=30)
        return ChatResult(content="hello from stub", provider=self.name, model=request.model, prompt_tokens=3, completion_tokens=3)

    def stream_chat(self, request):
        if self.quota:
            raise ProviderQuotaExceededError("limit", provider=self.name, retry_after_seconds=30)
        yield "hello "
        yield "world"

    def generate_image(self, request):
        self.last_image_req = request
        if self.quota:
            raise ProviderQuotaExceededError("limit", provider=self.name, retry_after_seconds=30)
        return ImageResult(png_bytes=_png_bytes(), provider=self.name, model=request.model, size=(128, 128), raw_size=(128, 128))


class ApiTests(unittest.TestCase):
    def _client(self, *, host: str = "127.0.0.1", api_key: str = "", codex=None, agy=None):
        settings = Settings(host=host, api_key=api_key, state_dir=None)
        router = ProviderRouter(settings, codex=codex or _StubProvider("codex"), agy=agy or _StubProvider("agy"))
        return TestClient(create_app(settings, router=router)), router

    def test_auth_policy_for_loopback_keyed_and_non_loopback(self) -> None:
        keyless, _ = self._client(host="127.0.0.1", api_key="")
        self.assertEqual(keyless.get("/v1/models").status_code, 200)

        keyed, _ = self._client(host="127.0.0.1", api_key="secret-token")
        self.assertEqual(keyed.get("/v1/models").status_code, 401)
        self.assertEqual(keyed.get("/v1/models", headers={"Authorization": "Bearer secret-token"}).status_code, 200)
        self.assertEqual(keyed.get("/health").status_code, 200)

        exposed, _ = self._client(host="0.0.0.0", api_key="")
        self.assertEqual(exposed.get("/v1/models").status_code, 503)
        self.assertEqual(exposed.get("/readiness").status_code, 503)

    def test_readiness_and_openapi_docs(self) -> None:
        client, _ = self._client(codex=_StubProvider("codex", ready=False), agy=_StubProvider("agy", ready=True))
        self.assertEqual(client.get("/readiness").status_code, 200)
        self.assertEqual(client.get("/openapi.json").status_code, 200)
        self.assertEqual(client.get("/docs").status_code, 200)

        down, _ = self._client(codex=_StubProvider("codex", ready=False), agy=_StubProvider("agy", ready=False))
        self.assertEqual(down.get("/readiness").status_code, 503)

    def test_chat_json_and_sse_streaming(self) -> None:
        client, _ = self._client()
        resp = client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["choices"][0]["message"]["content"], "hello from stub")
        self.assertEqual(resp.headers["x-provider"], "codex")

        stream_resp = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(stream_resp.status_code, 200)
        self.assertIn("text/event-stream", stream_resp.headers["content-type"])
        self.assertIn('"content": "hello "', stream_resp.text)
        self.assertIn("data: [DONE]", stream_resp.text)

    def test_image_endpoints_and_validation(self) -> None:
        codex = _StubProvider("codex")
        client, _ = self._client(codex=codex)

        gen = client.post("/v1/images/generations", json={"prompt": "a cat", "model": "gpt-image-2"})
        self.assertEqual(gen.status_code, 200)
        raw_png = base64.b64decode(gen.json()["data"][0]["b64_json"])
        self.assertTrue(raw_png.startswith(b"\x89PNG"))

        self.assertEqual(client.post("/v1/images/generations", json={"prompt": "a cat", "n": 2}).status_code, 400)
        self.assertEqual(
            client.post("/v1/images/generations", json={"prompt": "a cat", "response_format": "url"}).status_code, 400
        )

        # 同时兼容 OpenAI Python SDK 的 `image[]` 字段
        edit = client.post(
            "/v1/images/edits",
            files=[("image[]", ("ref.png", _png_bytes((64, 64)), "image/png"))],
            data={"prompt": "make it blue", "resize_mode": "contain", "size": "256x256"},
        )
        self.assertEqual(edit.status_code, 200)
        self.assertEqual(len(codex.last_image_req.source_paths), 1)
        self.assertEqual(codex.last_image_req.resize_mode, "contain")

        raw = client.post("/v1/images/raw", data={"prompt": "a star"})
        self.assertEqual(raw.status_code, 200)
        self.assertEqual(raw.headers["content-type"], "image/png")

    def test_all_providers_quota_exhausted_returns_429_with_retry_after(self) -> None:
        client, _ = self._client(codex=_StubProvider("codex", quota=True), agy=_StubProvider("agy", quota=True))
        resp = client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(resp.status_code, 429)
        self.assertEqual(resp.headers["retry-after"], "30")
        self.assertEqual(resp.json()["error"]["type"], "rate_limit_error")


if __name__ == "__main__":
    unittest.main()
