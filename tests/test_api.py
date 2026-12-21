"""HTTP/OpenAPI contract tests for the FastAPI application."""
from __future__ import annotations

import base64
import io
import json
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from codex_agy_api.app import create_app
from codex_agy_api.config import Settings, cli_environment
from codex_agy_api.errors import ProviderQuotaExceededError
from codex_agy_api.providers.agy import AgyProvider
from codex_agy_api.providers.base import CatalogResult, ChatResult, ImageResult, ModelEntry
from codex_agy_api.providers.codex import CodexProvider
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
    def _client(self, *, host: str = "127.0.0.1", api_key: str = "test-codex", codex=None, agy=None):
        settings = Settings(host=host, codex_api_key=api_key, agy_api_key="test-agy" if api_key else "", state_dir=None)
        router = ProviderRouter(settings, codex=codex or _StubProvider("codex"), agy=agy or _StubProvider("agy"))
        client = TestClient(create_app(settings, router=router))
        if api_key == "test-codex":
            client.headers["x-api-key"] = api_key
        return client, router

    def test_auth_policy_for_loopback_keyed_and_non_loopback(self) -> None:
        keyless, _ = self._client(host="127.0.0.1", api_key="")
        self.assertEqual(keyless.get("/codex/v1/models").status_code, 503)

        keyed, _ = self._client(host="127.0.0.1", api_key="secret-token")
        self.assertEqual(keyed.get("/codex/v1/models").status_code, 401)
        self.assertEqual(keyed.get("/codex/v1/models", headers={"Authorization": "Bearer secret-token"}).status_code, 200)
        self.assertEqual(keyed.get("/health").status_code, 200)

        exposed, _ = self._client(host="0.0.0.0", api_key="")
        self.assertEqual(exposed.get("/codex/v1/models").status_code, 503)
        self.assertEqual(exposed.get("/readiness").status_code, 503)

    def test_empty_multipart_fields_use_defaults(self):
        provider = _StubProvider("codex")
        client, _ = self._client(codex=provider)
        for value, status in [("", 200), ("  ", 200), ("invalid", 400)]:
            for field in ("background", "response_format", "resize_mode"):
                result = client.post("/codex/v1/images/edits",
                                     files={"image": ("test.png", _png_bytes(), "image/png")},
                                     data={"prompt": "edit", field: value})
                self.assertEqual(result.status_code, status)
                if status == 200:
                    self.assertEqual(provider.last_image_req.background, "auto")
                    self.assertEqual(provider.last_image_req.resize_mode, "none")

    def test_readiness_and_openapi_docs(self) -> None:
        client, router = self._client(codex=_StubProvider("codex", ready=False), agy=_StubProvider("agy", ready=True))
        self.assertEqual(client.get("/readiness").status_code, 503)
        router.health.observe_usage("agy", {"ok": True, "authenticated": True})
        self.assertEqual(client.get("/readiness").status_code, 200)
        openapi_resp = client.get("/openapi.json")
        self.assertEqual(openapi_resp.status_code, 200)
        spec = openapi_resp.json()
        schemes = spec["components"]["securitySchemes"]
        for channel in ("Codex", "Agy"):
            self.assertIn(channel + "BearerAuth", schemes)
            self.assertIn(channel + "ApiKeyAuth", schemes)
        self.assertIn("security", spec["paths"]["/codex/v1/chat/completions"]["post"])
        self.assertNotIn("security", spec["paths"]["/health"]["get"])
        self.assertEqual(client.get("/docs").status_code, 200)

        down, _ = self._client(codex=_StubProvider("codex", ready=False), agy=_StubProvider("agy", ready=False))
        self.assertEqual(down.get("/readiness").status_code, 503)

    def test_every_channel_route_rejects_the_other_key_and_old_urls_are_retired(self) -> None:
        client, _ = self._client()
        client.headers.pop("x-api-key")
        paths = client.get("/openapi.json").json()["paths"]
        for provider, other in (("codex", "agy"), ("agy", "codex")):
            root = f"/{provider}/v1"
            for url, operations in paths.items():
                if not url.startswith(root + "/"):
                    continue
                for method, operation in operations.items():
                    with self.subTest(path=url, method=method):
                        self.assertIn({provider.title() + "BearerAuth": []}, operation["security"])
                        response = client.request(
                            method, url.format(name="x", key=provider), headers={"x-api-key": f"test-{other}"}
                        )
                        self.assertEqual(response.status_code, 401)
            for headers in ({"Authorization": f"Bearer test-{provider}"}, {"x-api-key": f"test-{provider}"}):
                catalog = client.get(root + "/models", headers=headers).json()
                self.assertEqual(list(catalog["providers"]), [provider])
                self.assertEqual([m["owned_by"] for m in catalog["data"]], [provider])
                self.assertEqual(client.get(root + "/models?provider=" + other, headers=headers).status_code, 400)
        self.assertEqual(client.post("/v1/chat/completions").status_code, 404)
        self.assertEqual(client.get("/v1/models").status_code, 404)
        self.assertEqual(client.post("/v1/admin/cooldowns/reset").status_code, 404)

    def test_keys_are_distinct_and_missing_channel_stays_closed(self) -> None:
        env = {
            "CODEX_API_KEY": "first", "AGY_API_KEY": "second", "API_KEY": "legacy",
            "CODEX_TEXT_CONCURRENCY": "3", "AGY_IMAGE_CONCURRENCY": "5",
            "PANEL_PASSWORD": "panel", "STATE_DIR": "", "PANEL_ENABLED": "false", "AGY_CLI_PATH": "agy",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env(load_dotenv_file=False)
            self.assertFalse({"CODEX_API_KEY", "AGY_API_KEY", "API_KEY", "PANEL_PASSWORD"} & cli_environment().keys())
        self.assertEqual((settings.codex_text_concurrency, settings.agy_image_concurrency), (3, 5))
        router = ProviderRouter(settings, codex=_StubProvider("codex"), agy=_StubProvider("agy"))
        client = TestClient(create_app(settings, router=router))
        for path in ("/codex/v1/models", "/agy/v1/models"):
            self.assertEqual(client.get(path, headers={"x-api-key": "legacy"}).status_code, 401)
        settings.agy_api_key = ""
        self.assertEqual(client.get("/agy/v1/models").status_code, 503)
        self.assertEqual(client.get("/codex/v1/models", headers={"x-api-key": "first"}).status_code, 200)
        settings.agy_api_key = "first"
        for path in ("/codex/v1/models", "/agy/v1/models"):
            self.assertEqual(client.get(path, headers={"x-api-key": "first"}).status_code, 503)

    def test_channel_cannot_be_overridden_by_model_headers_or_form(self) -> None:
        client, router = self._client()
        for provider, other in (("codex", "agy"), ("agy", "codex")):
            root = f"/{provider}/v1"
            client.headers["x-api-key"] = f"test-{provider}"
            body = {"messages": [{"role": "user", "content": "hello"}]}
            for header in ({"X-Provider-Priority": f"{provider},{other}"}, {f"X-{other}-Profile": "foo"}):
                resp = client.post(root + "/chat/completions", headers=header, json=body)
                self.assertEqual(resp.status_code, 400)
            resp = client.post(root + "/chat/completions", json={**body, "model": f"{other}/x"})
            self.assertEqual(resp.status_code, 400)
            resp = client.post(root + "/images/raw", data={"prompt": "sun", "provider_priority": other})
            self.assertEqual(resp.status_code, 400)
        self.assertEqual(router.usage_stats()["today"], {})

    def test_quota_returns_429_even_with_other_provider_available(self) -> None:
        for provider, other in (("codex", "agy"), ("agy", "codex")):
            client, router = self._client(**{provider: _StubProvider(provider, quota=True)})
            client.headers["x-api-key"] = f"test-{provider}"
            messages = [{"role": "user", "content": "hi"}]
            for endpoint, body in (
                ("chat/completions", {"model": "auto", "messages": messages}),
                ("responses", {"input": "hi", "stream": True}),
                ("messages", {"model": "auto", "messages": messages, "max_tokens": 32}),
                ("images/generations", {"prompt": "sun"}),
            ):
                router.reset_all_cooldowns()
                resp = client.post(f"/{provider}/v1/{endpoint}", json=body)
                self.assertEqual(resp.status_code, 429, resp.text)
                self.assertEqual(resp.headers["retry-after"], "30")
            self.assertEqual(router.usage_stats(other)["today"], {})
            resp = client.post(f"/{other}/v1/chat/completions", headers={"x-api-key": f"test-{other}"},
                               json={"model": "auto", "messages": messages})
            self.assertEqual(resp.headers["x-provider"], other)

    def test_chat_json_and_sse_streaming(self) -> None:
        client, _ = self._client()
        resp = client.post("/codex/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["choices"][0]["message"]["content"], "hello from stub")
        self.assertEqual(resp.headers["x-provider"], "codex")

        stream_resp = client.post(
            "/codex/v1/chat/completions",
            json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(stream_resp.status_code, 200)
        self.assertIn("text/event-stream", stream_resp.headers["content-type"])
        self.assertIn('"content": "hello "', stream_resp.text)
        self.assertIn("data: [DONE]", stream_resp.text)

    def test_image_endpoints_and_validation(self) -> None:
        codex = _StubProvider("codex")
        client, _ = self._client(codex=codex)

        gen = client.post("/codex/v1/images/generations", json={"prompt": "a cat", "model": "gpt-image-2"})
        self.assertEqual(gen.status_code, 200)
        raw_png = base64.b64decode(gen.json()["data"][0]["b64_json"])
        self.assertTrue(raw_png.startswith(b"\x89PNG"))

        self.assertEqual(client.post("/codex/v1/images/generations", json={"prompt": "a cat", "n": 2}).status_code, 400)
        self.assertEqual(
            client.post("/codex/v1/images/generations", json={"prompt": "a cat", "response_format": "url"}).status_code, 400
        )

        # 同时兼容 OpenAI Python SDK 的 `image[]` 字段
        edit = client.post(
            "/codex/v1/images/edits",
            files=[("image[]", ("ref.png", _png_bytes((64, 64)), "image/png"))],
            data={"prompt": "make it blue", "resize_mode": "contain", "size": "256x256"},
        )
        self.assertEqual(edit.status_code, 200)
        self.assertEqual(len(codex.last_image_req.source_paths), 1)
        self.assertEqual(codex.last_image_req.resize_mode, "contain")

        raw = client.post("/codex/v1/images/raw", data={"prompt": "a star"})
        self.assertEqual(raw.status_code, 200)
        self.assertEqual(raw.headers["content-type"], "image/png")

    def test_all_providers_quota_exhausted_returns_429_with_retry_after(self) -> None:
        client, _ = self._client(codex=_StubProvider("codex", quota=True), agy=_StubProvider("agy", quota=True))
        resp = client.post("/codex/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(resp.status_code, 429)
        self.assertEqual(resp.headers["retry-after"], "30")
        self.assertEqual(resp.json()["error"]["type"], "rate_limit_error")

    def test_chat_stream_options_include_usage_for_agy_and_codex(self) -> None:
        class _UsageAgy(AgyProvider):
            def __init__(self) -> None:
                super().__init__(transport="headless")

            def is_available(self) -> bool:
                return True

            def stream_chat(self, request, *, usage_out=None, include_thoughts=False):
                yield "hello "
                yield "agy"
                if usage_out is not None:
                    usage_out.prompt_tokens = 120
                    usage_out.completion_tokens = 45

        class _UsageCodex(CodexProvider):
            def __init__(self) -> None:
                super().__init__()

            def is_available(self) -> bool:
                return True

            def stream_chat(self, request, *, usage_out=None):
                yield "hello codex"
                if usage_out is not None:
                    usage_out.prompt_tokens = 88
                    usage_out.completion_tokens = 32

        client, _ = self._client(codex=_UsageCodex(), agy=_UsageAgy())

        def _parse_chunks(text: str) -> list[dict]:
            items = []
            for line in text.splitlines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    continue
                items.append(json.loads(raw))
            return items

        # 默认不开启 include_usage 时不发送多余的 usage 尾帧
        r_plain = client.post(
            "/agy/v1/chat/completions", headers={"x-api-key": "test-agy"},
            json={"model": "agy/gemini-4-neon-high", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(r_plain.status_code, 200)
        plain_chunks = _parse_chunks(r_plain.text)
        self.assertFalse(any("usage" in chunk for chunk in plain_chunks))

        # 开启 stream_options.include_usage=true 时 AGY 和 Codex 均在 [DONE] 前输出 choices=[] 的精确 usage 帧
        r_agy = client.post(
            "/agy/v1/chat/completions", headers={"x-api-key": "test-agy"},
            json={
                "model": "agy/gemini-4-neon-high",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        agy_chunks = _parse_chunks(r_agy.text)
        self.assertEqual(agy_chunks[-1]["choices"], [])
        self.assertEqual(
            agy_chunks[-1]["usage"],
            {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
        )

        r_codex = client.post(
            "/codex/v1/chat/completions",
            json={
                "model": "codex/gpt-6.3-astra",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        codex_chunks = _parse_chunks(r_codex.text)
        self.assertEqual(codex_chunks[-1]["choices"], [])
        self.assertEqual(
            codex_chunks[-1]["usage"],
            {"prompt_tokens": 88, "completion_tokens": 32, "total_tokens": 120},
        )


if __name__ == "__main__":
    unittest.main()
