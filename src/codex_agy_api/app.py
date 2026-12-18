"""FastAPI application exposing OpenAI-compatible `/v1/*` routes backed by official CLIs."""
from __future__ import annotations

import atexit
import base64
import json
import math
import secrets
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Iterator
from uuid import uuid4

from fastapi import FastAPI, Form, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from codex_agy_api import __version__
from codex_agy_api.config import Settings
from codex_agy_api.errors import (
    BadRequestError,
    ProviderError,
    ProviderQuotaExceededError,
    QueueTimeoutError,
    openai_error_payload,
)
from codex_agy_api.imaging import parse_size, persist_validated_image
from codex_agy_api.process import close_all_active_processes
from codex_agy_api.providers.base import ChatMessage
from codex_agy_api.router import ProviderRouter, parse_provider_priority
from codex_agy_api.schemas import (
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ImageDataItem,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ModelListResponse,
    ModelObject,
    UsageInfo,
)

atexit.register(close_all_active_processes)

_PUBLIC_PATHS: frozenset[str] = frozenset({"/", "/health", "/readiness", "/docs", "/redoc", "/openapi.json"})
_MAX_UPLOAD_IMAGES = 4


def _encode_attempts_header(attempts: list[dict[str, Any]]) -> str:
    raw = json.dumps(attempts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _extract_supplied_key(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


async def _read_uploaded_images(
    request: Request,
    *,
    work_dir: Path,
    max_bytes: int,
    required: bool,
) -> tuple[Path, ...]:
    form = await request.form()
    uploads: list[UploadFile] = []
    # OpenAI Python SDK 多图编辑会使用 `image[]` 字段名，这里同时兼容 `image` 与 `image[]`。
    for key in ("image", "image[]"):
        for item in form.getlist(key):
            if isinstance(item, UploadFile):
                uploads.append(item)
    if required and not uploads:
        raise BadRequestError("at least one image file is required", param="image")
    if len(uploads) > _MAX_UPLOAD_IMAGES:
        raise BadRequestError(f"at most {_MAX_UPLOAD_IMAGES} images are supported", param="image")

    saved: list[Path] = []
    for index, upload in enumerate(uploads, start=1):
        data = await upload.read(max_bytes + 1)
        await upload.close()
        if len(data) > max_bytes:
            raise BadRequestError(
                f"image #{index} exceeds maximum allowed size of {max_bytes} bytes",
                param="image",
                code="payload_too_large",
            )
        destination = work_dir / f"source-{index}.png"
        persist_validated_image(data, destination)
        saved.append(destination)
    return tuple(saved)


def _format_sse_events(
    *,
    completion_id: str,
    created: int,
    model: str,
    provider: str,
    chunks: Iterator[str],
) -> Iterator[bytes]:
    first_payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "provider": provider,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(first_payload, ensure_ascii=False)}\n\n".encode("utf-8")
    try:
        for delta in chunks:
            if not delta:
                continue
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "provider": provider,
                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        done_payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "provider": provider,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n".encode("utf-8")
    except ProviderError as exc:
        err = openai_error_payload(str(exc), error_type=exc.error_type, code=exc.error_code)
        yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
    except Exception:
        err = openai_error_payload("Upstream stream failed unexpectedly.", error_type="server_error", code="stream_error")
        yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
    finally:
        yield b"data: [DONE]\n\n"


def create_app(settings: Settings | None = None, *, router: ProviderRouter | None = None) -> FastAPI:
    """Create a configured FastAPI application instance."""
    cfg = settings or Settings.from_env()
    svc = router or ProviderRouter(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await run_in_threadpool(close_all_active_processes)

    app = FastAPI(
        title="codex-agy-api",
        version=__version__,
        description=(
            "Local OpenAI-compatible API server powered by the official OpenAI Codex CLI (`codex`) "
            "and Google Antigravity CLI (`agy`). Never reads `auth.json` tokens or spoofs internal headers."
        ),
        lifespan=lifespan,
        docs_url="/docs" if cfg.enable_docs else None,
        redoc_url="/redoc" if cfg.enable_docs else None,
        openapi_url="/openapi.json" if cfg.enable_docs else None,
    )
    app.state.settings = cfg
    app.state.router = svc

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        if request.url.path in _PUBLIC_PATHS or not request.url.path.startswith("/v1/"):
            return await call_next(request)
        if cfg.is_auth_misconfigured:
            return JSONResponse(
                status_code=503,
                content=openai_error_payload(
                    "API_KEY must be configured when binding to a non-loopback host.",
                    error_type="server_error",
                    code="api_key_required",
                ),
            )
        expected = cfg.api_key.strip()
        if not expected:
            return await call_next(request)
        supplied = _extract_supplied_key(request)
        if not supplied or not secrets.compare_digest(supplied, expected):
            return JSONResponse(
                status_code=401,
                content=openai_error_payload(
                    "Missing or invalid API key. Pass `Authorization: Bearer <API_KEY>`.",
                    error_type="authentication_error",
                    code="invalid_api_key",
                ),
            )
        return await call_next(request)

    @app.exception_handler(ProviderError)
    async def handle_provider_error(_request: Request, exc: ProviderError):
        headers: dict[str, str] = {}
        if isinstance(exc, ProviderQuotaExceededError) and exc.retry_after_seconds is not None:
            headers["Retry-After"] = str(max(1, math.ceil(exc.retry_after_seconds)))
        elif isinstance(exc, QueueTimeoutError):
            headers["Retry-After"] = "30"
        return JSONResponse(
            status_code=exc.http_status,
            content=openai_error_payload(
                str(exc),
                error_type=exc.error_type,
                code=exc.error_code,
                param=getattr(exc, "param", None),
            ),
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first.get("loc", ()))
        msg = first.get("msg", "Invalid request body")
        return JSONResponse(
            status_code=400,
            content=openai_error_payload(f"{loc}: {msg}" if loc else msg, param=loc or None, code="validation_error"),
        )

    @app.get("/", tags=["System"])
    def root() -> dict[str, Any]:
        return {
            "service": "codex-agy-api",
            "version": __version__,
            "status": "online",
            "docs": "/docs" if cfg.enable_docs else None,
        }

    @app.get("/health", tags=["System"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readiness", tags=["System"])
    def readiness():
        payload = svc.readiness()
        if payload["status"] != "ready":
            return JSONResponse(status_code=503, content=payload)
        return payload

    @app.get("/v1/models", response_model=ModelListResponse, tags=["Models"])
    def list_models(
        provider: Annotated[str | None, Query(description="Optional filter: 'codex' or 'agy'.")] = None,
        force_refresh: Annotated[bool, Query(description="Bypass catalog cache and re-query the CLI.")] = False,
    ) -> ModelListResponse:
        entries, meta = svc.list_models(provider=provider, force_refresh=force_refresh)
        now = int(time.time())
        return ModelListResponse(
            data=[
                ModelObject(
                    id=entry.model_id,
                    created=now,
                    owned_by=entry.provider,
                    display_name=entry.display_name,
                    qualified_id=f"{entry.provider}/{entry.model_id}",
                    supports_image_input=entry.supports_image_input,
                )
                for entry in entries
            ],
            providers=meta,
        )

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse, tags=["Chat"])
    async def chat_completions(
        body: ChatCompletionRequest,
        x_provider_priority: Annotated[str | None, Header(alias="X-Provider-Priority")] = None,
    ):
        priority = parse_provider_priority(x_provider_priority)
        messages = tuple(ChatMessage(role=msg.role, content=msg.as_text()) for msg in body.messages)
        if not any(msg.content.strip() for msg in messages):
            raise BadRequestError("messages must contain at least one non-empty text item", param="messages")

        response_mode = "text"
        json_schema: dict[str, Any] | None = None
        if body.response_format is not None:
            response_mode = body.response_format.type
            if response_mode == "json_schema":
                if body.response_format.json_schema is None:
                    raise BadRequestError(
                        "response_format.json_schema is required when type='json_schema'",
                        param="response_format",
                    )
                json_schema = body.response_format.json_schema.schema_
                if not isinstance(json_schema, dict) or json_schema.get("type") != "object":
                    raise BadRequestError(
                        "response_format.json_schema.schema must have root type 'object'",
                        param="response_format",
                    )

        completion_id = f"chatcmpl-{uuid4().hex[:24]}"
        created = int(time.time())
        if body.stream:
            handle = await run_in_threadpool(
                svc.stream_chat,
                messages=messages,
                model=body.model,
                response_mode=response_mode,  # type: ignore[arg-type]
                json_schema=json_schema,
                priority_override=priority,
            )
            headers = {
                "Cache-Control": "no-cache",
                "X-Provider": handle.provider,
                "X-Provider-Attempts": _encode_attempts_header(handle.attempts),
            }
            return StreamingResponse(
                _format_sse_events(
                    completion_id=completion_id,
                    created=created,
                    model=handle.model,
                    provider=handle.provider,
                    chunks=handle.chunks,
                ),
                media_type="text/event-stream",
                headers=headers,
            )

        result = await run_in_threadpool(
            svc.chat,
            messages=messages,
            model=body.model,
            response_mode=response_mode,  # type: ignore[arg-type]
            json_schema=json_schema,
            priority_override=priority,
        )
        payload = ChatCompletionResponse(
            id=completion_id,
            created=created,
            model=result.model,
            provider=result.provider,
            choices=[ChatChoice(message=ChatChoiceMessage(content=result.content))],
            usage=UsageInfo(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
        )
        return JSONResponse(
            content=payload.model_dump(),
            headers={
                "X-Provider": result.provider,
                "X-Provider-Attempts": _encode_attempts_header(result.attempts),
            },
        )

    @app.post("/v1/images/generations", response_model=ImageGenerationResponse, tags=["Images"])
    async def generate_image_json(
        body: ImageGenerationRequest,
        x_provider_priority: Annotated[str | None, Header(alias="X-Provider-Priority")] = None,
    ):
        prompt = body.prompt.strip()
        if not prompt:
            raise BadRequestError("prompt must not be empty", param="prompt")
        if body.n != 1:
            raise BadRequestError("only n=1 is currently supported", param="n")
        if body.response_format != "b64_json":
            raise BadRequestError(
                "only response_format='b64_json' is supported; use POST /v1/images/raw for PNG bytes",
                param="response_format",
            )
        expected_size = parse_size(body.size)
        priority = parse_provider_priority(x_provider_priority)

        result = await run_in_threadpool(
            svc.generate_image,
            prompt=prompt,
            model=body.model,
            expected_size=expected_size,
            resize_mode=body.resize_mode,
            background=body.background,
            priority_override=priority,
        )
        payload = ImageGenerationResponse(
            created=int(time.time()),
            data=[ImageDataItem(b64_json=base64.b64encode(result.png_bytes).decode("ascii"))],
            provider=result.provider,
            model=result.model,
            size=f"{result.size[0]}x{result.size[1]}",
        )
        return JSONResponse(
            content=payload.model_dump(),
            headers={
                "X-Image-Provider": result.provider,
                "X-Provider-Attempts": _encode_attempts_header(result.attempts),
            },
        )

    @app.post("/v1/images/edits", response_model=ImageGenerationResponse, tags=["Images"])
    async def edit_image_json(
        request: Request,
        prompt: Annotated[str, Form(description="Edit instructions describing the desired output.")],
        model: Annotated[str | None, Form()] = None,
        n: Annotated[int, Form()] = 1,
        size: Annotated[str | None, Form()] = "auto",
        response_format: Annotated[str, Form()] = "b64_json",
        background: Annotated[str, Form()] = "auto",
        resize_mode: Annotated[str, Form()] = "none",
        x_provider_priority: Annotated[str | None, Header(alias="X-Provider-Priority")] = None,
    ):
        instructions = prompt.strip()
        if not instructions:
            raise BadRequestError("prompt must not be empty", param="prompt")
        if n != 1:
            raise BadRequestError("only n=1 is currently supported", param="n")
        if response_format != "b64_json":
            raise BadRequestError("only response_format='b64_json' is supported", param="response_format")
        if background not in {"auto", "opaque", "transparent"}:
            raise BadRequestError("background must be 'auto', 'opaque', or 'transparent'", param="background")
        if resize_mode not in {"none", "fit", "contain"}:
            raise BadRequestError("resize_mode must be 'none', 'fit', or 'contain'", param="resize_mode")
        expected_size = parse_size(size)
        priority = parse_provider_priority(x_provider_priority)

        with tempfile.TemporaryDirectory(prefix="codex-agy-upload-") as temp_dir:
            sources = await _read_uploaded_images(
                request,
                work_dir=Path(temp_dir),
                max_bytes=cfg.image_upload_max_bytes,
                required=True,
            )
            result = await run_in_threadpool(
                svc.generate_image,
                prompt=instructions,
                model=model,
                source_paths=sources,
                expected_size=expected_size,
                resize_mode=resize_mode,
                background=background,
                priority_override=priority,
            )
        payload = ImageGenerationResponse(
            created=int(time.time()),
            data=[ImageDataItem(b64_json=base64.b64encode(result.png_bytes).decode("ascii"))],
            provider=result.provider,
            model=result.model,
            size=f"{result.size[0]}x{result.size[1]}",
        )
        return JSONResponse(
            content=payload.model_dump(),
            headers={
                "X-Image-Provider": result.provider,
                "X-Provider-Attempts": _encode_attempts_header(result.attempts),
            },
        )

    @app.post(
        "/v1/images/raw",
        response_class=Response,
        responses={200: {"content": {"image/png": {}}}},
        tags=["Images"],
        summary="Generate or edit an image and return raw PNG bytes",
    )
    async def generate_image_raw(
        request: Request,
        prompt: Annotated[str, Form(description="Image generation or editing prompt.")],
        model: Annotated[str | None, Form()] = None,
        size: Annotated[str | None, Form()] = "auto",
        background: Annotated[str, Form()] = "auto",
        resize_mode: Annotated[str, Form()] = "none",
        provider_priority: Annotated[str | None, Form()] = None,
        x_provider_priority: Annotated[str | None, Header(alias="X-Provider-Priority")] = None,
    ) -> Response:
        instructions = prompt.strip()
        if not instructions:
            raise BadRequestError("prompt must not be empty", param="prompt")
        if background not in {"auto", "opaque", "transparent"}:
            raise BadRequestError("background must be 'auto', 'opaque', or 'transparent'", param="background")
        if resize_mode not in {"none", "fit", "contain"}:
            raise BadRequestError("resize_mode must be 'none', 'fit', or 'contain'", param="resize_mode")
        expected_size = parse_size(size)
        priority = parse_provider_priority(provider_priority or x_provider_priority)

        with tempfile.TemporaryDirectory(prefix="codex-agy-upload-") as temp_dir:
            sources = await _read_uploaded_images(
                request,
                work_dir=Path(temp_dir),
                max_bytes=cfg.image_upload_max_bytes,
                required=False,
            )
            result = await run_in_threadpool(
                svc.generate_image,
                prompt=instructions,
                model=model,
                source_paths=sources,
                expected_size=expected_size,
                resize_mode=resize_mode,
                background=background,
                priority_override=priority,
            )
        return Response(
            content=result.png_bytes,
            media_type="image/png",
            headers={
                "X-Image-Provider": result.provider,
                "X-Image-Model": result.model,
                "X-Image-Size": f"{result.size[0]}x{result.size[1]}",
                "X-Provider-Attempts": _encode_attempts_header(result.attempts),
            },
        )

    return app


def get_app() -> FastAPI:
    return create_app()
