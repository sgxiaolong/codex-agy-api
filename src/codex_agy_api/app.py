"""FastAPI application exposing isolated `/codex/v1/*` and `/agy/v1/*` routes backed by official CLIs."""
from __future__ import annotations

import atexit
import base64
import json
import math
import secrets
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Callable, Iterator
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Form, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from codex_agy_api import __version__
from codex_agy_api.agy_profiles import AgyLoginManager, AgyProfileStatus, build_agy_login_command_hint
from codex_agy_api.anthropic_api import (
    anthropic_error_payload,
    anthropic_error_type,
    build_anthropic_response,
    format_anthropic_sse,
    parse_anthropic_request,
)
from codex_agy_api.config import Settings
from codex_agy_api.errors import (
    BadRequestError,
    ProviderAuthenticationError,
    ProviderError,
    ProviderTransientError,
    ProviderQuotaExceededError,
    QueueTimeoutError,
    openai_error_payload,
)
from codex_agy_api.imaging import parse_size, persist_validated_image
from codex_agy_api.media import ImageAttachment, parse_image_reference, parse_openai_file_part
from codex_agy_api.panel import PanelAuthManager, build_panel_router, load_panel_html
from codex_agy_api.patrol import AccountPatrolManager
from codex_agy_api.process import close_all_active_processes
from codex_agy_api.profiles import CodexProfileStatus, build_login_command_hint
from codex_agy_api.providers.base import ChatMessage, StreamDelta
from codex_agy_api.responses_api import (
    build_completed_responses_payload,
    format_responses_sse,
    parse_responses_request,
    validate_json_schema_spec,
)
from codex_agy_api.router import ProviderRouter
from codex_agy_api.schemas import (
    AgyProfileCreateRequest,
    AgyProfileDeactivateResponse,
    AgyProfileDeleteResponse,
    AgyProfileItem,
    AgyProfileListResponse,
    AgyProfileProxyUpdateRequest,
    AnthropicCountTokensRequest,
    AnthropicMessageRequest,
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessageInput,
    CodexProfileCreateRequest,
    CodexProfileDeactivateResponse,
    CodexProfileDeleteResponse,
    CodexProfileItem,
    CodexProfileListResponse,
    ImageDataItem,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ModelListResponse,
    ModelObject,
    ResponseCreateRequest,
    UsageInfo,
)
from codex_agy_api.sse import ANTHROPIC_SSE_PING, OPENAI_SSE_PING, with_sse_heartbeat
from codex_agy_api.tools import (
    ToolCallItem,
    ToolCallStreamFilter,
    new_call_id,
    normalize_chat_tools,
    normalize_tool_choice,
    serialize_arguments,
    tools_are_active,
)
from codex_agy_api.updater import UpdateManager

atexit.register(close_all_active_processes)

class _InvalidClientKey(ProviderAuthenticationError):
    http_status = 401
    error_code = "invalid_api_key"


class _ChannelDisabled(ProviderTransientError):
    error_code = "api_key_required"


_MAX_UPLOAD_IMAGES = 4
_SESSION_CLEANUP_INTERVAL_SECONDS = 3600.0
_UPDATE_CHECK_INITIAL_DELAY_SECONDS = 30.0
_PATROL_INITIAL_DELAY_SECONDS = 60.0


def _encode_attempts_header(attempts: list[dict[str, Any]]) -> str:
    raw = json.dumps(attempts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _with_profile_header(
    headers: dict[str, str],
    profile: str | None,
    *,
    provider: str | None = None,
) -> dict[str, str]:
    if profile:
        header_name = "X-Agy-Profile" if provider == "agy" else "X-Codex-Profile"
        headers[header_name] = profile
    return headers


def _serialize_agy_profile_status(item: AgyProfileStatus) -> AgyProfileItem:
    return AgyProfileItem(
        name=item.profile.name,
        active=item.profile.active,
        created_at=item.profile.created_at,
        home_dir=str(item.profile.home_dir),
        proxy=item.profile.masked_proxy,
        has_proxy=bool(item.profile.proxy_url),
        login_command=build_agy_login_command_hint(item.profile.name),
        cooldown_seconds=item.cooldown_seconds,
        cooldown_groups=item.cooldown_groups,
        acp_running=item.acp_running,
        usage=item.usage,
    )


def _serialize_profile_status(item: CodexProfileStatus) -> CodexProfileItem:
    return CodexProfileItem(
        name=item.profile.name,
        active=item.profile.active,
        created_at=item.profile.created_at,
        codex_home=str(item.profile.codex_home),
        login_command=build_login_command_hint(item.profile.name),
        logged_in=item.logged_in,
        login_status=item.login_status,
        cooldown_seconds=item.cooldown_seconds,
    )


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


def _serialize_chat_tool_call(call: ToolCallItem) -> dict[str, Any]:
    return {
        "id": call.call_id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": call.arguments,
        },
    }


def _convert_chat_messages(
    raw_messages: list[ChatMessageInput],
    *,
    max_image_bytes: int,
    allow_private_image_urls: bool,
) -> tuple[ChatMessage, ...]:
    converted: list[ChatMessage] = []
    call_names: dict[str, str] = {}
    for msg_idx, msg in enumerate(raw_messages):
        parsed_calls: list[ToolCallItem] = []
        if msg.role == "assistant" and msg.tool_calls:
            for item in msg.tool_calls:
                if not isinstance(item, dict):
                    continue
                fn = item.get("function") if isinstance(item.get("function"), dict) else {}
                name = str(fn.get("name") or item.get("name") or "").strip()
                if not name:
                    continue
                call_id = str(item.get("id") or item.get("call_id") or new_call_id())
                call_names[call_id] = name
                parsed_calls.append(
                    ToolCallItem(
                        call_id=call_id,
                        name=name,
                        arguments=serialize_arguments(fn.get("arguments") if "arguments" in fn else item.get("arguments")),
                        kind="function",
                    )
                )

        text_parts: list[str] = []
        images: list[ImageAttachment] = []
        if isinstance(msg.content, str):
            text_parts.append(msg.content)
        elif isinstance(msg.content, list):
            for part_idx, part in enumerate(msg.content):
                loc = f"messages[{msg_idx}].content[{part_idx}]"
                raw_part = part.model_dump()
                part_type = str(raw_part.get("type") or "").strip().lower()
                if part_type in {"text", "input_text", "output_text"}:
                    if isinstance(raw_part.get("text"), str) and raw_part["text"]:
                        text_parts.append(raw_part["text"])
                elif part_type in {"image_url", "input_image"}:
                    raw_url = raw_part.get("image_url")
                    url = raw_url.get("url") if isinstance(raw_url, dict) else raw_url
                    if not isinstance(url, str) or not url.strip():
                        raise BadRequestError(
                            f"unsupported content at {loc}: {part_type} requires a data: URI or http(s) URL",
                            param=loc,
                            code="unsupported_content_type",
                        )
                    attachment = parse_image_reference(
                        url,
                        where=loc,
                        fetch_remote=True,
                        max_bytes=max_image_bytes,
                        allow_private=allow_private_image_urls,
                    )
                    if attachment is not None:
                        images.append(attachment)
                elif part_type in {"file", "input_file"}:
                    file_text, attachment = parse_openai_file_part(raw_part, where=loc, max_image_bytes=max_image_bytes)
                    if file_text:
                        text_parts.append(file_text)
                    if attachment is not None:
                        images.append(attachment)
                else:
                    raise BadRequestError(
                        f"unsupported content part type '{part_type or 'unknown'}' at {loc}",
                        param=loc,
                        code="unsupported_content_type",
                    )

        if images and msg.role in {"system", "developer"}:
            raise BadRequestError(
                f"messages[{msg_idx}]: images are not supported in system/developer messages",
                param=f"messages[{msg_idx}]",
            )
        resolved_name = msg.name
        if msg.role == "tool" and not resolved_name and msg.tool_call_id:
            resolved_name = call_names.get(msg.tool_call_id)
        converted.append(
            ChatMessage(
                role=msg.role,
                content="\n".join(text_parts),
                name=resolved_name,
                tool_call_id=msg.tool_call_id,
                tool_calls=tuple(parsed_calls),
                images=tuple(images),
            )
        )
    return tuple(converted)


def _format_sse_events(
    *,
    completion_id: str,
    created: int,
    model: str,
    provider: str,
    chunks: Iterator[Any],
    tools_enabled: bool = False,
    include_usage: bool = False,
    get_usage: Callable[[], tuple[int, int]] | None = None,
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
    tool_filter = ToolCallStreamFilter(enabled=tools_enabled)

    def _emit_delta(delta_obj: dict[str, Any]) -> bytes:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "provider": provider,
            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")

    try:
        for item in chunks:
            if isinstance(item, StreamDelta):
                if item.kind == "thought":
                    if item.text:
                        yield _emit_delta({"reasoning_content": item.text})
                    continue
                raw_delta = item.text
            else:
                raw_delta = str(item or "")
            if not raw_delta:
                continue
            visible = tool_filter.feed(raw_delta)
            if visible:
                yield _emit_delta({"content": visible})
        tail, calls = tool_filter.finish()
        if tail:
            yield _emit_delta({"content": tail})
        for index, call in enumerate(calls):
            tc_payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "provider": provider,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [{"index": index, **_serialize_chat_tool_call(call)}],
                        },
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(tc_payload, ensure_ascii=False)}\n\n".encode("utf-8")
        done_payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "provider": provider,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if calls else "stop"}],
        }
        yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n".encode("utf-8")
        if include_usage:
            prompt_tokens, completion_tokens = get_usage() if get_usage is not None else (0, 0)
            usage_payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "provider": provider,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
            yield f"data: {json.dumps(usage_payload, ensure_ascii=False)}\n\n".encode("utf-8")
    except ProviderError as exc:
        err = openai_error_payload(str(exc), error_type=exc.error_type, code=exc.error_code)
        yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
    except Exception:
        err = openai_error_payload("Upstream stream failed unexpectedly.", error_type="server_error", code="stream_error")
        yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
    finally:
        yield b"data: [DONE]\n\n"


def create_app(
    settings: Settings | None = None,
    *,
    router: ProviderRouter | None = None,
    panel_auth: PanelAuthManager | None = None,
    updater: UpdateManager | None = None,
    agy_login_manager: AgyLoginManager | None = None,
    patrol: AccountPatrolManager | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    cfg = settings or Settings.from_env()
    svc = router or ProviderRouter(cfg)
    patrol_mgr = patrol or AccountPatrolManager(router=svc, interval_hours=cfg.patrol_interval_hours)
    auth_mgr: PanelAuthManager | None = None
    update_mgr: UpdateManager | None = None
    login_mgr: AgyLoginManager | None = agy_login_manager
    if cfg.panel_enabled:
        auth_mgr = panel_auth or PanelAuthManager(
            configured_password=cfg.panel_password,
            state_dir=cfg.resolved_state_dir,
        )
        update_mgr = updater or UpdateManager(
            repo=cfg.panel_update_repo,
            check_interval_hours=cfg.panel_update_check_hours,
            enable_self_update=cfg.panel_enable_self_update,
            events=svc.events,
            inflight_counter=svc.inflight_count,
            on_before_restart=svc.close,
        )
        if login_mgr is None:
            login_mgr = AgyLoginManager(executable_resolver=svc.resolve_agy_executable)
        login_mgr.on_authorized = svc.agy_authorized
        svc.agy_login = login_mgr

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        bg_stop = threading.Event()
        if cfg.panel_enabled:
            threading.Thread(target=svc.resources.run, args=(bg_stop,), daemon=True, name="panel-resources").start()
        if cfg.agy_acp_prewarm:
            # 后台预热不阻塞服务监听，也不消耗任何模型额度。
            threading.Thread(target=svc.prewarm, daemon=True, name="agy-acp-prewarm").start()
        if cfg.agy_conversation_retention_hours > 0:
            def _cleanup_loop() -> None:
                while not bg_stop.wait(_SESSION_CLEANUP_INTERVAL_SECONDS):
                    try:
                        svc.cleanup_agy_sessions()
                    except Exception:
                        pass

            threading.Thread(target=_cleanup_loop, daemon=True, name="agy-session-cleanup").start()
        if update_mgr is not None and update_mgr.check_interval_seconds > 0:
            interval = update_mgr.check_interval_seconds
            mgr_ref = update_mgr

            def _update_check_loop() -> None:
                # 延迟 30 秒再首次检查，避免拖慢冷启动或让短暂测试发起多余外网请求。
                if bg_stop.wait(_UPDATE_CHECK_INITIAL_DELAY_SECONDS):
                    return
                while True:
                    try:
                        mgr_ref.check_now()
                    except Exception:
                        pass
                    if bg_stop.wait(interval):
                        return

            threading.Thread(target=_update_check_loop, daemon=True, name="codex-agy-update-check").start()
        if patrol_mgr.interval_seconds > 0:
            patrol_interval = patrol_mgr.interval_seconds

            def _patrol_loop() -> None:
                # 延迟 60 秒再首次巡检，避免影响服务冷启动或让短暂测试拉起 CLI 子进程。
                if bg_stop.wait(_PATROL_INITIAL_DELAY_SECONDS):
                    return
                while True:
                    try:
                        patrol_mgr.run_now(trigger="scheduled")
                    except Exception:
                        pass
                    if bg_stop.wait(patrol_interval):
                        return

            threading.Thread(target=_patrol_loop, daemon=True, name="codex-agy-patrol").start()
        try:
            yield
        finally:
            bg_stop.set()
            if login_mgr is not None:
                await run_in_threadpool(login_mgr.close_all)
            await run_in_threadpool(svc.close)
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
    app.state.panel_auth = auth_mgr
    app.state.updater = update_mgr
    app.state.agy_login_manager = login_mgr
    app.state.patrol = patrol_mgr

    def _custom_openapi() -> dict[str, Any]:
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        components = schema.setdefault("components", {})
        schemes = components.setdefault("securitySchemes", {})
        for channel in ("codex", "agy"):
            bearer = channel.title() + "BearerAuth"
            key = channel.title() + "ApiKeyAuth"
            description = f"Use the {channel.upper()}_API_KEY for this channel."
            schemes[bearer] = {"type": "http", "scheme": "bearer", "description": description}
            schemes[key] = {"type": "apiKey", "in": "header", "name": "x-api-key", "description": description}
            for path, operations in schema.get("paths", {}).items():
                if not path.startswith(f"/{channel}/v1/"):
                    continue
                for method, operation in operations.items():
                    if method.lower() in {"get", "post", "put", "patch", "delete"}:
                        operation["security"] = [{bearer: []}, {key: []}]
                        other_header = "x-agy-profile" if channel == "codex" else "x-codex-profile"
                        if "parameters" in operation:
                            operation["parameters"] = [
                                p for p in operation["parameters"] if p.get("name", "").lower() != other_header
                            ]
        app.openapi_schema = schema
        return schema

    app.openapi = _custom_openapi  # type: ignore[method-assign]

    if cfg.panel_enabled and auth_mgr is not None and update_mgr is not None:
        app.include_router(
            build_panel_router(
                settings=cfg,
                router=svc,
                auth=auth_mgr,
                updater=update_mgr,
                login_manager=login_mgr,
                patrol=patrol_mgr,
            )
        )

    def _is_anthropic_path(request: Request) -> bool:
        return "/v1/messages" in request.url.path

    def channel_auth(channel: str):
        # Bind authority to the registered router, never to a client-supplied selector.
        async def authenticate(request: Request) -> None:
            expected = cfg.api_key_for(channel)
            if not expected or cfg.duplicate_api_keys:
                raise _ChannelDisabled(f"Configure a distinct {channel.upper()}_API_KEY for this channel.")
            supplied = _extract_supplied_key(request)
            if not supplied or not secrets.compare_digest(supplied.encode(), expected.encode()):
                raise _InvalidClientKey(f"Missing or invalid API key for {channel}.")
            request.state.provider = channel
            other_header = "X-Agy-Profile" if channel == "codex" else "X-Codex-Profile"
            if request.headers.get(other_header):
                raise BadRequestError(f"{other_header} is invalid on the {channel} channel.", param=other_header)
            priority = request.headers.get("X-Provider-Priority")
            if priority and priority.strip().lower() != channel:
                raise BadRequestError("The URL fixes the provider.", param="X-Provider-Priority")

        return authenticate

    api = APIRouter()
    codex_api = APIRouter()
    agy_api = APIRouter()

    @app.exception_handler(ProviderError)
    async def handle_provider_error(request: Request, exc: ProviderError):
        headers: dict[str, str] = {}
        if isinstance(exc, ProviderQuotaExceededError) and exc.retry_after_seconds is not None:
            headers["Retry-After"] = str(max(1, math.ceil(exc.retry_after_seconds)))
        elif isinstance(exc, QueueTimeoutError):
            headers["Retry-After"] = "30"
        content = (
            anthropic_error_payload(str(exc), error_type=anthropic_error_type(exc))
            if _is_anthropic_path(request)
            else openai_error_payload(
                str(exc),
                error_type=exc.error_type,
                code=exc.error_code,
                param=getattr(exc, "param", None),
            )
        )
        return JSONResponse(status_code=exc.http_status, content=content, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first.get("loc", ()))
        msg = first.get("msg", "Invalid request body")
        detail = f"{loc}: {msg}" if loc else msg
        content = (
            anthropic_error_payload(detail, error_type="invalid_request_error")
            if _is_anthropic_path(request)
            else openai_error_payload(detail, param=loc or None, code="validation_error")
        )
        return JSONResponse(status_code=400, content=content)

    @app.get("/", tags=["System"])
    def root(request: Request):
        accept = request.headers.get("accept", "").lower()
        if cfg.panel_enabled and "text/html" in accept:
            return HTMLResponse(content=load_panel_html(), headers={"Cache-Control": "no-store"})
        return {
            "service": "codex-agy-api",
            "version": __version__,
            "status": "online",
            "docs": "/docs" if cfg.enable_docs else None,
            "panel": "/panel" if cfg.panel_enabled else None,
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

    @api.get("/admin/stats", tags=["Admin"])
    def get_usage_stats(request: Request) -> dict[str, Any]:
        return svc.usage_stats(request.state.provider)

    @api.post("/admin/cooldowns/reset", tags=["Admin"])
    def reset_all_cooldowns(request: Request) -> dict[str, Any]:
        channel = request.state.provider
        cleared = svc.reset_all_cooldowns(channel)
        return {"cleared": cleared, "cooldowns_seconds": svc.cooldowns.snapshot(channel)}

    @api.post("/admin/cooldowns/{key}/reset", tags=["Admin"])
    def reset_cooldown(request: Request, key: str) -> dict[str, Any]:
        channel = request.state.provider
        key = key.strip().lower()
        if key.split(":", 1)[0] != channel:
            raise BadRequestError("Cooldown key belongs to another channel.", param="key")
        cleared = svc.reset_cooldown(key)
        return {"key": key, "cleared": cleared, "cooldowns_seconds": svc.cooldowns.snapshot(channel)}

    @codex_api.get("/profiles", response_model=CodexProfileListResponse, tags=["Codex Profiles"])
    async def list_codex_profiles(
        check_login: Annotated[
            bool,
            Query(description="Probe each profile with `codex login status` (off by default to avoid spawning CLIs)."),
        ] = False,
    ) -> CodexProfileListResponse:
        active_name, items = await run_in_threadpool(svc.list_codex_profiles, check_login=check_login)
        assert svc.profile_store is not None
        return CodexProfileListResponse(
            active_profile=active_name,
            profiles_dir=str(svc.profile_store.profiles_dir),
            profiles=[_serialize_profile_status(item) for item in items],
        )

    @codex_api.post("/profiles", response_model=CodexProfileItem, status_code=201, tags=["Codex Profiles"])
    async def create_codex_profile(body: CodexProfileCreateRequest) -> CodexProfileItem:
        created = await run_in_threadpool(svc.create_codex_profile, body.name, activate=body.activate)
        return _serialize_profile_status(created)

    @codex_api.post("/profiles/deactivate", response_model=CodexProfileDeactivateResponse, tags=["Codex Profiles"])
    async def deactivate_codex_profile() -> CodexProfileDeactivateResponse:
        await run_in_threadpool(svc.deactivate_codex_profile)
        return CodexProfileDeactivateResponse(active_profile=None)

    @codex_api.post("/profiles/{name}/activate", response_model=CodexProfileItem, tags=["Codex Profiles"])
    async def activate_codex_profile(name: str) -> CodexProfileItem:
        activated = await run_in_threadpool(svc.activate_codex_profile, name)
        return _serialize_profile_status(activated)

    @codex_api.delete("/profiles/{name}", response_model=CodexProfileDeleteResponse, tags=["Codex Profiles"])
    async def delete_codex_profile(
        name: str,
        force: Annotated[
            bool,
            Query(description="Allow deleting the currently active profile and clear the active selection."),
        ] = False,
    ) -> CodexProfileDeleteResponse:
        removed = await run_in_threadpool(svc.delete_codex_profile, name, force=force)
        active = svc.profile_store.get_active_profile() if svc.profile_store is not None else None
        return CodexProfileDeleteResponse(deleted=removed.name, active_profile=active.name if active else None)

    @agy_api.get("/usage", tags=["AGY Profiles"])
    async def get_agy_usage(
        force_refresh: Annotated[
            bool,
            Query(description="Bypass the 10-minute cache and run `agy -p /usage --output-format json`."),
        ] = False,
        x_agy_profile: Annotated[
            str | None,
            Header(alias="X-Agy-Profile", description="Explicitly target a named AGY profile (Linux/WSL2/Docker only)."),
        ] = None,
    ) -> dict[str, Any]:
        return await run_in_threadpool(svc.get_agy_usage, agy_profile=x_agy_profile, force_refresh=force_refresh)

    @agy_api.get("/profiles", response_model=AgyProfileListResponse, tags=["AGY Profiles"])
    async def list_agy_profiles(
        include_usage: Annotated[
            bool,
            Query(description="Query `agy -p /usage` for each profile (uses 10-minute cache unless force_usage=true)."),
        ] = False,
        force_usage: Annotated[
            bool,
            Query(description="Force-refresh `/usage` when include_usage=true."),
        ] = False,
    ) -> AgyProfileListResponse:
        if not svc.agy_profiles_supported:
            return AgyProfileListResponse(
                supported=False,
                enabled=False,
                active_profile=None,
                profiles_dir=None,
                profiles=[],
            )
        active_name, items = await run_in_threadpool(
            svc.list_agy_profiles, include_usage=include_usage, force_usage=force_usage
        )
        assert svc.agy_profile_store is not None
        return AgyProfileListResponse(
            supported=True,
            enabled=True,
            active_profile=active_name,
            profiles_dir=str(svc.agy_profile_store.profiles_dir),
            profiles=[_serialize_agy_profile_status(item) for item in items],
        )

    @agy_api.post("/profiles", response_model=AgyProfileItem, status_code=201, tags=["AGY Profiles"])
    async def create_agy_profile(body: AgyProfileCreateRequest) -> AgyProfileItem:
        created = await run_in_threadpool(
            svc.create_agy_profile, body.name, activate=body.activate, proxy_url=body.proxy_url
        )
        return _serialize_agy_profile_status(created)

    @agy_api.post("/profiles/deactivate", response_model=AgyProfileDeactivateResponse, tags=["AGY Profiles"])
    async def deactivate_agy_profile() -> AgyProfileDeactivateResponse:
        await run_in_threadpool(svc.deactivate_agy_profile)
        return AgyProfileDeactivateResponse(active_profile=None)

    @agy_api.post("/profiles/{name}/activate", response_model=AgyProfileItem, tags=["AGY Profiles"])
    async def activate_agy_profile(name: str) -> AgyProfileItem:
        activated = await run_in_threadpool(svc.activate_agy_profile, name)
        return _serialize_agy_profile_status(activated)

    @agy_api.put("/profiles/{name}/proxy", response_model=AgyProfileItem, tags=["AGY Profiles"])
    async def set_agy_profile_proxy(name: str, body: AgyProfileProxyUpdateRequest) -> AgyProfileItem:
        updated = await run_in_threadpool(svc.set_agy_profile_proxy, name, body.proxy_url)
        return _serialize_agy_profile_status(updated)

    @agy_api.post("/profiles/{name}/proxy/test", tags=["AGY Profiles"])
    async def test_agy_profile_proxy(name: str) -> dict[str, Any]:
        return await run_in_threadpool(svc.test_agy_profile_proxy, name)

    @agy_api.delete("/profiles/{name}", response_model=AgyProfileDeleteResponse, tags=["AGY Profiles"])
    async def delete_agy_profile(
        name: str,
        force: Annotated[
            bool,
            Query(description="Allow deleting the currently active profile and clear the active selection."),
        ] = False,
    ) -> AgyProfileDeleteResponse:
        removed = await run_in_threadpool(svc.delete_agy_profile, name, force=force)
        if login_mgr is not None:
            await run_in_threadpool(login_mgr.cancel, removed.name)
        active = svc.agy_profile_store.get_active_profile() if svc.agy_profile_store is not None else None
        return AgyProfileDeleteResponse(deleted=removed.name, active_profile=active.name if active else None)

    @api.get("/models", response_model=ModelListResponse, tags=["Models"])
    def list_models(
        request: Request,
        force_refresh: Annotated[bool, Query(description="Bypass catalog cache and re-query the CLI.")] = False,
        x_codex_profile: Annotated[
            str | None,
            Header(alias="X-Codex-Profile", description="Explicitly target a named Codex profile for this request."),
        ] = None,
        x_agy_profile: Annotated[
            str | None,
            Header(alias="X-Agy-Profile", description="Explicitly target a named AGY profile (Linux/WSL2/Docker only)."),
        ] = None,
    ) -> ModelListResponse:
        if request.query_params.get("provider", request.state.provider) != request.state.provider:
            raise BadRequestError("The URL fixes the model catalog.", param="provider")
        entries, meta = svc.list_models(
            provider=request.state.provider,
            force_refresh=force_refresh,
            codex_profile=x_codex_profile,
            agy_profile=x_agy_profile,
        )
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

    @api.post("/chat/completions", response_model=ChatCompletionResponse, tags=["Chat"])
    async def chat_completions(
        request: Request,
        body: ChatCompletionRequest,
        x_codex_profile: Annotated[
            str | None,
            Header(alias="X-Codex-Profile", description="Explicitly target a named Codex profile for this request."),
        ] = None,
        x_agy_profile: Annotated[
            str | None,
            Header(alias="X-Agy-Profile", description="Explicitly target a named AGY profile (Linux/WSL2/Docker only)."),
        ] = None,
    ):
        messages = await run_in_threadpool(
            _convert_chat_messages,
            body.messages,
            max_image_bytes=cfg.image_upload_max_bytes,
            allow_private_image_urls=cfg.allow_private_image_urls,
        )
        if not any(msg.content.strip() or msg.tool_calls or msg.images or msg.role == "tool" for msg in messages):
            raise BadRequestError("messages must contain at least one non-empty text item", param="messages")

        tools = normalize_chat_tools(body.tools)
        tool_choice = normalize_tool_choice(body.tool_choice)
        active_tools = tools_are_active(tools, tool_choice)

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
                json_schema = validate_json_schema_spec(
                    body.response_format.json_schema.schema_,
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
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=body.parallel_tool_calls,
                reasoning_effort=body.reasoning_effort,
                include_thoughts=True,
                provider=request.state.provider,
                codex_profile=x_codex_profile,
                agy_profile=x_agy_profile,
            )
            headers = _with_profile_header(
                {
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Provider": handle.provider,
                    "X-Provider-Attempts": _encode_attempts_header(handle.attempts),
                },
                handle.profile,
                provider=handle.provider,
            )
            stream = with_sse_heartbeat(
                _format_sse_events(
                    completion_id=completion_id,
                    created=created,
                    model=handle.model,
                    provider=handle.provider,
                    chunks=handle.chunks,
                    tools_enabled=active_tools,
                    include_usage=bool(body.stream_options and body.stream_options.include_usage),
                    get_usage=handle.get_usage,
                ),
                interval_seconds=cfg.sse_heartbeat_seconds,
                ping=OPENAI_SSE_PING,
            )
            return StreamingResponse(stream, media_type="text/event-stream", headers=headers)

        result = await run_in_threadpool(
            svc.chat,
            messages=messages,
            model=body.model,
            response_mode=response_mode,  # type: ignore[arg-type]
            json_schema=json_schema,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=body.parallel_tool_calls,
            reasoning_effort=body.reasoning_effort,
            provider=request.state.provider,
            codex_profile=x_codex_profile,
            agy_profile=x_agy_profile,
        )
        serialized_calls = [_serialize_chat_tool_call(call) for call in result.tool_calls] if result.tool_calls else None
        reasoning_text = result.reasoning if result.reasoning.strip() else None
        payload = ChatCompletionResponse(
            id=completion_id,
            created=created,
            model=result.model,
            provider=result.provider,
            choices=[
                ChatChoice(
                    message=ChatChoiceMessage(
                        content=(result.content or None) if serialized_calls else result.content,
                        reasoning_content=reasoning_text,
                        tool_calls=serialized_calls,
                    ),
                    finish_reason="tool_calls" if serialized_calls else "stop",
                )
            ],
            usage=UsageInfo(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
        )
        content_dict = payload.model_dump(exclude_none=True)
        if serialized_calls and "content" not in content_dict["choices"][0]["message"]:
            content_dict["choices"][0]["message"]["content"] = None
        return JSONResponse(
            content=content_dict,
            headers=_with_profile_header(
                {
                    "X-Provider": result.provider,
                    "X-Provider-Attempts": _encode_attempts_header(result.attempts),
                },
                result.profile,
                provider=result.provider,
            ),
        )

    @api.post("/responses", tags=["Responses"])
    async def create_response(
        request: Request,
        body: ResponseCreateRequest,
        x_codex_profile: Annotated[
            str | None,
            Header(alias="X-Codex-Profile", description="Explicitly target a named Codex profile for this request."),
        ] = None,
        x_agy_profile: Annotated[
            str | None,
            Header(alias="X-Agy-Profile", description="Explicitly target a named AGY profile (Linux/WSL2/Docker only)."),
        ] = None,
    ):
        parsed = await run_in_threadpool(
            parse_responses_request,
            body.model_dump(),
            max_image_bytes=cfg.image_upload_max_bytes,
            allow_private_image_urls=cfg.allow_private_image_urls,
        )
        response_id = f"resp_{uuid4().hex[:24]}"
        created_at = int(time.time())

        if body.stream:
            handle = await run_in_threadpool(
                svc.stream_chat,
                messages=parsed.messages,
                model=body.model,
                response_mode=parsed.response_mode,
                json_schema=parsed.json_schema,
                tools=parsed.tools,
                tool_choice=parsed.tool_choice,
                parallel_tool_calls=parsed.parallel_tool_calls,
                reasoning_effort=parsed.reasoning_effort,
                include_thoughts=True,
                provider=request.state.provider,
                codex_profile=x_codex_profile,
                agy_profile=x_agy_profile,
            )
            headers = _with_profile_header(
                {
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Provider": handle.provider,
                    "X-Provider-Attempts": _encode_attempts_header(handle.attempts),
                },
                handle.profile,
                provider=handle.provider,
            )
            stream = with_sse_heartbeat(
                format_responses_sse(
                    response_id=response_id,
                    created_at=created_at,
                    model=handle.model,
                    provider=handle.provider,
                    chunks=handle.chunks,
                    parsed=parsed,
                    get_usage=handle.get_usage,
                ),
                interval_seconds=cfg.sse_heartbeat_seconds,
                ping=OPENAI_SSE_PING,
            )
            return StreamingResponse(stream, media_type="text/event-stream", headers=headers)

        result = await run_in_threadpool(
            svc.chat,
            messages=parsed.messages,
            model=body.model,
            response_mode=parsed.response_mode,
            json_schema=parsed.json_schema,
            tools=parsed.tools,
            tool_choice=parsed.tool_choice,
            parallel_tool_calls=parsed.parallel_tool_calls,
            reasoning_effort=parsed.reasoning_effort,
            provider=request.state.provider,
            codex_profile=x_codex_profile,
            agy_profile=x_agy_profile,
        )
        payload = build_completed_responses_payload(
            response_id=response_id,
            created_at=created_at,
            model=result.model,
            provider=result.provider,
            content=result.content,
            tool_calls=result.tool_calls,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            parsed=parsed,
            reasoning=result.reasoning,
        )
        return JSONResponse(
            content=payload,
            headers=_with_profile_header(
                {
                    "X-Provider": result.provider,
                    "X-Provider-Attempts": _encode_attempts_header(result.attempts),
                },
                result.profile,
                provider=result.provider,
            ),
        )

    @api.post("/messages", tags=["Anthropic"])
    async def create_anthropic_message(
        request: Request,
        body: AnthropicMessageRequest,
        x_codex_profile: Annotated[
            str | None,
            Header(alias="X-Codex-Profile", description="Explicitly target a named Codex profile for this request."),
        ] = None,
        x_agy_profile: Annotated[
            str | None,
            Header(alias="X-Agy-Profile", description="Explicitly target a named AGY profile (Linux/WSL2/Docker only)."),
        ] = None,
    ):
        parsed = await run_in_threadpool(
            parse_anthropic_request,
            body.model_dump(),
            fetch_remote_images=True,
            max_image_bytes=cfg.image_upload_max_bytes,
            allow_private_image_urls=cfg.allow_private_image_urls,
        )
        message_id = f"msg_{uuid4().hex[:24]}"

        if body.stream:
            handle = await run_in_threadpool(
                svc.stream_chat,
                messages=parsed.messages,
                model=body.model,
                tools=parsed.tools,
                tool_choice=parsed.tool_choice,
                parallel_tool_calls=parsed.parallel_tool_calls,
                reasoning_effort=parsed.reasoning_effort,
                include_thoughts=True,
                provider=request.state.provider,
                codex_profile=x_codex_profile,
                agy_profile=x_agy_profile,
            )
            headers = _with_profile_header(
                {
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Provider": handle.provider,
                    "X-Provider-Attempts": _encode_attempts_header(handle.attempts),
                },
                handle.profile,
                provider=handle.provider,
            )
            stream = with_sse_heartbeat(
                format_anthropic_sse(
                    message_id=message_id,
                    model=handle.model,
                    chunks=handle.chunks,
                    tools_enabled=parsed.has_active_tools,
                    estimated_input_tokens=parsed.estimated_input_tokens,
                    get_usage=handle.get_usage,
                ),
                interval_seconds=cfg.sse_heartbeat_seconds,
                ping=ANTHROPIC_SSE_PING,
            )
            return StreamingResponse(stream, media_type="text/event-stream", headers=headers)

        result = await run_in_threadpool(
            svc.chat,
            messages=parsed.messages,
            model=body.model,
            tools=parsed.tools,
            tool_choice=parsed.tool_choice,
            parallel_tool_calls=parsed.parallel_tool_calls,
            reasoning_effort=parsed.reasoning_effort,
            provider=request.state.provider,
            codex_profile=x_codex_profile,
            agy_profile=x_agy_profile,
        )
        payload = build_anthropic_response(
            message_id=message_id,
            model=result.model,
            provider=result.provider,
            content=result.content,
            reasoning=result.reasoning,
            tool_calls=result.tool_calls,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            estimated_input_tokens=parsed.estimated_input_tokens,
        )
        return JSONResponse(
            content=payload,
            headers=_with_profile_header(
                {
                    "X-Provider": result.provider,
                    "X-Provider-Attempts": _encode_attempts_header(result.attempts),
                },
                result.profile,
                provider=result.provider,
            ),
        )

    @api.post("/messages/count_tokens", tags=["Anthropic"])
    def count_anthropic_tokens(request: Request, body: AnthropicCountTokensRequest) -> dict[str, int]:
        svc.resolve_model(request.state.provider, "text", body.model)
        parsed = parse_anthropic_request(
            body.model_dump(),
            fetch_remote_images=False,
            max_image_bytes=cfg.image_upload_max_bytes,
            allow_private_image_urls=cfg.allow_private_image_urls,
            allow_empty_messages=True,
        )
        return {"input_tokens": parsed.estimated_input_tokens}

    @api.post("/images/generations", response_model=ImageGenerationResponse, tags=["Images"])
    async def generate_image_json(
        request: Request,
        body: ImageGenerationRequest,
        x_codex_profile: Annotated[
            str | None,
            Header(alias="X-Codex-Profile", description="Explicitly target a named Codex profile for this request."),
        ] = None,
        x_agy_profile: Annotated[
            str | None,
            Header(alias="X-Agy-Profile", description="Explicitly target a named AGY profile (Linux/WSL2/Docker only)."),
        ] = None,
    ):
        prompt = body.prompt.strip()
        if not prompt:
            raise BadRequestError("prompt must not be empty", param="prompt")
        if body.n != 1:
            raise BadRequestError("only n=1 is currently supported", param="n")
        if body.response_format != "b64_json":
            raise BadRequestError(
                "Use images/raw for PNG bytes. Only b64_json is supported here.",
                param="response_format",
            )
        expected_size = parse_size(body.size)

        result = await run_in_threadpool(
            svc.generate_image,
            prompt=prompt,
            model=body.model,
            expected_size=expected_size,
            resize_mode=body.resize_mode,
            background=body.background,
            provider=request.state.provider,
            codex_profile=x_codex_profile,
            agy_profile=x_agy_profile,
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
            headers=_with_profile_header(
                {
                    "X-Image-Provider": result.provider,
                    "X-Provider-Attempts": _encode_attempts_header(result.attempts),
                },
                result.profile,
                provider=result.provider,
            ),
        )

    @api.post("/images/edits", response_model=ImageGenerationResponse, tags=["Images"])
    async def edit_image_json(
        request: Request,
        prompt: Annotated[str, Form(description="Edit instructions describing the desired output.")],
        model: Annotated[str | None, Form()] = None,
        n: Annotated[int, Form()] = 1,
        size: Annotated[str | None, Form()] = "auto",
        response_format: Annotated[str, Form()] = "b64_json",
        background: Annotated[str, Form()] = "auto",
        resize_mode: Annotated[str, Form()] = "none",
        x_codex_profile: Annotated[
            str | None,
            Header(alias="X-Codex-Profile", description="Explicitly target a named Codex profile for this request."),
        ] = None,
        x_agy_profile: Annotated[
            str | None,
            Header(alias="X-Agy-Profile", description="Explicitly target a named AGY profile (Linux/WSL2/Docker only)."),
        ] = None,
    ):
        instructions = prompt.strip()
        if not instructions:
            raise BadRequestError("prompt must not be empty", param="prompt")
        if n != 1:
            raise BadRequestError("only n=1 is currently supported", param="n")
        response_format = response_format.strip() or "b64_json"
        if response_format != "b64_json":
            raise BadRequestError("only response_format='b64_json' is supported", param="response_format")
        background = background.strip() or "auto"
        resize_mode = resize_mode.strip() or "none"
        if background not in {"auto", "opaque", "transparent"}:
            raise BadRequestError("background must be 'auto', 'opaque', or 'transparent'", param="background")
        if resize_mode not in {"none", "fit", "contain"}:
            raise BadRequestError("resize_mode must be 'none', 'fit', or 'contain'", param="resize_mode")
        expected_size = parse_size(size)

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
                provider=request.state.provider,
                codex_profile=x_codex_profile,
                agy_profile=x_agy_profile,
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
            headers=_with_profile_header(
                {
                    "X-Image-Provider": result.provider,
                    "X-Provider-Attempts": _encode_attempts_header(result.attempts),
                },
                result.profile,
                provider=result.provider,
            ),
        )

    @api.post(
        "/images/raw",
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
        x_codex_profile: Annotated[
            str | None,
            Header(alias="X-Codex-Profile", description="Explicitly target a named Codex profile for this request."),
        ] = None,
        x_agy_profile: Annotated[
            str | None,
            Header(alias="X-Agy-Profile", description="Explicitly target a named AGY profile (Linux/WSL2/Docker only)."),
        ] = None,
    ) -> Response:
        instructions = prompt.strip()
        if not instructions:
            raise BadRequestError("prompt must not be empty", param="prompt")
        background = background.strip() or "auto"
        resize_mode = resize_mode.strip() or "none"
        if background not in {"auto", "opaque", "transparent"}:
            raise BadRequestError("background must be 'auto', 'opaque', or 'transparent'", param="background")
        if resize_mode not in {"none", "fit", "contain"}:
            raise BadRequestError("resize_mode must be 'none', 'fit', or 'contain'", param="resize_mode")
        expected_size = parse_size(size)
        if provider_priority and provider_priority.strip().lower() != request.state.provider:
            raise BadRequestError("The URL fixes the provider.", param="provider_priority")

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
                provider=request.state.provider,
                codex_profile=x_codex_profile,
                agy_profile=x_agy_profile,
            )
        return Response(
            content=result.png_bytes,
            media_type="image/png",
            headers=_with_profile_header(
                {
                    "X-Image-Provider": result.provider,
                    "X-Image-Model": result.model,
                    "X-Image-Size": f"{result.size[0]}x{result.size[1]}",
                    "X-Provider-Attempts": _encode_attempts_header(result.attempts),
                },
                result.profile,
                provider=result.provider,
            ),
        )

    for channel, management in (("codex", codex_api), ("agy", agy_api)):
        dependencies = [Depends(channel_auth(channel))]
        app.include_router(api, prefix=f"/{channel}/v1", dependencies=dependencies)
        app.include_router(management, prefix=f"/{channel}/v1", dependencies=dependencies)
    return app


def get_app() -> FastAPI:
    return create_app()
