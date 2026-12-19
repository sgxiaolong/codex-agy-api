"""Anthropic Messages API (`/{channel}/v1/messages` & `/{channel}/v1/messages/count_tokens`) compatibility layer."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Iterator
from uuid import uuid4

from codex_agy_api.errors import (
    BadRequestError,
    NotFoundError,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderContentBlockedError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderTimeoutError,
)
from codex_agy_api.media import (
    ImageAttachment,
    decode_base64_part,
    estimate_image_tokens,
    estimate_text_tokens,
    parse_image_reference,
)
from codex_agy_api.providers.base import ChatMessage, StreamDelta
from codex_agy_api.tools import (
    ToolCallItem,
    ToolCallStreamFilter,
    ToolChoice,
    ToolDefinition,
    normalize_tool_choice,
    render_tool_instructions,
    serialize_arguments,
    tools_are_active,
)


@dataclass(frozen=True)
class ParsedAnthropicRequest:
    messages: tuple[ChatMessage, ...]
    tools: tuple[ToolDefinition, ...]
    tool_choice: ToolChoice
    parallel_tool_calls: bool
    reasoning_effort: str | None
    estimated_input_tokens: int

    @property
    def has_active_tools(self) -> bool:
        return tools_are_active(self.tools, self.tool_choice)


def anthropic_error_type(exc: ProviderError) -> str:
    if isinstance(exc, (BadRequestError, ProviderConfigurationError, ProviderContentBlockedError)):
        return "invalid_request_error"
    if isinstance(exc, ProviderAuthenticationError):
        return "authentication_error"
    if isinstance(exc, ProviderQuotaExceededError):
        return "rate_limit_error"
    if isinstance(exc, NotFoundError):
        return "not_found_error"
    if isinstance(exc, ProviderTimeoutError):
        return "timeout_error"
    return "api_error"


def anthropic_error_payload(message: str, *, error_type: str = "api_error") -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": message}}


def _parse_system(raw_system: Any) -> str:
    if raw_system is None:
        return ""
    if isinstance(raw_system, str):
        return raw_system.strip()
    if isinstance(raw_system, list):
        parts: list[str] = []
        for idx, block in enumerate(raw_system):
            if not isinstance(block, dict):
                raise BadRequestError(f"system[{idx}] must be an object", param=f"system[{idx}]")
            if block.get("type") == "text" and isinstance(block.get("text"), str) and block["text"]:
                parts.append(block["text"])
        return "\n\n".join(parts).strip()
    raise BadRequestError("system must be a string or an array of text blocks", param="system")


def _parse_anthropic_image(
    block: dict[str, Any],
    *,
    where: str,
    fetch_remote: bool,
    max_image_bytes: int,
    allow_private_image_urls: bool,
) -> tuple[ImageAttachment | None, int]:
    source = block.get("source")
    if not isinstance(source, dict):
        raise BadRequestError(f"image block at {where} requires a source object", param=where)
    source_type = str(source.get("type") or "").strip().lower()
    if source_type == "base64":
        mime = str(source.get("media_type") or "").strip().lower()
        data = str(source.get("data") or "")
        _, attachment = decode_base64_part(
            mime or "image/png",
            data,
            where=where,
            max_image_bytes=max_image_bytes,
        )
        return attachment, 1
    if source_type == "url":
        url = str(source.get("url") or "").strip()
        attachment = parse_image_reference(
            url,
            where=where,
            fetch_remote=fetch_remote,
            max_bytes=max_image_bytes,
            allow_private=allow_private_image_urls,
        )
        return attachment, 1
    raise BadRequestError(
        f"unsupported image source type '{source_type or 'unknown'}' at {where}",
        param=where,
        code="unsupported_content_type",
    )


def _parse_anthropic_document(
    block: dict[str, Any],
    *,
    where: str,
    max_image_bytes: int,
) -> tuple[str | None, ImageAttachment | None]:
    source = block.get("source")
    if not isinstance(source, dict):
        raise BadRequestError(f"document block at {where} requires a source object", param=where)
    source_type = str(source.get("type") or "").strip().lower()
    title = str(block.get("title") or "").strip()
    if source_type == "text":
        text = str(source.get("data") or "")
        return (f"[file {title}]\n{text}" if title else text), None
    if source_type == "base64":
        mime = str(source.get("media_type") or "").strip().lower()
        data = str(source.get("data") or "")
        return decode_base64_part(mime, data, where=where, filename=title, max_image_bytes=max_image_bytes)
    raise BadRequestError(
        f"unsupported document source type '{source_type or 'unknown'}' at {where}",
        param=where,
        code="unsupported_content_type",
    )


def _parse_tools(raw_tools: Any) -> tuple[ToolDefinition, ...]:
    if not isinstance(raw_tools, list):
        return ()
    parsed: list[ToolDefinition] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name or "input_schema" not in item:
            continue
        schema = item.get("input_schema") if isinstance(item.get("input_schema"), dict) else {}
        parsed.append(
            ToolDefinition(
                name=name,
                description=str(item.get("description") or "").strip(),
                parameters=schema,
                kind="function",
            )
        )
    return tuple(parsed)


def _map_thinking_effort(raw_thinking: Any) -> str | None:
    if not isinstance(raw_thinking, dict):
        return None
    mode = str(raw_thinking.get("type") or "").strip().lower()
    if mode == "disabled":
        return "low"
    if mode != "enabled":
        return None
    budget = raw_thinking.get("budget_tokens")
    if isinstance(budget, (int, float)):
        if budget >= 24_000:
            return "xhigh"
        if budget >= 10_000:
            return "high"
        if budget >= 3_000:
            return "medium"
        return "low"
    return "medium"


def parse_anthropic_request(
    body: dict[str, Any],
    *,
    fetch_remote_images: bool = True,
    max_image_bytes: int = 20 * 1024 * 1024,
    allow_private_image_urls: bool = False,
    allow_empty_messages: bool = False,
) -> ParsedAnthropicRequest:
    """将 Anthropic `/{channel}/v1/messages` 请求体解析为统一内部消息与工具定义。"""
    messages: list[ChatMessage] = []
    system_text = _parse_system(body.get("system"))
    if system_text:
        messages.append(ChatMessage(role="system", content=system_text))

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list):
        raise BadRequestError("messages must be an array", param="messages")

    call_names: dict[str, str] = {}
    counted_images = 0

    for msg_idx, raw_msg in enumerate(raw_messages):
        if not isinstance(raw_msg, dict):
            raise BadRequestError(f"messages[{msg_idx}] must be an object", param=f"messages[{msg_idx}]")
        role = str(raw_msg.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            raise BadRequestError(
                f"messages[{msg_idx}].role must be 'user' or 'assistant'",
                param=f"messages[{msg_idx}].role",
            )
        content = raw_msg.get("content")
        if isinstance(content, str):
            if content:
                messages.append(ChatMessage(role=role, content=content))
            continue
        if not isinstance(content, list):
            raise BadRequestError(
                f"messages[{msg_idx}].content must be a string or an array of content blocks",
                param=f"messages[{msg_idx}].content",
            )

        texts: list[str] = []
        images: list[ImageAttachment] = []
        tool_calls: list[ToolCallItem] = []
        tool_results: list[ChatMessage] = []

        for blk_idx, block in enumerate(content):
            loc = f"messages[{msg_idx}].content[{blk_idx}]"
            if not isinstance(block, dict):
                raise BadRequestError(f"{loc} must be an object", param=loc)
            btype = str(block.get("type") or "").strip().lower()
            if btype == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    texts.append(text)
            elif btype in {"thinking", "redacted_thinking"}:
                # 历史思考块不回传到提示词正文。
                continue
            elif btype == "image":
                attachment, inc = _parse_anthropic_image(
                    block,
                    where=loc,
                    fetch_remote=fetch_remote_images,
                    max_image_bytes=max_image_bytes,
                    allow_private_image_urls=allow_private_image_urls,
                )
                counted_images += inc
                if attachment is not None:
                    images.append(attachment)
            elif btype == "document":
                doc_text, attachment = _parse_anthropic_document(block, where=loc, max_image_bytes=max_image_bytes)
                if doc_text:
                    texts.append(doc_text)
                if attachment is not None:
                    counted_images += 1
                    images.append(attachment)
            elif btype == "tool_use" and role == "assistant":
                name = str(block.get("name") or "").strip()
                if not name:
                    raise BadRequestError(f"{loc}.name is required for tool_use", param=loc)
                call_id = str(block.get("id") or f"toolu_{uuid4().hex[:24]}")
                call_names[call_id] = name
                tool_calls.append(
                    ToolCallItem(
                        call_id=call_id,
                        name=name,
                        arguments=serialize_arguments(block.get("input", {})),
                        kind="function",
                    )
                )
            elif btype == "tool_result" and role == "user":
                call_id = str(block.get("tool_use_id") or "").strip()
                raw_out = block.get("content")
                res_texts: list[str] = []
                res_images: list[ImageAttachment] = []
                if isinstance(raw_out, str):
                    res_texts.append(raw_out)
                elif isinstance(raw_out, list):
                    for r_idx, part in enumerate(raw_out):
                        rloc = f"{loc}.content[{r_idx}]"
                        if not isinstance(part, dict):
                            continue
                        rtype = str(part.get("type") or "").strip().lower()
                        if rtype == "text" and isinstance(part.get("text"), str):
                            res_texts.append(part["text"])
                        elif rtype == "image":
                            att, inc = _parse_anthropic_image(
                                part,
                                where=rloc,
                                fetch_remote=fetch_remote_images,
                                max_image_bytes=max_image_bytes,
                                allow_private_image_urls=allow_private_image_urls,
                            )
                            counted_images += inc
                            if att is not None:
                                res_images.append(att)
                if block.get("is_error"):
                    res_texts.insert(0, "[tool error]")
                tool_results.append(
                    ChatMessage(
                        role="tool",
                        content="\n".join(t for t in res_texts if t),
                        name=call_names.get(call_id),
                        tool_call_id=call_id or None,
                        images=tuple(res_images),
                    )
                )
            else:
                raise BadRequestError(
                    f"unsupported content block type '{btype or 'unknown'}' at {loc}",
                    param=loc,
                    code="unsupported_content_type",
                )

        if tool_results:
            messages.extend(tool_results)
        if texts or images or tool_calls:
            messages.append(
                ChatMessage(
                    role=role,
                    content="\n".join(texts),
                    tool_calls=tuple(tool_calls),
                    images=tuple(images),
                )
            )

    if not allow_empty_messages and not any(
        msg.role != "system" and (msg.content.strip() or msg.tool_calls or msg.images or msg.role == "tool")
        for msg in messages
    ):
        raise BadRequestError("messages must contain at least one non-empty user or assistant turn", param="messages")

    tools = _parse_tools(body.get("tools"))
    raw_choice = body.get("tool_choice")
    tool_choice = normalize_tool_choice(raw_choice)
    parallel_tool_calls = not (isinstance(raw_choice, dict) and bool(raw_choice.get("disable_parallel_tool_use")))
    reasoning_effort = _map_thinking_effort(body.get("thinking"))

    joined_parts = [msg.content for msg in messages if msg.content]
    for msg in messages:
        for call in msg.tool_calls:
            joined_parts.append(f"{call.name} {call.arguments}")
    if tools_are_active(tools, tool_choice):
        joined_parts.append(render_tool_instructions(tools, tool_choice, parallel_tool_calls=parallel_tool_calls))
    est_tokens = estimate_text_tokens("\n".join(joined_parts)) + estimate_image_tokens(counted_images)

    return ParsedAnthropicRequest(
        messages=tuple(messages),
        tools=tools,
        tool_choice=tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        reasoning_effort=reasoning_effort,
        estimated_input_tokens=est_tokens,
    )


def _serialize_tool_use_block(call: ToolCallItem) -> dict[str, Any]:
    tool_id = call.call_id if call.call_id.startswith("toolu_") else f"toolu_{uuid4().hex[:24]}"
    try:
        parsed_input = json.loads(call.arguments)
        if not isinstance(parsed_input, dict):
            parsed_input = {"value": parsed_input}
    except (ValueError, TypeError):
        parsed_input = {"_raw": call.arguments}
    return {"type": "tool_use", "id": tool_id, "name": call.name, "input": parsed_input}


def build_anthropic_response(
    *,
    message_id: str,
    model: str,
    provider: str,
    content: str,
    reasoning: str,
    tool_calls: tuple[ToolCallItem, ...],
    prompt_tokens: int,
    completion_tokens: int,
    estimated_input_tokens: int,
) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    if reasoning.strip():
        blocks.append({"type": "thinking", "thinking": reasoning})
    if content or not tool_calls:
        blocks.append({"type": "text", "text": content})
    for call in tool_calls:
        blocks.append(_serialize_tool_use_block(call))
    input_tokens = prompt_tokens if prompt_tokens > 0 else estimated_input_tokens
    output_tokens = completion_tokens if completion_tokens > 0 else estimate_text_tokens(content + reasoning)
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "provider": provider,
        "content": blocks,
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    }


def format_anthropic_sse(
    *,
    message_id: str,
    model: str,
    chunks: Iterator[Any],
    tools_enabled: bool,
    estimated_input_tokens: int,
    get_usage: Callable[[], tuple[int, int]] | None = None,
) -> Iterator[bytes]:
    """将文本/思考增量流格式化为 Anthropic Messages API 标准 SSE 事件。"""
    def _event(name: str, data: dict[str, Any]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")

    yield _event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": estimated_input_tokens, "output_tokens": 1},
            },
        },
    )

    tool_filter = ToolCallStreamFilter(enabled=tools_enabled)
    block_index = 0
    open_block: str | None = None  # "thinking" | "text"
    emitted_chars = 0

    def _close_open_block() -> Iterator[bytes]:
        nonlocal open_block, block_index
        if open_block is not None:
            yield _event("content_block_stop", {"type": "content_block_stop", "index": block_index})
            block_index += 1
            open_block = None

    def _emit_thinking(delta: str) -> Iterator[bytes]:
        nonlocal open_block, emitted_chars
        if open_block != "thinking":
            yield from _close_open_block()
            yield _event(
                "content_block_start",
                {"type": "content_block_start", "index": block_index, "content_block": {"type": "thinking", "thinking": ""}},
            )
            open_block = "thinking"
        emitted_chars += len(delta)
        yield _event(
            "content_block_delta",
            {"type": "content_block_delta", "index": block_index, "delta": {"type": "thinking_delta", "thinking": delta}},
        )

    def _emit_text(delta: str) -> Iterator[bytes]:
        nonlocal open_block, emitted_chars
        if open_block != "text":
            yield from _close_open_block()
            yield _event(
                "content_block_start",
                {"type": "content_block_start", "index": block_index, "content_block": {"type": "text", "text": ""}},
            )
            open_block = "text"
        emitted_chars += len(delta)
        yield _event(
            "content_block_delta",
            {"type": "content_block_delta", "index": block_index, "delta": {"type": "text_delta", "text": delta}},
        )

    try:
        for item in chunks:
            if isinstance(item, StreamDelta):
                if item.kind == "thought":
                    if item.text:
                        yield from _emit_thinking(item.text)
                    continue
                raw_text = item.text
            else:
                raw_text = str(item or "")
            if not raw_text:
                continue
            visible = tool_filter.feed(raw_text)
            if visible:
                yield from _emit_text(visible)

        tail, calls = tool_filter.finish()
        if tail:
            yield from _emit_text(tail)
        yield from _close_open_block()

        for call in calls:
            block = _serialize_tool_use_block(call)
            yield _event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": block_index,
                    "content_block": {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}},
                },
            )
            partial = json.dumps(block["input"], ensure_ascii=False)
            yield _event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": block_index,
                    "delta": {"type": "input_json_delta", "partial_json": partial},
                },
            )
            yield _event("content_block_stop", {"type": "content_block_stop", "index": block_index})
            block_index += 1

        if block_index == 0:
            yield _event(
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            )
            yield _event("content_block_stop", {"type": "content_block_stop", "index": 0})

        prompt_tokens, completion_tokens = get_usage() if get_usage is not None else (0, 0)
        input_tokens = prompt_tokens if prompt_tokens > 0 else estimated_input_tokens
        output_tokens = completion_tokens if completion_tokens > 0 else max(1, emitted_chars // 4)
        yield _event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None},
                "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            },
        )
        yield _event("message_stop", {"type": "message_stop"})
    except ProviderError as exc:
        yield _event("error", anthropic_error_payload(str(exc), error_type=anthropic_error_type(exc)))
    except Exception:
        yield _event("error", anthropic_error_payload("Upstream stream failed unexpectedly.", error_type="api_error"))
