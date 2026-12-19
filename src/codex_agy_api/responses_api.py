"""OpenAI Responses API (`/{channel}/v1/responses`) request parsing, payload builders, and SSE formatting."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Iterator
from uuid import uuid4

from codex_agy_api.errors import BadRequestError, ProviderError
from codex_agy_api.media import ImageAttachment, parse_image_reference, parse_openai_file_part
from codex_agy_api.providers.base import ChatMessage, ResponseMode, StreamDelta
from codex_agy_api.tools import (
    ToolCallItem,
    ToolCallStreamFilter,
    ToolChoice,
    ToolDefinition,
    normalize_responses_tools,
    normalize_tool_choice,
    serialize_arguments,
    tools_are_active,
)

_TEXT_PART_TYPES: frozenset[str] = frozenset({"input_text", "output_text", "text", "summary_text"})
_VALID_REASONING_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh"})


@dataclass(frozen=True)
class ParsedResponsesRequest:
    messages: tuple[ChatMessage, ...]
    tools: tuple[ToolDefinition, ...]
    tool_choice: ToolChoice
    parallel_tool_calls: bool
    response_mode: ResponseMode
    json_schema: dict[str, Any] | None
    reasoning_effort: str | None
    text_format: dict[str, Any]
    raw_tools: list[dict[str, Any]]
    raw_tool_choice: Any
    metadata: dict[str, Any]

    @property
    def custom_tool_names(self) -> frozenset[str]:
        return frozenset(tool.name for tool in self.tools if tool.kind == "custom")

    @property
    def has_active_tools(self) -> bool:
        return tools_are_active(self.tools, self.tool_choice)


def validate_json_schema_spec(schema: Any, *, param: str) -> dict[str, Any]:
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise BadRequestError(f"{param} must be a JSON Schema object with root type 'object'", param=param)
    return schema


def _extract_content_parts(
    content: Any,
    *,
    where: str,
    max_image_bytes: int,
    allow_private_image_urls: bool,
) -> tuple[str, tuple[ImageAttachment, ...]]:
    if content is None:
        return "", ()
    if isinstance(content, str):
        return content, ()
    if not isinstance(content, list):
        raise BadRequestError(f"{where} must be a string or an array of content parts", param=where)
    parts: list[str] = []
    images: list[ImageAttachment] = []
    for index, part in enumerate(content):
        loc = f"{where}[{index}]"
        if not isinstance(part, dict):
            raise BadRequestError(f"{loc} must be an object", param=loc)
        part_type = str(part.get("type") or "")
        if part_type in _TEXT_PART_TYPES:
            text = part.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        elif part_type == "refusal":
            refusal = part.get("refusal")
            if isinstance(refusal, str) and refusal:
                parts.append(refusal)
        elif part_type in {"input_image", "image_url"}:
            raw_url = part.get("image_url")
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
        elif part_type in {"input_file", "file"}:
            file_text, attachment = parse_openai_file_part(part, where=loc, max_image_bytes=max_image_bytes)
            if file_text:
                parts.append(file_text)
            if attachment is not None:
                images.append(attachment)
        else:
            raise BadRequestError(
                f"unsupported content part type '{part_type or 'unknown'}' at {loc}",
                param=loc,
                code="unsupported_content_type",
            )
    return "\n".join(parts), tuple(images)


def _parse_input_items(
    raw_input: Any,
    *,
    max_image_bytes: int,
    allow_private_image_urls: bool,
) -> list[ChatMessage]:
    if raw_input is None:
        raise BadRequestError("input is required", param="input")
    if isinstance(raw_input, str):
        items: list[Any] = [{"type": "message", "role": "user", "content": raw_input}]
    elif isinstance(raw_input, list):
        items = raw_input
    else:
        raise BadRequestError("input must be a string or a list of input items", param="input")

    messages: list[ChatMessage] = []
    call_names: dict[str, str] = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise BadRequestError(f"input[{index}] must be an object", param=f"input[{index}]")
        item_type = str(item.get("type") or ("message" if item.get("role") else "")).strip()
        if item_type == "message":
            role = str(item.get("role") or "user").strip().lower()
            text, images = _extract_content_parts(
                item.get("content"),
                where=f"input[{index}].content",
                max_image_bytes=max_image_bytes,
                allow_private_image_urls=allow_private_image_urls,
            )
            if role in {"system", "developer"}:
                if images:
                    raise BadRequestError(
                        f"input[{index}].content images are not supported in system/developer messages",
                        param=f"input[{index}].content",
                    )
                if text:
                    messages.append(ChatMessage(role="system", content=text))
            elif role == "assistant":
                messages.append(ChatMessage(role="assistant", content=text, images=images))
            else:
                messages.append(ChatMessage(role="user", content=text, images=images))
        elif item_type in {"function_call", "custom_tool_call"}:
            call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid4().hex[:24]}")
            name = str(item.get("name") or "").strip()
            if name:
                call_names[call_id] = name
            if item_type == "custom_tool_call":
                raw_text = str(item.get("input") or "")
                call = ToolCallItem(
                    call_id=call_id,
                    name=name,
                    arguments=json.dumps({"input": raw_text}, ensure_ascii=False),
                    kind="custom",
                    raw_input=raw_text,
                )
            else:
                call = ToolCallItem(
                    call_id=call_id,
                    name=name,
                    arguments=serialize_arguments(item.get("arguments")),
                    kind="function",
                )
            if messages and messages[-1].role == "assistant":
                prev = messages[-1]
                messages[-1] = ChatMessage(
                    role="assistant",
                    content=prev.content,
                    tool_calls=(*prev.tool_calls, call),
                    images=prev.images,
                )
            else:
                messages.append(ChatMessage(role="assistant", content="", tool_calls=(call,)))
        elif item_type in {"function_call_output", "custom_tool_call_output"}:
            call_id = str(item.get("call_id") or "")
            raw_output = item.get("output")
            if isinstance(raw_output, str):
                output_text, output_images = raw_output, ()
            else:
                output_text, output_images = _extract_content_parts(
                    raw_output,
                    where=f"input[{index}].output",
                    max_image_bytes=max_image_bytes,
                    allow_private_image_urls=allow_private_image_urls,
                )
            messages.append(
                ChatMessage(
                    role="tool",
                    content=output_text,
                    name=call_names.get(call_id),
                    tool_call_id=call_id or None,
                    images=output_images,
                )
            )
        # 其余 Responses API 内部项（如 reasoning、item_reference）在无状态网关中安全忽略。
    return messages


def parse_responses_request(
    body: dict[str, Any],
    *,
    max_image_bytes: int = 20 * 1024 * 1024,
    allow_private_image_urls: bool = False,
) -> ParsedResponsesRequest:
    """将 OpenAI `/{channel}/v1/responses` 请求体解析为路由器可直接消费的结构。"""
    messages: list[ChatMessage] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append(ChatMessage(role="system", content=instructions.strip()))
    messages.extend(
        _parse_input_items(
            body.get("input"),
            max_image_bytes=max_image_bytes,
            allow_private_image_urls=allow_private_image_urls,
        )
    )

    if not any(msg.content.strip() or msg.tool_calls or msg.images or msg.role == "tool" for msg in messages):
        raise BadRequestError("input must contain at least one non-empty message or tool item", param="input")

    raw_text_cfg = body.get("text") if isinstance(body.get("text"), dict) else {}
    raw_fmt = raw_text_cfg.get("format") if isinstance(raw_text_cfg.get("format"), dict) else {}
    fmt_type = str(raw_fmt.get("type") or "text").strip().lower()
    response_mode: ResponseMode = "text"
    json_schema: dict[str, Any] | None = None
    text_format: dict[str, Any] = {"type": "text"}
    if fmt_type == "json_object":
        response_mode = "json_object"
        text_format = {"type": "json_object"}
    elif fmt_type == "json_schema":
        response_mode = "json_schema"
        json_schema = validate_json_schema_spec(raw_fmt.get("schema"), param="text.format.schema")
        text_format = dict(raw_fmt)
    elif fmt_type != "text":
        raise BadRequestError(
            f"unsupported text.format.type '{fmt_type}'; expected 'text', 'json_object', or 'json_schema'",
            param="text.format.type",
        )

    reasoning_cfg = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
    raw_effort = reasoning_cfg.get("effort")
    reasoning_effort: str | None = None
    if isinstance(raw_effort, str) and raw_effort.strip():
        lowered = raw_effort.strip().lower()
        if lowered not in _VALID_REASONING_EFFORTS:
            raise BadRequestError(
                f"reasoning.effort must be one of: {', '.join(sorted(_VALID_REASONING_EFFORTS))}",
                param="reasoning.effort",
            )
        reasoning_effort = lowered

    raw_tools = body.get("tools") if isinstance(body.get("tools"), list) else []
    tools = normalize_responses_tools(raw_tools)
    raw_tool_choice = body.get("tool_choice", "auto")
    tool_choice = normalize_tool_choice(raw_tool_choice)
    parallel_tool_calls = body.get("parallel_tool_calls") is not False
    metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}

    return ParsedResponsesRequest(
        messages=tuple(messages),
        tools=tools,
        tool_choice=tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        response_mode=response_mode,
        json_schema=json_schema,
        reasoning_effort=reasoning_effort,
        text_format=text_format,
        raw_tools=raw_tools,
        raw_tool_choice=raw_tool_choice,
        metadata=metadata,
    )


def build_usage_dict(prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    return {
        "input_tokens": prompt_tokens,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": completion_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": prompt_tokens + completion_tokens,
    }


def serialize_response_tool_call(call: ToolCallItem) -> dict[str, Any]:
    if call.kind == "custom":
        return {
            "type": "custom_tool_call",
            "id": f"ctc_{uuid4().hex[:24]}",
            "call_id": call.call_id,
            "name": call.name,
            "input": call.raw_input if call.raw_input is not None else call.arguments,
            "status": "completed",
        }
    return {
        "type": "function_call",
        "id": f"fc_{uuid4().hex[:24]}",
        "call_id": call.call_id,
        "name": call.name,
        "arguments": call.arguments,
        "status": "completed",
    }


def build_responses_object(
    *,
    response_id: str,
    created_at: int,
    model: str,
    provider: str,
    status: str,
    output: list[dict[str, Any]],
    parsed: ParsedResponsesRequest,
    usage: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
    output_text: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model,
        "provider": provider,
        "output": output,
        "error": error,
        "incomplete_details": None,
        "usage": usage,
        "parallel_tool_calls": parsed.parallel_tool_calls,
        "tool_choice": parsed.raw_tool_choice,
        "tools": parsed.raw_tools,
        "metadata": parsed.metadata,
        "text": {"format": parsed.text_format},
        "store": False,
    }
    if output_text is not None:
        payload["output_text"] = output_text
    return payload


def build_completed_responses_payload(
    *,
    response_id: str,
    created_at: int,
    model: str,
    provider: str,
    content: str,
    tool_calls: tuple[ToolCallItem, ...],
    prompt_tokens: int,
    completion_tokens: int,
    parsed: ParsedResponsesRequest,
    reasoning: str = "",
) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if reasoning.strip():
        output.append(
            {
                "type": "reasoning",
                "id": f"rs_{uuid4().hex[:24]}",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": reasoning}],
            }
        )
    if content or not tool_calls:
        output.append(
            {
                "type": "message",
                "id": f"msg_{uuid4().hex[:24]}",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": content, "annotations": []}],
            }
        )
    for call in tool_calls:
        output.append(serialize_response_tool_call(call))
    return build_responses_object(
        response_id=response_id,
        created_at=created_at,
        model=model,
        provider=provider,
        status="completed",
        output=output,
        parsed=parsed,
        usage=build_usage_dict(prompt_tokens, completion_tokens),
        output_text=content,
    )


def format_responses_sse(
    *,
    response_id: str,
    created_at: int,
    model: str,
    provider: str,
    chunks: Iterator[Any],
    parsed: ParsedResponsesRequest,
    get_usage: Callable[[], tuple[int, int]] | None = None,
) -> Iterator[bytes]:
    """将文本/思考增量流格式化为 OpenAI Responses API 标准 SSE 事件序列（含工具调用）。"""
    sequence = 0

    def _event(name: str, data: dict[str, Any]) -> bytes:
        nonlocal sequence
        envelope = {"type": name, "sequence_number": sequence, **data}
        sequence += 1
        return f"event: {name}\ndata: {json.dumps(envelope, ensure_ascii=False)}\n\n".encode("utf-8")

    def _snapshot(status: str, output: list[dict[str, Any]], *, usage: dict[str, Any] | None = None, error: dict[str, Any] | None = None) -> dict[str, Any]:
        return build_responses_object(
            response_id=response_id,
            created_at=created_at,
            model=model,
            provider=provider,
            status=status,
            output=output,
            parsed=parsed,
            usage=usage,
            error=error,
        )

    tool_filter = ToolCallStreamFilter(
        enabled=parsed.has_active_tools,
        custom_tool_names=parsed.custom_tool_names,
    )
    output_items: list[dict[str, Any]] = []
    reasoning_id = f"rs_{uuid4().hex[:24]}"
    reasoning_parts: list[str] = []
    reasoning_opened = False
    reasoning_index = 0
    message_id = f"msg_{uuid4().hex[:24]}"
    text_parts: list[str] = []
    message_opened = False
    message_index = 0

    def _close_reasoning() -> Iterator[bytes]:
        nonlocal reasoning_opened
        if not reasoning_opened:
            return
        full_reasoning = "".join(reasoning_parts)
        summary = {"type": "summary_text", "text": full_reasoning}
        item = {"type": "reasoning", "id": reasoning_id, "status": "completed", "summary": [summary]}
        yield _event(
            "response.reasoning_summary_text.done",
            {"item_id": reasoning_id, "output_index": reasoning_index, "summary_index": 0, "text": full_reasoning},
        )
        yield _event("response.output_item.done", {"output_index": reasoning_index, "item": item})
        output_items.append(item)
        reasoning_opened = False

    def _emit_reasoning(delta: str) -> Iterator[bytes]:
        nonlocal reasoning_opened, reasoning_index
        if not reasoning_opened:
            reasoning_opened = True
            reasoning_index = len(output_items)
            yield _event(
                "response.output_item.added",
                {
                    "output_index": reasoning_index,
                    "item": {"type": "reasoning", "id": reasoning_id, "status": "in_progress", "summary": []},
                },
            )
        reasoning_parts.append(delta)
        yield _event(
            "response.reasoning_summary_text.delta",
            {"item_id": reasoning_id, "output_index": reasoning_index, "summary_index": 0, "delta": delta},
        )

    def _emit_text(delta: str) -> Iterator[bytes]:
        nonlocal message_opened, message_index
        if reasoning_opened:
            yield from _close_reasoning()
        if not message_opened:
            message_opened = True
            message_index = len(output_items)
            yield _event(
                "response.output_item.added",
                {
                    "output_index": message_index,
                    "item": {
                        "type": "message",
                        "id": message_id,
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
            )
            yield _event(
                "response.content_part.added",
                {
                    "item_id": message_id,
                    "output_index": message_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            )
        text_parts.append(delta)
        yield _event(
            "response.output_text.delta",
            {
                "item_id": message_id,
                "output_index": message_index,
                "content_index": 0,
                "delta": delta,
                "logprobs": [],
            },
        )

    yield _event("response.created", {"response": _snapshot("in_progress", [])})
    yield _event("response.in_progress", {"response": _snapshot("in_progress", [])})
    try:
        for item in chunks:
            if isinstance(item, StreamDelta):
                if item.kind == "thought":
                    if item.text:
                        yield from _emit_reasoning(item.text)
                    continue
                raw_delta = item.text
            else:
                raw_delta = str(item or "")
            if not raw_delta:
                continue
            visible = tool_filter.feed(raw_delta)
            if visible:
                yield from _emit_text(visible)
        tail, calls = tool_filter.finish()
        if tail:
            yield from _emit_text(tail)
        if reasoning_opened:
            yield from _close_reasoning()

        if message_opened:
            full_text = "".join(text_parts)
            part = {"type": "output_text", "text": full_text, "annotations": []}
            item = {
                "type": "message",
                "id": message_id,
                "status": "completed",
                "role": "assistant",
                "content": [part],
            }
            yield _event(
                "response.output_text.done",
                {"item_id": message_id, "output_index": message_index, "content_index": 0, "text": full_text, "logprobs": []},
            )
            yield _event(
                "response.content_part.done",
                {"item_id": message_id, "output_index": message_index, "content_index": 0, "part": part},
            )
            yield _event("response.output_item.done", {"output_index": message_index, "item": item})
            output_items.append(item)

        for call in calls:
            item = serialize_response_tool_call(call)
            out_index = len(output_items)
            if item["type"] == "custom_tool_call":
                in_progress = {**item, "input": "", "status": "in_progress"}
                yield _event("response.output_item.added", {"output_index": out_index, "item": in_progress})
                yield _event(
                    "response.custom_tool_call_input.delta",
                    {"item_id": item["id"], "output_index": out_index, "delta": item["input"]},
                )
                yield _event(
                    "response.custom_tool_call_input.done",
                    {"item_id": item["id"], "output_index": out_index, "input": item["input"]},
                )
            else:
                in_progress = {**item, "arguments": "", "status": "in_progress"}
                yield _event("response.output_item.added", {"output_index": out_index, "item": in_progress})
                yield _event(
                    "response.function_call_arguments.delta",
                    {"item_id": item["id"], "output_index": out_index, "delta": item["arguments"]},
                )
                yield _event(
                    "response.function_call_arguments.done",
                    {"item_id": item["id"], "output_index": out_index, "arguments": item["arguments"]},
                )
            yield _event("response.output_item.done", {"output_index": out_index, "item": item})
            output_items.append(item)

        prompt_tokens, completion_tokens = get_usage() if get_usage is not None else (0, 0)
        usage = build_usage_dict(prompt_tokens, completion_tokens)
        yield _event("response.completed", {"response": _snapshot("completed", output_items, usage=usage)})
    except ProviderError as exc:
        err = {"code": exc.error_code, "message": str(exc)}
        yield _event("response.failed", {"response": _snapshot("failed", output_items, error=err)})
    except Exception:
        err = {"code": "stream_error", "message": "Upstream stream failed unexpectedly."}
        yield _event("response.failed", {"response": _snapshot("failed", output_items, error=err)})
