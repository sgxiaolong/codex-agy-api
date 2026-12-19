"""Shared dataclasses and prompt helpers for CLI-backed providers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from codex_agy_api.errors import BadRequestError
from codex_agy_api.imaging import BackgroundMode, ResizeMode
from codex_agy_api.media import ImageAttachment
from codex_agy_api.tools import (
    ToolCallItem,
    ToolDefinition,
    format_tool_calls_block,
    format_tool_result_block,
    render_tool_instructions,
    tools_are_active,
)

ResponseMode = Literal["text", "json_object", "json_schema"]
FinishReason = Literal["stop", "tool_calls"]
StreamDeltaKind = Literal["text", "thought"]


@dataclass(frozen=True)
class StreamDelta:
    """Single incremental text or thought chunk emitted by a streaming provider."""

    kind: StreamDeltaKind
    text: str


@dataclass(frozen=True)
class ModelEntry:
    model_id: str
    display_name: str
    provider: str
    supports_image_input: bool = True


@dataclass(frozen=True)
class CatalogResult:
    models: list[ModelEntry]
    source: Literal["live", "cache", "fallback"]
    stale: bool = False
    error: str | None = None
    updated_at: float | None = None


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCallItem, ...] = ()
    images: tuple[ImageAttachment, ...] = ()


@dataclass(frozen=True)
class ChatRequest:
    messages: tuple[ChatMessage, ...]
    model: str
    response_mode: ResponseMode = "text"
    json_schema: dict[str, Any] | None = None
    tools: tuple[ToolDefinition, ...] = ()
    tool_choice: Any = "auto"
    parallel_tool_calls: bool = True
    reasoning_effort: str | None = None

    @property
    def custom_tool_names(self) -> frozenset[str]:
        return frozenset(tool.name for tool in self.tools if tool.kind == "custom")

    @property
    def has_active_tools(self) -> bool:
        return tools_are_active(self.tools, self.tool_choice)


@dataclass(frozen=True)
class ChatResult:
    content: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempts: list[dict[str, Any]] = field(default_factory=list)
    profile: str | None = None
    tool_calls: tuple[ToolCallItem, ...] = ()
    finish_reason: FinishReason = "stop"
    reasoning: str = ""


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    model: str
    source_paths: tuple[Path, ...] = ()
    expected_size: tuple[int, int] | None = None
    resize_mode: ResizeMode = "none"
    background: BackgroundMode = "auto"


@dataclass(frozen=True)
class ImageResult:
    png_bytes: bytes
    provider: str
    model: str
    size: tuple[int, int]
    raw_size: tuple[int, int]
    attempts: list[dict[str, Any]] = field(default_factory=list)
    profile: str | None = None


@dataclass(frozen=True)
class PreparedConversation:
    """Conversation normalized for CLI/ACP execution with optional history pruning and image blocks."""

    system_instruction: str
    user_prompt: str
    acp_blocks: list[dict[str, Any]]
    images: tuple[ImageAttachment, ...]
    omitted_messages: int = 0


def _estimate_message_chars(message: ChatMessage) -> int:
    total = len(message.content) + 40
    for call in message.tool_calls:
        total += len(call.name) + len(call.arguments) + 40
    total += len(message.images) * 64
    return total


def _clip_tool_message(message: ChatMessage, limit: int) -> ChatMessage:
    if message.role.strip().lower() != "tool" or len(message.content) <= limit:
        return message
    half = max(100, limit // 2)
    omitted = len(message.content) - 2 * half
    clipped = (
        f"{message.content[:half]}\n"
        f"[... {omitted} characters of this earlier tool output omitted ...]\n"
        f"{message.content[-half:]}"
    )
    return ChatMessage(
        role=message.role,
        content=clipped,
        name=message.name,
        tool_call_id=message.tool_call_id,
        tool_calls=message.tool_calls,
        images=message.images,
    )


def _fit_history_messages(
    history: list[ChatMessage],
    current: list[ChatMessage],
    *,
    system_chars: int,
    max_prompt_chars: int,
    history_tool_result_chars: int,
) -> tuple[list[ChatMessage], int]:
    """保留最新一轮完整；超预算时先截短旧 tool 输出，再从最早历史开始丢弃。"""
    if max_prompt_chars <= 0 or not history:
        return history, 0
    budget = max_prompt_chars - system_chars - sum(_estimate_message_chars(msg) for msg in current)
    if sum(_estimate_message_chars(msg) for msg in history) <= budget:
        return history, 0
    clipped = [_clip_tool_message(msg, history_tool_result_chars) for msg in history]
    sizes = [_estimate_message_chars(msg) for msg in clipped]
    total = sum(sizes)
    drop = 0
    while drop < len(clipped) and total > budget:
        total -= sizes[drop]
        drop += 1
    return clipped[drop:], drop


def prepare_conversation(
    messages: tuple[ChatMessage, ...],
    *,
    max_prompt_chars: int = 0,
    history_tool_result_chars: int = 4000,
    max_images: int = 200,
    extra_system_chars: int = 0,
) -> PreparedConversation:
    """将多轮消息（含图片与工具调用）整理为系统指令、纯文本提示词与 ACP 内容块，并执行长对话裁剪。"""
    system_parts: list[str] = []
    non_system: list[ChatMessage] = []
    for message in messages:
        role = message.role.strip().lower()
        text = message.content.strip()
        if role in {"system", "developer"}:
            if text:
                system_parts.append(text)
            continue
        if role == "tool" or text or message.tool_calls or message.images:
            non_system.append(message)

    system_instruction = "\n\n".join(system_parts)

    split_index = len(non_system)
    while split_index > 0 and non_system[split_index - 1].role.strip().lower() != "assistant":
        split_index -= 1
    history = non_system[:split_index]
    current = non_system[split_index:]

    history, omitted_messages = _fit_history_messages(
        history,
        current,
        system_chars=len(system_instruction) + max(0, extra_system_chars),
        max_prompt_chars=max_prompt_chars,
        history_tool_result_chars=history_tool_result_chars,
    )

    current_images = sum(len(msg.images) for msg in current)
    if current_images > max_images:
        raise BadRequestError(
            f"too many images in the latest message: {current_images} (maximum allowed is {max_images})",
            param="messages",
            code="too_many_images",
        )
    total_images = sum(len(msg.images) for msg in history) + current_images
    skip_images = max(0, total_images - max_images)

    acp_blocks: list[dict[str, Any]] = []
    text_chunks: list[str] = []
    kept_images: list[ImageAttachment] = []

    def _append_text(value: str) -> None:
        if not value:
            return
        text_chunks.append(value)
        if acp_blocks and acp_blocks[-1].get("type") == "text":
            acp_blocks[-1]["text"] += value
        else:
            acp_blocks.append({"type": "text", "text": value})

    def _append_image(image: ImageAttachment) -> None:
        nonlocal skip_images
        if skip_images > 0:
            skip_images -= 1
            _append_text(f"\n[an earlier image was omitted: max {max_images} images per request]\n")
            return
        kept_images.append(image)
        text_chunks.append(f"\n[image {len(kept_images)}: {image.mime_type}]\n")
        acp_blocks.append({"type": "image", "mimeType": image.mime_type, "data": image.data_b64})

    ordered = [*history, *current]
    single_plain_user = (
        omitted_messages == 0
        and len(ordered) == 1
        and ordered[0].role.strip().lower() == "user"
    )
    if omitted_messages > 0:
        _append_text(
            f"[{omitted_messages} earlier message(s) were omitted by the gateway to stay within the prompt limit]\n\n"
        )

    for idx, message in enumerate(ordered):
        if idx > 0:
            _append_text("\n\n")
        role = message.role.strip().lower()
        text = message.content.strip()
        if role == "tool":
            _append_text(
                format_tool_result_block(
                    name=message.name,
                    call_id=message.tool_call_id,
                    content=text,
                )
            )
            for img in message.images:
                _append_image(img)
        elif role == "assistant":
            sections: list[str] = []
            if text:
                sections.append(text)
            if message.tool_calls:
                sections.append(format_tool_calls_block(message.tool_calls))
            body = "\n".join(sections)
            _append_text(f"Assistant:\n{body}" if body else "Assistant:")
            for img in message.images:
                _append_image(img)
        else:
            if not single_plain_user:
                _append_text("User:\n")
            if text:
                _append_text(text)
            for img in message.images:
                _append_image(img)

    if not any(block.get("type") == "text" and str(block.get("text") or "").strip() for block in acp_blocks):
        _append_text("(see the attached image)")

    user_prompt = "".join(text_chunks).strip()
    return PreparedConversation(
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        acp_blocks=acp_blocks,
        images=tuple(kept_images),
        omitted_messages=omitted_messages,
    )


def format_conversation(messages: tuple[ChatMessage, ...]) -> tuple[str, str]:
    """将 OpenAI 多轮消息（含历史工具调用与结果）拆分为 `(system_instruction, user_prompt)`。"""
    prepared = prepare_conversation(messages, max_prompt_chars=0, max_images=10000)
    return prepared.system_instruction, prepared.user_prompt


def append_tool_instructions(system_instruction: str, request: ChatRequest) -> str:
    """在启用外部工具时将 `<tool_calls>` 文本协议说明追加到系统指令中。"""
    if not request.has_active_tools:
        return system_instruction
    guide = render_tool_instructions(
        request.tools,
        request.tool_choice,
        parallel_tool_calls=request.parallel_tool_calls,
    )
    return f"{system_instruction}\n\n{guide}".strip() if system_instruction else guide
