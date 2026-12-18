"""Shared dataclasses and prompt helpers for CLI-backed providers."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from codex_agy_api.imaging import BackgroundMode, ResizeMode

ResponseMode = Literal["text", "json_object", "json_schema"]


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


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class ChatRequest:
    messages: tuple[ChatMessage, ...]
    model: str
    response_mode: ResponseMode = "text"
    json_schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class ChatResult:
    content: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempts: list[dict[str, Any]] = field(default_factory=list)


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


def format_conversation(messages: tuple[ChatMessage, ...]) -> tuple[str, str]:
    """将 OpenAI 多轮消息拆分为 `(system_instruction, user_prompt)`。"""
    system_parts: list[str] = []
    dialogue_parts: list[str] = []
    for message in messages:
        role = message.role.strip().lower()
        text = message.content.strip()
        if not text:
            continue
        if role in {"system", "developer"}:
            system_parts.append(text)
        elif role == "assistant":
            dialogue_parts.append(f"Assistant:\n{text}")
        else:
            dialogue_parts.append(f"User:\n{text}")

    system_instruction = "\n\n".join(system_parts)
    if len(dialogue_parts) == 1 and dialogue_parts[0].startswith("User:\n"):
        user_prompt = dialogue_parts[0][len("User:\n") :]
    else:
        user_prompt = "\n\n".join(dialogue_parts)
    return system_instruction, user_prompt
