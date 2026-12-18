"""OpenAI-compatible Pydantic v2 request and response schemas."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str
    text: str | None = None


class ChatMessageInput(BaseModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[ContentPart]

    def as_text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        parts = [part.text for part in self.content if part.type in {"text", "input_text"} and part.text]
        return "\n".join(parts)


class JsonSchemaSpec(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)
    name: str = "response"
    schema_: dict[str, Any] = Field(alias="schema")
    strict: bool | None = None


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: JsonSchemaSpec | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = Field(
        default=None,
        description="Model id (e.g. 'gpt-6.1-sol', 'codex/gpt-6.1-sol', 'agy/gemini-4-carbon-medium', or 'auto').",
        examples=["codex/gpt-6.1-sol"],
    )
    messages: list[ChatMessageInput] = Field(min_length=1)
    stream: bool = False
    response_format: ResponseFormat | None = None
    temperature: float | None = Field(default=None, description="Accepted for SDK compatibility; CLI controls sampling.")
    max_tokens: int | None = Field(default=None, description="Accepted for SDK compatibility.")


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: Literal["stop"] = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    provider: str
    choices: list[ChatChoice]
    usage: UsageInfo


class ImageGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    prompt: str = Field(min_length=1, description="Text description of the desired image.")
    model: str | None = Field(
        default=None,
        description="Model id (e.g. 'gpt-image-2', 'codex/gpt-6.1-sol', 'agy/gemini-4-carbon-medium').",
        examples=["gpt-image-2"],
    )
    n: int = Field(default=1, description="Number of images to generate. Currently only n=1 is supported.")
    size: str | None = Field(
        default="auto",
        description="Desired size as 'WxH' (e.g. '1024x1024') or 'auto'. Guides prompt aspect ratio; combined with resize_mode.",
    )
    response_format: Literal["b64_json", "url"] = Field(
        default="b64_json",
        description="Only 'b64_json' is supported (stateless server). Use /v1/images/raw for binary PNG.",
    )
    background: Literal["auto", "opaque", "transparent"] = "auto"
    resize_mode: Literal["none", "fit", "contain"] = Field(
        default="none",
        description="Post-processing when size is WxH: 'none' keeps native output, 'fit' center-crops, 'contain' pads.",
    )
    quality: str | None = Field(default="auto", description="Accepted for OpenAI SDK compatibility.")


class ImageDataItem(BaseModel):
    b64_json: str


class ImageGenerationResponse(BaseModel):
    created: int
    data: list[ImageDataItem]
    provider: str | None = None
    model: str | None = None
    size: str | None = None


class ModelObject(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str
    display_name: str
    qualified_id: str
    supports_image_input: bool = True


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelObject]
    providers: dict[str, dict[str, Any]]
