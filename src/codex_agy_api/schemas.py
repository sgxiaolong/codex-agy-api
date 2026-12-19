"""OpenAI-compatible Pydantic v2 request and response schemas."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str
    text: str | None = None


class ChatMessageInput(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[ContentPart] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    def as_text(self) -> str:
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts = [part.text for part in self.content if part.type in {"text", "input_text", "output_text"} and part.text]
        return "\n".join(parts)


class JsonSchemaSpec(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)
    name: str = "response"
    schema_: dict[str, Any] = Field(alias="schema")
    strict: bool | None = None


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: JsonSchemaSpec | None = None


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = Field(
        default=None,
        description="Model id (e.g. 'gpt-6.1-sol', 'codex/gpt-6.1-sol', 'agy/gemini-4-carbon-medium', or 'auto').",
        examples=["codex/gpt-6.1-sol"],
    )
    messages: list[ChatMessageInput] = Field(min_length=1)
    stream: bool = False
    stream_options: StreamOptions | None = Field(
        default=None,
        description="Optional streaming options; set `include_usage: true` to emit a final usage chunk before `[DONE]`.",
    )
    response_format: ResponseFormat | None = None
    tools: list[dict[str, Any]] | None = Field(default=None, description="Optional client-side function tool schemas.")
    tool_choice: Any = Field(default=None, description="'auto', 'none', 'required', or {'type':'function','function':{'name':...}}.")
    parallel_tool_calls: bool = True
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] | None = None
    temperature: float | None = Field(default=None, description="Accepted for SDK compatibility; CLI controls sampling.")
    max_tokens: int | None = Field(default=None, description="Accepted for SDK compatibility.")


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: Literal["stop", "tool_calls"] = "stop"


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


class ResponseCreateRequest(BaseModel):
    """OpenAI Responses API (`POST /{channel}/v1/responses`) request envelope."""

    model_config = ConfigDict(extra="allow")
    model: str | None = Field(
        default=None,
        description="Model id (e.g. 'agy/gemini-4-carbon-medium', 'codex/gpt-6.1-sol', or 'auto').",
    )
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = "auto"
    parallel_tool_calls: bool = True
    text: dict[str, Any] | None = None
    reasoning: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    store: bool = False


class AnthropicMessageRequest(BaseModel):
    """Anthropic Messages API (`POST /{channel}/v1/messages`) request envelope."""

    model_config = ConfigDict(extra="allow")
    model: str | None = None
    messages: list[dict[str, Any]] = Field(min_length=1)
    system: str | list[dict[str, Any]] | None = None
    max_tokens: int | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    thinking: dict[str, Any] | None = None


class AnthropicCountTokensRequest(BaseModel):
    """Anthropic token estimation (`POST /{channel}/v1/messages/count_tokens`) request envelope."""

    model_config = ConfigDict(extra="allow")
    model: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    system: str | list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None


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
        description="Only 'b64_json' is supported (stateless server). Use /{channel}/v1/images/raw for binary PNG.",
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


class CodexProfileCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(
        min_length=1,
        max_length=64,
        description="Profile name (letters, digits, '.', '_', '-'; normalized to lowercase).",
        examples=["work"],
    )
    activate: bool = Field(
        default=False,
        description="Whether to immediately switch the active Codex profile to this newly created profile.",
    )


class CodexProfileItem(BaseModel):
    name: str
    active: bool
    created_at: str
    codex_home: str
    login_command: str
    logged_in: bool | None = None
    login_status: str | None = None
    cooldown_seconds: float = 0.0


class CodexProfileListResponse(BaseModel):
    active_profile: str | None = None
    profiles_dir: str
    profiles: list[CodexProfileItem]


class CodexProfileDeactivateResponse(BaseModel):
    active_profile: str | None = None


class CodexProfileDeleteResponse(BaseModel):
    deleted: str
    active_profile: str | None = None


class AgyProfileCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(
        min_length=1,
        max_length=64,
        description="Profile name (letters, digits, '.', '_', '-'; normalized to lowercase).",
        examples=["team-a"],
    )
    activate: bool = Field(
        default=False,
        description="Whether to immediately switch the active AGY profile to this newly created profile.",
    )
    proxy_url: str = Field(
        default="",
        max_length=512,
        description="Optional standard proxy URL (http, https, socks5, or socks5h). Stored in 0600 state and always masked in responses.",
    )


class AgyProfileProxyUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proxy_url: str = Field(
        default="",
        max_length=512,
        description="Standard proxy URL (http, https, socks5, or socks5h); pass empty string to clear and use direct connection.",
    )


class AgyProfileItem(BaseModel):
    name: str
    active: bool
    created_at: str
    home_dir: str
    proxy: str = ""
    has_proxy: bool = False
    login_command: str
    cooldown_seconds: float = 0.0
    cooldown_groups: dict[str, float] = Field(default_factory=dict)
    acp_running: bool = False
    usage: dict[str, Any] | None = None


class AgyProfileListResponse(BaseModel):
    supported: bool
    enabled: bool
    active_profile: str | None = None
    profiles_dir: str | None = None
    profiles: list[AgyProfileItem]


class AgyProfileDeactivateResponse(BaseModel):
    active_profile: str | None = None


class AgyProfileDeleteResponse(BaseModel):
    deleted: str
    active_profile: str | None = None
