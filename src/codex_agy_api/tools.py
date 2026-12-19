"""Text-protocol tool calling helpers shared by Chat Completions, Responses API, and CLI providers."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

TOOL_CALLS_OPEN = "<tool_calls>"
TOOL_CALLS_CLOSE = "</tool_calls>"
_ALT_OPEN = "<function_calls>"
_ALT_CLOSE = "</function_calls>"
_OPEN_TAGS: tuple[str, ...] = (TOOL_CALLS_OPEN, _ALT_OPEN)
_TRAILING_FENCE_PATTERN = re.compile(r"\n?```[a-zA-Z0-9_-]*\s*$")
_INVOKE_PATTERN = re.compile(
    r'<invoke\s+name="([^"]+)"\s*>(.*?)</invoke>',
    re.DOTALL | re.IGNORECASE,
)
_PARAM_PATTERN = re.compile(
    r'<parameter\s+name="([^"]+)"\s*>(.*?)</parameter>',
    re.DOTALL | re.IGNORECASE,
)
_MAX_CUSTOM_GRAMMAR_CHARS = 6000

ToolKind = Literal["function", "custom"]
ToolChoice = Literal["auto", "none", "required"] | tuple[Literal["tool"], str]


@dataclass(frozen=True)
class ToolDefinition:
    """Normalized client-side tool definition."""

    name: str
    description: str = ""
    parameters: dict[str, Any] | None = None
    kind: ToolKind = "function"


@dataclass(frozen=True)
class ToolCallItem:
    """Normalized tool call emitted by the assistant or replayed from history."""

    call_id: str
    name: str
    arguments: str
    kind: ToolKind = "function"
    raw_input: str | None = None


def new_call_id() -> str:
    return f"call_{uuid4().hex[:24]}"


def serialize_arguments(value: Any) -> str:
    """将工具参数统一序列化为紧凑 JSON 字符串，保留合法 JSON 字符串不重复转义。"""
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else "{}"
    if value is None:
        return "{}"
    return json.dumps(value, ensure_ascii=False)


def normalize_tool_choice(raw: Any) -> ToolChoice:
    """将 Chat Completions 与 Responses API 的 `tool_choice` 归一化为内部表示。"""
    if raw is None:
        return "auto"
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in {"none", "required", "auto"}:
            return lowered  # type: ignore[return-value]
        if lowered == "any":
            return "required"
        return "auto"
    if isinstance(raw, dict):
        choice_type = str(raw.get("type") or "").strip().lower()
        if choice_type == "none":
            return "none"
        if choice_type in {"required", "any"}:
            return "required"
        fn = raw.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
            return ("tool", fn["name"].strip())
        if isinstance(raw.get("name"), str) and raw["name"].strip():
            return ("tool", raw["name"].strip())
    return "auto"


def normalize_chat_tools(raw_tools: list[dict[str, Any]] | None) -> tuple[ToolDefinition, ...]:
    """解析 Chat Completions 风格的 `tools` 列表。"""
    if not raw_tools:
        return ()
    result: list[ToolDefinition] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        tool_type = str(item.get("type") or "function").strip().lower()
        if tool_type == "function":
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
            result.append(
                ToolDefinition(
                    name=name,
                    description=str(fn.get("description") or "").strip(),
                    parameters=params,
                    kind="function",
                )
            )
    return tuple(result)


def normalize_responses_tools(raw_tools: list[dict[str, Any]] | None) -> tuple[ToolDefinition, ...]:
    """解析 Responses API 风格的 `tools` 列表（同时支持 `function` 与 `custom` 自由文本工具）。"""
    if not raw_tools:
        return ()
    result: list[ToolDefinition] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        tool_type = str(item.get("type") or "").strip().lower()
        if tool_type == "function":
            params = item.get("parameters") if isinstance(item.get("parameters"), dict) else {}
            result.append(
                ToolDefinition(
                    name=name,
                    description=str(item.get("description") or "").strip(),
                    parameters=params,
                    kind="function",
                )
            )
        elif tool_type == "custom":
            fmt = item.get("format") if isinstance(item.get("format"), dict) else {}
            desc_parts = [
                str(item.get("description") or "").strip(),
                "This tool accepts free-form text rather than JSON: place the complete raw text in `arguments.input`.",
            ]
            if fmt.get("type") == "grammar" and fmt.get("definition"):
                syntax = str(fmt.get("syntax") or "lark")
                definition = str(fmt["definition"])[:_MAX_CUSTOM_GRAMMAR_CHARS]
                desc_parts.append(f"The text must conform to this {syntax} grammar:\n{definition}")
            result.append(
                ToolDefinition(
                    name=name,
                    description="\n".join(part for part in desc_parts if part),
                    parameters={
                        "type": "object",
                        "properties": {"input": {"type": "string"}},
                        "required": ["input"],
                    },
                    kind="custom",
                )
            )
    return tuple(result)


def tools_are_active(tools: tuple[ToolDefinition, ...], tool_choice: Any) -> bool:
    return bool(tools) and normalize_tool_choice(tool_choice) != "none"


def render_tool_instructions(
    tools: tuple[ToolDefinition, ...],
    tool_choice: Any = "auto",
    *,
    parallel_tool_calls: bool = True,
) -> str:
    """生成注入 system prompt 的 `<tool_calls>` 文本协议说明。"""
    choice = normalize_tool_choice(tool_choice)
    lines = [
        "# External Tools",
        "You may call the client-side tools listed below. You cannot execute them directly; "
        "the client executes them and returns the outputs.",
        "Do NOT invoke any built-in local CLI tools or filesystem/shell tools.",
        f"To invoke one or more tools, end your reply with a `{TOOL_CALLS_OPEN}` block containing a JSON array:",
        TOOL_CALLS_OPEN,
        '[{"name": "tool_name", "arguments": {"param": "value"}}]',
        TOOL_CALLS_CLOSE,
        "Rules:",
        f"- Write nothing after `{TOOL_CALLS_CLOSE}`. A brief sentence before the block is allowed.",
        '- "arguments" must be a JSON object matching the tool schema. Use strict JSON with double quotes.',
        "- Put multiple independent calls in the same array, then stop and wait for `<tool_result>` blocks.",
        "- Never fabricate tool results and never wrap the block in Markdown code fences.",
        f"- When no tool is needed, answer directly without a `{TOOL_CALLS_OPEN}` block.",
    ]
    if not parallel_tool_calls:
        lines.append("- Call at most one tool per reply.")
    if choice == "required":
        lines.append("- In this reply you MUST call at least one tool.")
    elif isinstance(choice, tuple):
        lines.append(f'- In this reply you MUST call the tool "{choice[1]}".')
    lines.append("")
    lines.append("Available tools (JSON Schema for arguments):")
    for tool in tools:
        spec = {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters or {"type": "object", "properties": {}},
        }
        lines.append(json.dumps(spec, ensure_ascii=False))
    return "\n".join(lines)


def format_tool_calls_block(calls: tuple[ToolCallItem, ...]) -> str:
    """将历史 assistant 工具调用序列化回 `<tool_calls>` 块，供多轮回放。"""
    entries: list[dict[str, Any]] = []
    for call in calls:
        if call.kind == "custom" and call.raw_input is not None:
            parsed_args: Any = {"input": call.raw_input}
        else:
            try:
                parsed_args = json.loads(call.arguments)
            except (ValueError, TypeError):
                parsed_args = call.arguments
        entries.append({"name": call.name, "arguments": parsed_args})
    return f"{TOOL_CALLS_OPEN}\n{json.dumps(entries, ensure_ascii=False)}\n{TOOL_CALLS_CLOSE}"


def format_tool_result_block(*, name: str | None, call_id: str | None, content: str) -> str:
    attrs: list[str] = []
    if name:
        attrs.append(f'name="{name}"')
    if call_id:
        attrs.append(f'call_id="{call_id}"')
    attr_str = (" " + " ".join(attrs)) if attrs else ""
    return f"<tool_result{attr_str}>\n{content}\n</tool_result>"


def _strip_optional_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_json_calls(raw: str) -> list[dict[str, Any]]:
    cleaned = _strip_optional_fences(raw)
    if not cleaned:
        return []
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return []
    if isinstance(parsed, dict):
        items: list[Any] = [parsed]
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []
    calls: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        calls.append({"name": name.strip(), "arguments": item.get("arguments", {})})
    return calls


def _extract_xml_invokes(raw: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for match in _INVOKE_PATTERN.finditer(raw):
        name = match.group(1).strip()
        if not name:
            continue
        args: dict[str, Any] = {}
        for param in _PARAM_PATTERN.finditer(match.group(2)):
            key = param.group(1).strip()
            val_raw = param.group(2).strip()
            try:
                args[key] = json.loads(val_raw)
            except ValueError:
                args[key] = val_raw
        calls.append({"name": name, "arguments": args})
    return calls


def find_tool_calls_end(text: str) -> int | None:
    """返回首个合法闭合 `</tool_calls>`（或 `</function_calls>`）之后的下标；未闭合返回 `None`。

    逐个扫描闭合标签并校验内部 JSON，避免工具参数字符串里的字面量 `</tool_calls>` 误触发截断。
    """
    start = text.find(TOOL_CALLS_OPEN)
    if start >= 0:
        search_from = start + len(TOOL_CALLS_OPEN)
        while True:
            end = text.find(TOOL_CALLS_CLOSE, search_from)
            if end < 0:
                break
            if _extract_json_calls(text[start + len(TOOL_CALLS_OPEN) : end]):
                return end + len(TOOL_CALLS_CLOSE)
            search_from = end + len(TOOL_CALLS_CLOSE)

    alt_start = text.find(_ALT_OPEN)
    if alt_start >= 0:
        search_from = alt_start + len(_ALT_OPEN)
        while True:
            end = text.find(_ALT_CLOSE, search_from)
            if end < 0:
                break
            if _extract_xml_invokes(text[alt_start : end + len(_ALT_CLOSE)]):
                return end + len(_ALT_CLOSE)
            search_from = end + len(_ALT_CLOSE)
    return None


def _build_tool_call_items(
    raw_calls: list[dict[str, Any]],
    custom_tool_names: frozenset[str],
) -> tuple[ToolCallItem, ...]:
    items: list[ToolCallItem] = []
    for raw in raw_calls:
        name = str(raw["name"])
        raw_args = raw.get("arguments", {})
        if name in custom_tool_names:
            if isinstance(raw_args, dict) and isinstance(raw_args.get("input"), str):
                raw_input = raw_args["input"]
            elif isinstance(raw_args, str):
                raw_input = raw_args
            else:
                raw_input = json.dumps(raw_args, ensure_ascii=False)
            items.append(
                ToolCallItem(
                    call_id=new_call_id(),
                    name=name,
                    arguments=json.dumps({"input": raw_input}, ensure_ascii=False),
                    kind="custom",
                    raw_input=raw_input,
                )
            )
        else:
            items.append(
                ToolCallItem(
                    call_id=new_call_id(),
                    name=name,
                    arguments=serialize_arguments(raw_args),
                    kind="function",
                )
            )
    return tuple(items)


def parse_tool_calls(
    text: str,
    *,
    custom_tool_names: frozenset[str] = frozenset(),
) -> tuple[str, tuple[ToolCallItem, ...]]:
    """将模型回复拆分为 `(前置正文, 解析后的工具调用元组)`；无合法块时原样返回。"""
    if not text:
        return text, ()
    start = text.find(TOOL_CALLS_OPEN)
    if start < 0:
        alt_start = text.find(_ALT_OPEN)
        if alt_start < 0:
            return text, ()
        end_rel = find_tool_calls_end(text[alt_start:])
        segment = text[alt_start : alt_start + end_rel] if end_rel is not None else text[alt_start:]
        raw_calls = _extract_xml_invokes(segment)
        if not raw_calls:
            return text, ()
        prefix = _TRAILING_FENCE_PATTERN.sub("", text[:alt_start]).rstrip()
        return prefix, _build_tool_call_items(raw_calls, custom_tool_names)

    body = text[start + len(TOOL_CALLS_OPEN) :]
    raw_calls: list[dict[str, Any]] = []
    search_from = 0
    while True:
        end = body.find(TOOL_CALLS_CLOSE, search_from)
        if end < 0:
            break
        raw_calls = _extract_json_calls(body[:end])
        if raw_calls:
            break
        search_from = end + len(TOOL_CALLS_CLOSE)
    if not raw_calls and TOOL_CALLS_CLOSE not in body:
        raw_calls = _extract_json_calls(body)
    if not raw_calls:
        return text, ()
    prefix = _TRAILING_FENCE_PATTERN.sub("", text[:start]).rstrip()
    return prefix, _build_tool_call_items(raw_calls, custom_tool_names)


def strip_markdown_json_fence(text: str) -> str:
    """去除结构化 JSON 输出外层偶发的 Markdown 代码块围栏。"""
    return _strip_optional_fences(text)


class ToolCallStreamFilter:
    """流式输出门控：正常正文直出，遇到可能是 `<tool_calls>` 开头的前缀时暂存，避免泄漏原始标签。"""

    def __init__(self, *, enabled: bool, custom_tool_names: frozenset[str] = frozenset()) -> None:
        self.enabled = enabled
        self.custom_tool_names = custom_tool_names
        self._pending = ""
        self._captured: str | None = None

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if not self.enabled:
            return chunk
        if self._captured is not None:
            self._captured += chunk
            return ""
        self._pending += chunk
        hits = [idx for idx in (self._pending.find(tag) for tag in _OPEN_TAGS) if idx >= 0]
        if hits:
            cut = min(hits)
            emit = self._pending[:cut]
            self._captured = self._pending[cut:]
            self._pending = ""
            return emit
        longest = max(len(tag) for tag in _OPEN_TAGS)
        hold = 0
        for size in range(min(len(self._pending), longest - 1), 0, -1):
            suffix = self._pending[-size:]
            if any(tag.startswith(suffix) for tag in _OPEN_TAGS):
                hold = size
                break
        if hold == 0:
            emit = self._pending
            self._pending = ""
            return emit
        emit = self._pending[:-hold]
        self._pending = self._pending[-hold:]
        return emit

    def finish(self) -> tuple[str, tuple[ToolCallItem, ...]]:
        if not self.enabled:
            return "", ()
        if self._captured is None:
            tail = self._pending
            self._pending = ""
            return tail, ()
        captured = self._captured
        self._captured = None
        prefix, calls = parse_tool_calls(captured, custom_tool_names=self.custom_tool_names)
        if calls:
            return prefix, calls
        return captured, ()
