"""Google Antigravity CLI (`agy`) provider for chat, JSON Schema, image generation, and models."""
from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator
from uuid import uuid4

from jsonschema import Draft202012Validator
from PIL import Image, UnidentifiedImageError

from codex_agy_api.agy_profiles import build_agy_env
from codex_agy_api.config import AgyTransport, VALID_AGY_TRANSPORTS
from codex_agy_api.errors import (
    AUTH_MARKERS,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderTimeoutError,
    ProviderTransientError,
    ProviderVerificationRequiredError,
    detect_agy_soft_error,
    is_auth_message,
    is_config_message,
    is_quota_message,
    is_transient_message,
    parse_agy_error,
    parse_reset_cooldown_seconds,
)
from codex_agy_api.imaging import finalize_image, orientation_label, resolve_closest_aspect_ratio
from codex_agy_api.process import (
    find_agy_executable,
    kill_process_tree,
    register_process,
    unregister_process,
    wait_safely,
)
from codex_agy_api.providers.agy_acp import AcpTransportError, AcpUsage, AgyAcpClient
from codex_agy_api.providers.base import (
    CatalogResult,
    ChatRequest,
    ChatResult,
    ImageRequest,
    ImageResult,
    ModelEntry,
    StreamDelta,
    append_tool_instructions,
    format_conversation,
    prepare_conversation,
)
from codex_agy_api.tools import find_tool_calls_end, strip_markdown_json_fence

logger = logging.getLogger(__name__)

_AUTH_SUCCESS_MARKERS: tuple[str, ...] = (
    "silent auth succeeded",
    "authenticated successfully",
    "oauth: authenticated successfully",
)
_TERMINAL_MARKERS: tuple[str, ...] = (
    "neither planmodel nor requestedmodel specified",
    "failed to construct executor",
    "failed to get model config",
    "agent execution terminated",
    "run ended with error and no response",
)
_CATALOG_TTL_SECONDS = 600.0
_CATALOG_RETRY_SECONDS = 30.0
_CATALOG_TIMEOUT_SECONDS = 20.0
_USAGE_TIMEOUT_SECONDS = 45.0
_GENERIC_JSON_OBJECT_SCHEMA: dict[str, Any] = {"type": "object", "additionalProperties": True}


def parse_agy_envelope(stdout: str) -> dict[str, Any] | None:
    """解析 agy headless JSON 信封，跳过前缀 `warning:` 行。"""
    payload = stdout.strip()
    while payload.startswith("warning: ") and "\n" in payload:
        payload = payload.split("\n", 1)[1].lstrip()
    try:
        result = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, dict) else None


def _is_complete_envelope(envelope: dict[str, Any]) -> bool:
    return (
        envelope.get("status") == "SUCCESS"
        and not envelope.get("error")
        and not envelope.get("finished_reason")
    )


def _has_print_timeout(diagnostic: str) -> bool:
    lowered = diagnostic.lower()
    return "[agy] print timeout after " in lowered or "print mode: print timeout after " in lowered


def _has_quota_signal(text: str) -> bool:
    structured = parse_agy_error(text) or {}
    return str(structured.get("status_code")) == "429" or is_quota_message(text)


_SCAN_TAIL_CHARS = 512


def _is_final_auth_failure(text: str) -> bool:
    if not is_auth_message(text):
        return False
    lowered = text.lower()
    last_failure = max((lowered.rfind(marker) for marker in AUTH_MARKERS), default=-1)
    last_success = max((lowered.rfind(marker) for marker in _AUTH_SUCCESS_MARKERS), default=-1)
    # agy 启动期可能先打印短暂未登录再静默从钥匙串恢复，仅当最后一次鉴权事件仍失败时判定未登录。
    return last_failure >= 0 and last_failure > last_success


def _terminal_excerpt(text: str, radius: int = 500) -> str:
    cleaned = text.strip()
    lowered = cleaned.lower()
    offset = max((lowered.rfind(marker) for marker in _TERMINAL_MARKERS), default=-1)
    if offset < 0:
        return cleaned[-radius:]
    return cleaned[max(0, offset - 120) : offset + radius].strip()


def _is_valid_image_file(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        with Image.open(path) as image:
            image.load()
        return True
    except (FileNotFoundError, OSError, UnidentifiedImageError):
        return False


class AgyProvider:
    """Official Google Antigravity CLI (`agy`) adapter."""

    name = "agy"

    def __init__(
        self,
        *,
        cli_path: str = "agy",
        profile_home: Path | None = None,
        proxy_url: str = "",
        usage_cache_ttl_seconds: float = 600.0,
        transport: AgyTransport = "acp",
        acp_recycle_sessions: int = 100,
        acp_toolless_agent: bool = True,
        max_prompt_chars: int = 150_000,
        history_tool_result_chars: int = 4_000,
        max_images: int = 200,
        max_continue: int = 3,
        model_aliases: dict[str, str] | None = None,
        on_session_closed: Callable[[str], None] | None = None,
        timeout_seconds: float = 300.0,
        fallback_models: tuple[str, ...] = (
            "gemini-4-carbon-medium",
            "gemini-4-neon-high",
            "claude-sonnet-5-5-medium",
        ),
        log_file_factory: Callable[[], Path] | None = None,
        on_log_finished: Callable[[Path], None] | None = None,
    ) -> None:
        normalized_transport = str(transport).strip().lower()
        if normalized_transport not in VALID_AGY_TRANSPORTS:
            raise ValueError(
                f"Unsupported AGY transport '{transport}'; expected one of: {', '.join(sorted(VALID_AGY_TRANSPORTS))}"
            )
        self.cli_path = cli_path
        self.profile_home = profile_home.expanduser() if profile_home is not None else None
        self.proxy_url = proxy_url.strip()
        self.usage_cache_ttl_seconds = max(0.0, float(usage_cache_ttl_seconds))
        self.transport: AgyTransport = normalized_transport  # type: ignore[assignment]
        self.max_prompt_chars = max(0, int(max_prompt_chars))
        self.history_tool_result_chars = max(200, int(history_tool_result_chars))
        self.max_images = max(0, int(max_images))
        self.max_continue = max(0, int(max_continue))
        self.model_aliases = dict(model_aliases or {})
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.fallback_models = fallback_models
        self.log_file_factory = log_file_factory
        self.on_log_finished = on_log_finished

        # 延迟绑定当前模块的 subprocess.Popen，兼容测试对 `providers.agy.subprocess.Popen` 的替换。
        self._acp = AgyAcpClient(
            executable_resolver=self._resolve_executable,
            recycle_sessions=acp_recycle_sessions,
            toolless_agent=acp_toolless_agent,
            gemini_dir=(self.profile_home / ".gemini") if self.profile_home is not None else None,
            env_factory=self._build_env,
            popen_factory=lambda *args, **kwargs: subprocess.Popen(*args, **kwargs),
            on_session_closed=on_session_closed,
        )

        self._catalog_lock = threading.Lock()
        self._catalog_models: list[ModelEntry] = []
        self._catalog_updated = 0.0
        self._next_refresh_at = float("-inf")
        self._refresh_generation = 0
        self._catalog_error: str | None = None

        self._usage_lock = threading.Lock()
        self._usage_cache: dict[str, Any] | None = None
        self._usage_cached_at = float("-inf")

    def _build_env(self) -> dict[str, str]:
        return build_agy_env(profile_home=self.profile_home, proxy_url=self.proxy_url)

    def is_acp_running(self) -> bool:
        return self._acp.is_running()

    def active_acp_sessions(self) -> int:
        return self._acp.active_session_count()

    def prewarm(self) -> bool:
        """在 ACP 模式下预热长驻进程；headless 模式下为空操作。"""
        if self.transport != "acp":
            return False
        return self._acp.prewarm()

    def close(self) -> None:
        """关闭长驻 ACP 子进程树并释放临时目录。"""
        self._acp.close()

    def is_available(self) -> bool:
        return bool(find_agy_executable(self.cli_path))

    def _resolve_executable(self) -> str:
        executable = find_agy_executable(self.cli_path)
        if not executable:
            raise ProviderConfigurationError(
                f"Antigravity CLI (agy) executable not found: {self.cli_path}",
                provider=self.name,
            )
        return executable

    def _build_command(
        self,
        executable: str,
        *,
        prompt: str,
        log_file: Path,
        model: str,
        workspace_dirs: Iterable[Path] = (),
        json_schema: dict[str, Any] | None = None,
    ) -> list[str]:
        command = [
            executable,
            "--dangerously-skip-permissions",
            "--print-timeout",
            f"{int(max(1, self.timeout_seconds))}s",
            "--log-file",
            str(log_file),
            "--disable-slash-commands",
        ]
        if model:
            command.extend(["--model", model])
        seen: set[Path] = set()
        for directory in workspace_dirs:
            resolved = directory.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            command.extend(["--add-dir", str(resolved)])
        command.extend(["--output-format", "json"])
        if json_schema is not None:
            command.extend(["--json-schema", json.dumps(json_schema, ensure_ascii=False)])
        command.extend(["-p", prompt])
        return command

    @staticmethod
    def _read_log_delta(log_file: Path, offset: int) -> tuple[str, int]:
        try:
            with log_file.open("rb") as handle:
                handle.seek(offset)
                data = handle.read()
                return data.decode("utf-8", errors="ignore"), handle.tell()
        except FileNotFoundError:
            return "", offset

    def _classify_failure(self, returncode: int, primary_error: str, diagnostic: str = "") -> ProviderError:
        combined = f"{primary_error}\n{diagnostic}".strip()
        structured = parse_agy_error(combined) or {}
        if str(structured.get("status_code")) == "429" or is_quota_message(combined):
            excerpt = str(structured.get("message") or primary_error or _terminal_excerpt(diagnostic))
            return ProviderQuotaExceededError(
                f"AGY quota or rate limit exceeded: {excerpt[:500]}",
                provider=self.name,
                retry_after_seconds=parse_reset_cooldown_seconds(combined),
            )
        if any(token in combined.lower() for token in ("verification required", "verify your account", "not eligible for antigravity")):
            return ProviderVerificationRequiredError("AGY account verification required.", provider=self.name)
        if _is_final_auth_failure(combined):
            excerpt = str(structured.get("message") or primary_error or _terminal_excerpt(diagnostic))
            return ProviderAuthenticationError(
                f"AGY CLI is not authenticated: {excerpt[:500]}",
                provider=self.name,
            )
        # 优先使用 envelope.error / stderr 的主错误信息，避免被冗长的 Go 日志尾部淹没。
        message = str(structured.get("message") or primary_error or _terminal_excerpt(diagnostic) or f"rc={returncode}").strip()
        if is_config_message(message):
            return ProviderConfigurationError(f"AGY rejected request configuration: {message[:500]}", provider=self.name)
        if is_transient_message(message):
            return ProviderTransientError(f"AGY backend temporarily unavailable: {message[:500]}", provider=self.name)
        return ProviderError(f"AGY CLI failed (rc={returncode}): {message[:500]}", provider=self.name)

    def _run_headless(
        self,
        *,
        prompt: str,
        model: str,
        working_directory: Path,
        workspace_dirs: Iterable[Path] = (),
        json_schema: dict[str, Any] | None = None,
        completion_path: Path | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        executable = self._resolve_executable()
        log_file = (
            self.log_file_factory()
            if self.log_file_factory is not None
            else (working_directory / f"agy-{uuid4().hex[:8]}.log")
        )
        command = self._build_command(
            executable,
            prompt=prompt,
            log_file=log_file,
            model=model,
            workspace_dirs=workspace_dirs,
            json_schema=json_schema,
        )
        process = subprocess.Popen(
            command,
            cwd=working_directory,
            env=self._build_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="ignore",
            shell=False,
            bufsize=1,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        register_process(process)
        stderr_queue: queue.Queue[str] = queue.Queue()
        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        log_chunks: list[str] = []
        log_offset = 0
        scan_tail = ""
        early_completed = False

        def _check_chunk(text: str) -> None:
            nonlocal scan_tail
            if not text:
                return
            window = scan_tail + text
            # 仅实时拦截诊断流，使用滑动窗口防止限流标记被拆分在两次读取之间。
            if _has_quota_signal(window):
                raise self._classify_failure(int(process.returncode or 1), "".join(stderr_chunks + log_chunks))
            if len(window) > _SCAN_TAIL_CHARS:
                scan_tail = "x" + window[-_SCAN_TAIL_CHARS:]
            else:
                scan_tail = window

        def _read_stdout() -> None:
            assert process.stdout is not None
            stdout_chunks.extend(iter(process.stdout.readline, ""))

        def _read_stderr() -> None:
            assert process.stderr is not None
            for chunk in iter(process.stderr.readline, ""):
                stderr_queue.put(chunk)

        readers = (
            threading.Thread(target=_read_stdout, daemon=True),
            threading.Thread(target=_read_stderr, daemon=True),
        )
        deadline = time.monotonic() + self.timeout_seconds
        try:
            for reader in readers:
                reader.start()
            while process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProviderTimeoutError(
                        f"AGY CLI timed out after {self.timeout_seconds:.0f}s",
                        provider=self.name,
                    )
                if completion_path is not None and _is_valid_image_file(completion_path):
                    early_completed = True
                    break

                delta, log_offset = self._read_log_delta(log_file, log_offset)
                if delta:
                    log_chunks.append(delta)
                    _check_chunk(delta)

                try:
                    chunk = stderr_queue.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    continue
                stderr_chunks.append(chunk)
                _check_chunk(chunk)

            if not early_completed and completion_path is not None and process.returncode == 0:
                early_completed = _is_valid_image_file(completion_path)
        finally:
            kill_process_tree(process)
            wait_safely(process)
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            for reader in readers:
                reader.join(timeout=1.0)
            unregister_process(process)
            if self.on_log_finished is not None:
                try:
                    self.on_log_finished(log_file)
                except OSError:
                    pass

        while not stderr_queue.empty():
            stderr_chunks.append(stderr_queue.get_nowait())
        delta, _ = self._read_log_delta(log_file, log_offset)
        if delta:
            log_chunks.append(delta)

        stdout_text = "".join(stdout_chunks).strip()
        diagnostic = "\n".join(("".join(stderr_chunks), "".join(log_chunks))).strip()

        if is_quota_message(diagnostic) or _has_quota_signal(diagnostic):
            raise self._classify_failure(int(process.returncode or 1), "".join(stderr_chunks).strip(), diagnostic)
        if early_completed:
            return None, True
        if _has_print_timeout(diagnostic):
            raise ProviderTimeoutError("AGY CLI reached print timeout", provider=self.name)

        envelope = parse_agy_envelope(stdout_text)
        returncode = int(process.returncode if process.returncode is not None else -1)
        stderr_text = "".join(stderr_chunks).strip()
        if envelope is None:
            raise self._classify_failure(returncode, stderr_text or stdout_text, diagnostic)
        if envelope.get("finished_reason") == "print_timeout":
            raise ProviderTimeoutError("AGY CLI reached print timeout", provider=self.name)
        if returncode != 0 or not _is_complete_envelope(envelope):
            env_error = envelope.get("error")
            primary = (
                json.dumps(env_error, ensure_ascii=False)
                if isinstance(env_error, dict)
                else str(env_error or stderr_text or f"status={envelope.get('status')}").strip()
            )
            raise self._classify_failure(returncode, primary, diagnostic)
        return envelope, False

    def _build_acp_prompts(self, request: ChatRequest) -> tuple[str, str, list[dict[str, Any]]]:
        tool_guide = append_tool_instructions("", request)
        prepared = prepare_conversation(
            request.messages,
            max_prompt_chars=self.max_prompt_chars,
            history_tool_result_chars=self.history_tool_result_chars,
            max_images=self.max_images,
            extra_system_chars=len(tool_guide),
        )
        system_instruction = append_tool_instructions(prepared.system_instruction, request)
        if request.response_mode == "json_schema" and request.json_schema is not None:
            schema_json = json.dumps(request.json_schema, ensure_ascii=False)
            extra = (
                "Respond with a single valid JSON object matching this JSON Schema exactly. "
                "Do not wrap the JSON in Markdown code fences or add explanatory text.\n"
                f"Required JSON Schema:\n{schema_json}"
            )
            system_instruction = f"{system_instruction}\n\n{extra}".strip() if system_instruction else extra
        elif request.response_mode == "json_object":
            extra = (
                "Respond with a single valid JSON object. "
                "Do not wrap the JSON in Markdown code fences or add explanatory text."
            )
            system_instruction = f"{system_instruction}\n\n{extra}".strip() if system_instruction else extra
        return system_instruction, prepared.user_prompt, prepared.acp_blocks

    def _validate_structured_json(self, raw_text: str, request: ChatRequest) -> str:
        cleaned = strip_markdown_json_fence(raw_text)
        try:
            parsed = json.loads(cleaned)
            if request.response_mode == "json_schema" and request.json_schema is not None:
                Draft202012Validator(request.json_schema).validate(parsed)
            elif request.response_mode == "json_object" and not isinstance(parsed, dict):
                raise ValueError("Expected a JSON object")
            return json.dumps(parsed, ensure_ascii=False, allow_nan=False)
        except Exception as exc:
            raise ProviderError(f"AGY returned invalid structured JSON: {exc}", provider=self.name) from None

    def _stream_acp_with_retry(
        self,
        request: ChatRequest,
        *,
        include_thoughts: bool = False,
        thoughts_out: list[str] | None = None,
        usage_out: AcpUsage | None = None,
    ) -> Iterator[Any]:
        system_prompt, user_prompt, acp_blocks = self._build_acp_prompts(request)
        stop_predicate = find_tool_calls_end if request.has_active_tools else None
        emitted_any = False
        for attempt in range(2):
            if thoughts_out is not None:
                thoughts_out.clear()
            if usage_out is not None:
                usage_out.prompt_tokens = 0
                usage_out.completion_tokens = 0
            try:
                for chunk in self._acp.stream_prompt(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    prompt_blocks=acp_blocks,
                    model=request.model,
                    timeout_seconds=self.timeout_seconds,
                    reasoning_effort=request.reasoning_effort,
                    model_aliases=self.model_aliases,
                    max_continue=self.max_continue,
                    include_thoughts=include_thoughts,
                    thoughts_out=thoughts_out,
                    stop_predicate=stop_predicate,
                    usage_out=usage_out,
                ):
                    if chunk:
                        emitted_any = True
                        yield chunk
                return
            except AcpTransportError:
                # 仅在尚未输出任何正文前，因长驻进程刚退出/崩溃自动重启并重试一次。
                if emitted_any or attempt >= 1:
                    raise
                self._acp.close()

    def _chat_headless(self, request: ChatRequest) -> ChatResult:
        if any(msg.images for msg in request.messages):
            raise ProviderConfigurationError(
                "AGY headless chat transport does not support image attachments; use AGY_TRANSPORT=acp",
                provider=self.name,
            )
        prepared = prepare_conversation(
            request.messages,
            max_prompt_chars=self.max_prompt_chars,
            history_tool_result_chars=self.history_tool_result_chars,
            max_images=0,
        )
        system_instruction = append_tool_instructions(prepared.system_instruction, request)
        user_prompt = prepared.user_prompt
        full_prompt = f"{system_instruction}\n\n{user_prompt}" if system_instruction else user_prompt
        json_schema: dict[str, Any] | None = None
        if request.response_mode == "json_schema" and request.json_schema is not None:
            json_schema = request.json_schema
        elif request.response_mode == "json_object":
            json_schema = _GENERIC_JSON_OBJECT_SCHEMA

        working_directory = Path(tempfile.mkdtemp(prefix="codex-agy-agy-chat-"))
        try:
            envelope, _ = self._run_headless(
                prompt=full_prompt,
                model=request.model,
                working_directory=working_directory,
                json_schema=json_schema,
            )
            assert envelope is not None
            if json_schema is not None and envelope.get("structured_output") is not None:
                structured = envelope["structured_output"]
                content = structured if isinstance(structured, str) else json.dumps(structured, ensure_ascii=False)
            else:
                response = envelope.get("response")
                if not isinstance(response, str) or not response.strip():
                    raise ProviderError("AGY CLI returned an empty reply", provider=self.name)
                soft = detect_agy_soft_error(response, provider=self.name, final=True)
                if soft is not None:
                    raise soft
                content = response.strip()
            usage = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
            return ChatResult(
                content=content,
                provider=self.name,
                model=request.model or "default",
                prompt_tokens=int(usage.get("input_tokens") or 0),
                completion_tokens=int(usage.get("output_tokens") or 0),
            )
        finally:
            shutil.rmtree(working_directory, ignore_errors=True)

    def chat(self, request: ChatRequest) -> ChatResult:
        if self.transport == "headless":
            return self._chat_headless(request)
        usage = AcpUsage()
        thoughts: list[str] = []
        raw_content = "".join(self._stream_acp_with_retry(request, thoughts_out=thoughts, usage_out=usage)).strip()
        if not raw_content:
            raise ProviderError("AGY ACP returned an empty reply", provider=self.name)
        soft = detect_agy_soft_error(raw_content, provider=self.name, final=True)
        if soft is not None:
            raise soft
        content = (
            self._validate_structured_json(raw_content, request)
            if request.response_mode != "text" and not request.has_active_tools
            else raw_content
        )
        return ChatResult(
            content=content,
            provider=self.name,
            model=request.model or "default",
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            reasoning="".join(thoughts),
        )

    def stream_chat(
        self,
        request: ChatRequest,
        *,
        usage_out: AcpUsage | None = None,
        include_thoughts: bool = False,
    ) -> Iterator[Any]:
        """ACP 模式下真流式转发 `session/update` 块；headless 或结构化输出先校验后整段输出。"""
        if self.transport == "headless" or (request.response_mode != "text" and not request.has_active_tools):
            result = self.chat(request)
            if usage_out is not None:
                usage_out.prompt_tokens = result.prompt_tokens
                usage_out.completion_tokens = result.completion_tokens
            if include_thoughts:
                if result.reasoning:
                    yield StreamDelta("thought", result.reasoning)
                yield StreamDelta("text", result.content)
            else:
                yield result.content
            return
        emitted_text = False
        for chunk in self._stream_acp_with_retry(
            request,
            include_thoughts=include_thoughts,
            usage_out=usage_out,
        ):
            if isinstance(chunk, StreamDelta):
                if chunk.kind == "text":
                    emitted_text = True
            elif chunk:
                emitted_text = True
            yield chunk
        if not emitted_text:
            raise ProviderError("AGY ACP returned an empty reply", provider=self.name)

    @staticmethod
    def _build_image_prompt(request: ImageRequest, resolved_sources: tuple[Path, ...], handoff: Path) -> str:
        aspect_ratio = resolve_closest_aspect_ratio(request.expected_size)
        orientation = orientation_label(request.expected_size)
        if resolved_sources:
            refs = "\n".join(f"- Reference {idx + 1}: {path}" for idx, path in enumerate(resolved_sources))
            ref_block = f"Reference image paths:\n{refs}\nPass all reference image paths to the image-generator subagent."
        else:
            ref_block = "No reference images. Generate a brand-new image."
        size_hint = (
            f"Target composition: {orientation}, AspectRatio=\"{aspect_ratio}\" "
            f"(requested {request.expected_size[0]}x{request.expected_size[1]})."
            if request.expected_size
            else f"AspectRatio=\"{aspect_ratio}\"."
        )
        return (
            "Standalone image generation task:\n"
            "1. Immediately delegate to the `image-generator` subagent to generate ONE image. "
            "Do not inspect or edit any code repositories, docs, or skills.\n"
            f"2. Instruct it to call `generate_image` once with AspectRatio=\"{aspect_ratio}\" and return the "
            "artifact path. Do not iterate or re-generate.\n"
            "3. Once you receive the generated file path, copy it byte-for-byte to the exact handoff path below using "
            "the native OS copy command (`cp -f` on Linux/macOS, `Copy-Item -Force` on Windows PowerShell). "
            "Do NOT run Python, resize, crop, or fabricate an image with write_to_file.\n"
            "4. After verifying the handoff file exists, reply with exactly: IMAGE_READY\n\n"
            f"Prompt:\n{request.prompt}\n\n"
            f"{ref_block}\n\n"
            f"Specification:\n{size_hint}\n"
            f"Background preference: {request.background}\n\n"
            f"Handoff destination path:\n{handoff}\n"
        )

    @staticmethod
    def _find_handoff_artifact(handoff: Path, working_directory: Path) -> Path | None:
        if handoff.is_file() and handoff.stat().st_size > 0:
            return handoff
        # 工作目录为本次请求独享临时目录；若模型把文件落盘为同名其他后缀或其他图片名，做一次安全兜底。
        candidates = [
            entry
            for entry in working_directory.iterdir()
            if not entry.is_symlink()
            and entry.is_file()
            and entry.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".img"}
            and entry.stat().st_size > 0
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
        return candidates[0]

    def generate_image(
        self,
        request: ImageRequest,
        *,
        on_failure_artifact: Callable[[Path], None] | None = None,
    ) -> ImageResult:
        resolved_sources = tuple(path.resolve() for path in request.source_paths)
        working_directory = Path(tempfile.mkdtemp(prefix="codex-agy-agy-img-"))
        try:
            handoff = working_directory / f"handoff-{uuid4().hex}.png"
            target = working_directory / f"final-{uuid4().hex}.png"
            prompt_text = self._build_image_prompt(request, resolved_sources, handoff)
            workspace_dirs = sorted({path.parent for path in resolved_sources} | {handoff.parent}, key=str)

            envelope, _ = self._run_headless(
                prompt=prompt_text,
                model=request.model,
                working_directory=working_directory,
                workspace_dirs=workspace_dirs,
                completion_path=handoff,
            )
            artifact = self._find_handoff_artifact(handoff, working_directory)
            if artifact is None:
                reply = str((envelope or {}).get("response") or "").strip()[:300]
                soft = detect_agy_soft_error(reply, provider=self.name, final=True)
                if soft is not None:
                    raise soft
                detail = f": {reply}" if reply else ""
                raise ProviderError(
                    f"AGY CLI finished without writing the handoff image{detail}",
                    provider=self.name,
                )

            try:
                with Image.open(artifact) as raw_image:
                    raw_size = raw_image.size
                final_size = finalize_image(
                    artifact,
                    target,
                    expected_size=request.expected_size,
                    resize_mode=request.resize_mode,
                    preserve_alpha=request.background == "transparent",
                )
                png_bytes = target.read_bytes()
            except (OSError, UnidentifiedImageError) as exc:
                if on_failure_artifact is not None:
                    try:
                        on_failure_artifact(artifact)
                    except OSError:
                        pass
                raise ProviderConfigurationError("AGY CLI produced an invalid image file", provider=self.name) from exc

            return ImageResult(
                png_bytes=png_bytes,
                provider=self.name,
                model=request.model or "default",
                size=final_size,
                raw_size=raw_size,
            )
        finally:
            shutil.rmtree(working_directory, ignore_errors=True)

    def _fallback_entries(self) -> list[ModelEntry]:
        return [ModelEntry(model_id=slug, display_name=slug, provider="agy") for slug in self.fallback_models]

    def _fetch_models_cli(self) -> list[ModelEntry]:
        executable = self._resolve_executable()
        result = subprocess.run(
            [executable, "--output-format", "json", "models"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            timeout=_CATALOG_TIMEOUT_SECONDS,
            env=self._build_env(),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if result.returncode != 0:
            raise RuntimeError(f"agy models exited with {result.returncode}")
        envelope = parse_agy_envelope(result.stdout)
        if envelope is None or not _is_complete_envelope(envelope):
            raise ValueError("Invalid agy models envelope")
        entries = envelope["command"]["data"]["models"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("Empty agy models catalog")
        parsed: list[ModelEntry] = []
        for entry in entries:
            model_id = str(entry["id"]).strip()
            if not model_id:
                continue
            label = str(entry.get("label") or "").strip() or model_id
            parsed.append(ModelEntry(model_id=model_id, display_name=label, provider="agy"))
        if not parsed:
            raise ValueError("Empty agy models catalog")
        return parsed

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        generation = self._refresh_generation
        with self._catalog_lock:
            due = time.monotonic() >= self._next_refresh_at
            source = "cache"
            if generation == self._refresh_generation and (force_refresh or due):
                try:
                    self._catalog_models = self._fetch_models_cli()
                    self._catalog_updated = time.time()
                    self._catalog_error = None
                    self._next_refresh_at = time.monotonic() + _CATALOG_TTL_SECONDS
                    source = "live"
                except Exception:
                    self._catalog_error = "Failed to refresh AGY model catalog"
                    self._next_refresh_at = time.monotonic() + _CATALOG_RETRY_SECONDS
                finally:
                    self._refresh_generation += 1

            if not self._catalog_models:
                return CatalogResult(
                    models=self._fallback_entries(),
                    source="fallback",
                    stale=True,
                    error=self._catalog_error,
                    updated_at=None,
                )
            stale = (time.time() - self._catalog_updated) >= _CATALOG_TTL_SECONDS or (
                bool(self._catalog_error) and source != "live"
            )
            return CatalogResult(
                models=list(self._catalog_models),
                source="live" if source == "live" else "cache",
                stale=stale,
                error=self._catalog_error,
                updated_at=self._catalog_updated,
            )

    def _fetch_usage_cli(self) -> dict[str, Any]:
        """调用官方 `agy -p /usage --output-format json`（零额度消耗、零凭据读写）获取分组剩余额度。"""
        executable = self._resolve_executable()
        work_dir = Path(tempfile.mkdtemp(prefix="codex-agy-usage-"))
        process: subprocess.Popen[str] | None = None
        try:
            # 必须保留斜杠命令（不传 --disable-slash-commands），否则 `/usage` 不会被当作内置命令执行。
            process = subprocess.Popen(
                [executable, "-p", "/usage", "--output-format", "json"],
                cwd=work_dir,
                env=self._build_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            register_process(process)
            try:
                stdout_text, stderr_text = process.communicate(timeout=min(_USAGE_TIMEOUT_SECONDS, self.timeout_seconds))
            except subprocess.TimeoutExpired:
                kill_process_tree(process)
                wait_safely(process, timeout=2.0)
                raise TimeoutError("Timed out reading AGY /usage quota") from None
        finally:
            if process is not None:
                kill_process_tree(process)
                wait_safely(process, timeout=2.0)
                unregister_process(process)
            shutil.rmtree(work_dir, ignore_errors=True)

        envelope = parse_agy_envelope(stdout_text or "")
        if envelope is None:
            detail = (stderr_text or stdout_text or "").strip()[:240]
            raise ValueError(detail or "Invalid /usage output")
        raw_groups = ((envelope.get("command") or {}).get("data") or {}).get("groups")
        if process.returncode != 0 or envelope.get("error") or not isinstance(raw_groups, list) or not raw_groups:
            detail = str(envelope.get("error") or envelope.get("response") or stderr_text or "No quota data").strip()[:240]
            raise ValueError(detail)

        groups: list[dict[str, Any]] = []
        for group in raw_groups:
            if not isinstance(group, dict):
                continue
            buckets: list[dict[str, Any]] = []
            for bucket in group.get("buckets") or []:
                if not isinstance(bucket, dict):
                    continue
                raw_frac = bucket.get("remaining_fraction")
                try:
                    frac = max(0.0, min(1.0, float(raw_frac))) if raw_frac is not None else None
                except (TypeError, ValueError):
                    frac = None
                disabled = bool(bucket.get("disabled"))
                buckets.append(
                    {
                        "id": str(bucket.get("id") or ""),
                        "window": str(bucket.get("window") or bucket.get("name") or ""),
                        "name": str(bucket.get("name") or ""),
                        "remaining_fraction": frac,
                        "remaining_percent": round(frac * 100.0, 1) if (frac is not None and not disabled) else None,
                        "reset_time": str(bucket.get("reset_time") or "") or None,
                        "disabled": disabled,
                        "description": str(bucket.get("description") or ""),
                    }
                )
            groups.append(
                {
                    "name": str(group.get("name") or ""),
                    "description": str(group.get("description") or ""),
                    "buckets": buckets,
                }
            )
        if not any(group["buckets"] for group in groups):
            raise ValueError("No valid quota buckets in AGY /usage output")
        return {
            "ok": True,
            "authenticated": True,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "cached": False,
            "groups": groups,
            "error": None,
        }

    def get_usage(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """读取官方 `/usage` 实时分组额度，默认缓存 10 分钟；失败时返回结构化错误而非抛异常。"""
        with self._usage_lock:
            if (
                not force_refresh
                and self._usage_cache is not None
                and (time.monotonic() - self._usage_cached_at) < self.usage_cache_ttl_seconds
            ):
                return {**self._usage_cache, "cached": True}
        try:
            fresh = self._fetch_usage_cli()
        except Exception as exc:
            message = str(exc).strip()[:260]
            fresh = {
                "ok": False,
                "timed_out": isinstance(exc, TimeoutError),
                "authenticated": False if is_auth_message(message) else None,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "cached": False,
                "groups": [],
                "error": message,
            }
        with self._usage_lock:
            self._usage_cache = fresh
            self._usage_cached_at = time.monotonic()
        return dict(fresh)

    @staticmethod
    def extract_exhausted_reset_seconds(usage: dict[str, Any], *, model: str = "") -> float | None:
        """从 `/usage` 结果提取已耗尽桶（优先匹配请求模型所在组）距离 `reset_time` 的秒数。"""
        if not isinstance(usage, dict) or not usage.get("ok"):
            return None
        groups = usage.get("groups")
        if not isinstance(groups, list) or not groups:
            return None
        lowered_model = (model or "").strip().lower()
        want_3p = "claude" in lowered_model or "gpt" in lowered_model
        want_gemini = "gemini" in lowered_model

        def _scan(candidates: list[dict[str, Any]]) -> float | None:
            now = datetime.now(timezone.utc)
            best: float | None = None
            for group in candidates:
                for bucket in group.get("buckets") or []:
                    if not isinstance(bucket, dict) or bucket.get("disabled"):
                        continue
                    frac = bucket.get("remaining_fraction")
                    reset_raw = bucket.get("reset_time")
                    if not isinstance(frac, (int, float)) or frac > 0.001 or not reset_raw:
                        continue
                    try:
                        target = datetime.fromisoformat(str(reset_raw).replace("Z", "+00:00"))
                        delta = (target - now).total_seconds()
                    except (TypeError, ValueError):
                        continue
                    if delta > 0:
                        best = delta if best is None else max(best, delta)
            return best

        # A reset in another quota group says nothing about this model.
        if want_3p:
            return _scan([g for g in groups if any(name in str(g.get("name", "")).lower() for name in ("claude", "gpt"))])
        if want_gemini:
            return _scan([g for g in groups if "gemini" in str(g.get("name", "")).lower()])
        return _scan(groups)
