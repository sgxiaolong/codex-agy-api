"""OpenAI Codex CLI provider (`codex exec`, `codex debug models`, `codex login status`).

Never reads `.codex/auth.json` tokens or makes direct HTTP calls to private endpoints.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator
from uuid import uuid4

from jsonschema import Draft202012Validator
from PIL import Image, UnidentifiedImageError

from codex_agy_api.config import cli_environment
from codex_agy_api.errors import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderTimeoutError,
    ProviderTransientError,
    is_auth_message,
    is_config_message,
    is_quota_message,
    is_transient_message,
    parse_reset_cooldown_seconds,
)
from codex_agy_api.imaging import finalize_image, orientation_label, resolve_closest_aspect_ratio
from codex_agy_api.process import (
    check_codex_login_status,
    find_codex_executable,
    kill_process_tree,
    register_process,
    unregister_process,
    wait_safely,
)
from codex_agy_api.providers.base import (
    CatalogResult,
    ChatRequest,
    ChatResult,
    ImageRequest,
    ImageResult,
    ModelEntry,
    append_tool_instructions,
    format_conversation,
    prepare_conversation,
)

logger = logging.getLogger(__name__)

_ALL_DISABLED_FEATURES: tuple[str, ...] = (
    "shell_tool",
    "shell_snapshot",
    "apps",
    "plugins",
    "hooks",
    "multi_agent",
    "image_generation",
    "browser_use",
    "computer_use",
    "view_image",
    "memories",
    "skill_search",
    "image_generation_animation",
)
_IMAGE_DISABLED_FEATURES: tuple[str, ...] = tuple(
    feature for feature in _ALL_DISABLED_FEATURES if feature != "image_generation"
)
_ARTIFACT_DIR_NAME = "generated_images"
_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_MAX_STDOUT_BYTES = 4 * 1024 * 1024
_MAX_STDERR_BYTES = 256 * 1024
_MAX_CATALOG_BYTES = 4 * 1024 * 1024
_CATALOG_TTL_SECONDS = 300.0
_CATALOG_RETRY_SECONDS = 30.0
_CATALOG_TIMEOUT_SECONDS = 15.0
_MODEL_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")

_JSON_ENVELOPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"result_json": {"type": "string", "maxLength": 200000}},
    "required": ["result_json"],
}

_IMAGE_SYSTEM_INSTRUCTIONS = (
    "You are a focused image generation assistant.\n"
    "- Immediately call the built-in image_gen.imagegen tool exactly once to create one image. "
    "Do not generate multiple images, do not iterate, and do not invoke any other tools.\n"
    "- When reference images are supplied, pass their absolute paths via referenced_image_paths "
    "(never pass both referenced_image_paths and num_last_images_to_include).\n"
    "- Set transparent_background to true only when requested; otherwise set it to false.\n"
    "- Do not print base64 image data. After the tool succeeds, reply with exactly: IMAGE_READY\n"
    "- If the tool fails, reply briefly with the exact error reason (preserving rate-limit, quota, "
    "authentication, or model errors) without pretending it succeeded.\n"
)


@dataclass
class _CodexEvents:
    thread_id: str | None = None
    completed: bool = False
    turn_error: str = ""
    fatal_error: str = ""
    last_message: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    native_tool_used: bool = False
    tool_failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _sanitize_segment(value: str) -> str:
    """与 openai/codex artifact.rs 保持一致的目录名清洗规则。"""
    return re.sub(r"[^A-Za-z0-9_-]", "_", value) or "generated_image"


def _parse_event_line(raw_line: str) -> dict[str, Any] | None:
    line = raw_line.strip()
    if not line:
        return None
    try:
        parsed = json.loads(line)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _apply_event(events: _CodexEvents, event: dict[str, Any]) -> None:
    event_type = event.get("type")
    if event_type == "thread.started":
        thread_id = event.get("thread_id")
        if isinstance(thread_id, str) and thread_id.strip():
            events.thread_id = thread_id.strip()
        return
    if event_type == "turn.completed":
        events.completed = True
        usage = event.get("usage")
        if isinstance(usage, dict):
            events.prompt_tokens = int(usage.get("input_tokens") or 0)
            events.completion_tokens = int(usage.get("output_tokens") or 0)
        return
    if event_type == "turn.failed":
        error = event.get("error")
        message = error.get("message") if isinstance(error, dict) else error
        events.turn_error = str(message or "turn failed").strip()
        return
    if event_type == "error":
        error = event.get("error")
        message = error.get("message") if isinstance(error, dict) else event.get("message") or error
        if message:
            events.fatal_error = str(message).strip()
        return
    if event_type != "item.completed":
        return
    item = event.get("item")
    if not isinstance(item, dict):
        return
    item_type = item.get("type")
    if item_type == "agent_message" and item.get("text"):
        events.last_message = str(item["text"]).strip()
    elif item_type == "error" and item.get("message"):
        # CLI 配置警告属于 item error，不等于整个 turn 失败。
        events.warnings.append(str(item["message"]).strip())
    elif item.get("status") == "failed" or item.get("failure"):
        failure = item.get("failure") or item.get("error") or item.get("message")
        if failure:
            events.tool_failures.append(
                json.dumps(failure, ensure_ascii=False) if isinstance(failure, (dict, list)) else str(failure)
            )
    elif item_type not in (None, "agent_message", "reasoning", "error"):
        events.native_tool_used = True


def _format_failure(events: _CodexEvents, stderr_text: str, answer_text: str, returncode: int) -> str:
    parts = [
        events.turn_error,
        events.fatal_error,
        *events.tool_failures,
        answer_text.strip(),
        events.last_message,
        stderr_text.strip(),
    ]
    unique = list(dict.fromkeys(part for part in parts if part))
    if not unique and events.warnings:
        unique = list(dict.fromkeys(events.warnings))
    summary = " | ".join(unique).strip()
    return summary[:500] if summary else f"codex exec exited with code {returncode}"


def classify_codex_failure(detail: str, *, returncode: int, completed: bool, missing_artifact: bool = False) -> ProviderError:
    if is_quota_message(detail):
        return ProviderQuotaExceededError(
            f"Codex quota or rate limit exceeded: {detail}",
            provider="codex",
            retry_after_seconds=parse_reset_cooldown_seconds(detail),
        )
    if is_auth_message(detail):
        return ProviderAuthenticationError(
            f"Codex CLI is not authenticated (run `codex login`): {detail}",
            provider="codex",
        )
    if is_config_message(detail):
        return ProviderConfigurationError(f"Codex rejected request configuration: {detail}", provider="codex")
    if is_transient_message(detail):
        return ProviderTransientError(f"Codex backend temporarily unavailable: {detail}", provider="codex")
    if returncode != 0 or not completed:
        return ProviderError(f"Codex CLI failed (rc={returncode}): {detail}", provider="codex")
    if missing_artifact:
        return ProviderError(f"Codex CLI finished without producing an image: {detail}", provider="codex")
    return ProviderError(f"Codex CLI returned an unusable response: {detail}", provider="codex")


class CodexProvider:
    """Official Codex CLI adapter for chat, JSON Schema, image generation/editing, and models."""

    name = "codex"

    def __init__(
        self,
        *,
        cli_path: str = "codex",
        codex_home: Path | None = None,
        text_timeout_seconds: float = 120.0,
        image_timeout_seconds: float = 300.0,
        fallback_models: tuple[str, ...] = ("gpt-6.1-sol", "gpt-5.6-sol"),
        cache_path: Path | None = None,
    ) -> None:
        self.cli_path = cli_path
        self.codex_home = (codex_home or (Path.home() / ".codex")).expanduser()
        self.text_timeout_seconds = max(1.0, float(text_timeout_seconds))
        self.image_timeout_seconds = max(1.0, float(image_timeout_seconds))
        self.fallback_models = fallback_models
        self.cache_path = cache_path

        self._catalog_lock = threading.Lock()
        self._catalog_identity: str | None = None
        self._catalog_models: list[ModelEntry] | None = None
        self._catalog_updated = 0.0
        self._catalog_attempted = float("-inf")
        self._catalog_generation = 0
        self._catalog_error: str | None = None

    def is_available(self) -> bool:
        return bool(check_codex_login_status(codex_home=self.codex_home, cli_path=self.cli_path))

    def _resolve_executable(self) -> str:
        executable = find_codex_executable(self.cli_path)
        if not executable:
            raise ProviderConfigurationError(
                f"Codex CLI executable not found: {self.cli_path}",
                provider=self.name,
            )
        return executable

    @staticmethod
    def _build_exec_command(
        executable: str,
        *,
        model: str,
        instructions_path: Path,
        answer_path: Path,
        enable_image_generation: bool = False,
        output_schema_path: Path | None = None,
        source_images: tuple[Path, ...] = (),
    ) -> list[str]:
        command = [
            executable,
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--json",
            "--color",
            "never",
            "--output-last-message",
            str(answer_path),
        ]
        if model:
            command.extend(["--model", model])
        if output_schema_path is not None:
            command.extend(["--output-schema", str(output_schema_path)])
        for image_path in source_images:
            command.extend(["--image", str(image_path)])

        overrides: dict[str, Any] = {
            "approval_policy": "never",
            "web_search": "disabled",
            "mcp_servers": {},
            "model_reasoning_effort": "low",
            "project_doc_max_bytes": 0,
            "model_instructions_file": str(instructions_path),
        }
        disabled = _IMAGE_DISABLED_FEATURES if enable_image_generation else _ALL_DISABLED_FEATURES
        for feature in disabled:
            overrides[f"features.{feature}"] = False
        if enable_image_generation:
            overrides["features.image_generation"] = True

        # JSON 标量与空表语法在此处均为合法 TOML，避免手动拼接转义出错。
        for key, value in overrides.items():
            command.extend(["-c", f"{key}={json.dumps(value, ensure_ascii=False)}"])
        command.append("-")
        return command

    def _run_exec_buffered(
        self,
        command: list[str],
        *,
        working_directory: Path,
        prompt_text: str,
        timeout_seconds: float,
        on_timeout_stdout: Callable[[str], None] | None = None,
    ) -> tuple[int, str, str]:
        env = cli_environment()
        env["CODEX_HOME"] = str(self.codex_home)
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            process = subprocess.Popen(
                command,
                cwd=working_directory,
                env=env,
                stdin=subprocess.PIPE,
                stdout=stdout_file,
                stderr=stderr_file,
                shell=False,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            register_process(process)
            try:
                process.communicate(prompt_text.encode("utf-8"), timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                kill_process_tree(process)
                wait_safely(process)
                if on_timeout_stdout is not None:
                    stdout_file.seek(0)
                    on_timeout_stdout(stdout_file.read(_MAX_STDOUT_BYTES).decode("utf-8", errors="replace"))
                raise ProviderTimeoutError(
                    f"Codex CLI timed out after {timeout_seconds:.0f}s",
                    provider=self.name,
                ) from None
            finally:
                kill_process_tree(process)
                wait_safely(process)
                unregister_process(process)

            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout_text = stdout_file.read(_MAX_STDOUT_BYTES).decode("utf-8", errors="replace")
            stderr_text = stderr_file.read(_MAX_STDERR_BYTES).decode("utf-8", errors="replace")
            return int(process.returncode or 0), stdout_text, stderr_text

    @staticmethod
    def _build_chat_instructions(request: ChatRequest, system_instruction: str) -> tuple[str, dict[str, Any] | None]:
        base = append_tool_instructions(system_instruction, request) or "You are a helpful, concise assistant."
        guard = (
            "Respond without invoking any built-in local CLI tools."
            if request.has_active_tools
            else "Respond directly without invoking any tools."
        )
        if request.response_mode == "json_schema" and request.json_schema is not None and not request.has_active_tools:
            schema_json = json.dumps(request.json_schema, ensure_ascii=False)
            return (
                f"{base}\n{guard}\n"
                "Produce a JSON value conforming strictly to the required JSON Schema, "
                "then serialize it as a string inside the `result_json` field of the output envelope.\n"
                f"Required JSON Schema:\n{schema_json}\n",
                _JSON_ENVELOPE_SCHEMA,
            )
        if request.response_mode == "json_object" and not request.has_active_tools:
            return (
                f"{base}\n{guard}\n"
                "Produce a valid JSON object, then serialize it as a string inside the `result_json` "
                "field of the output envelope.\n",
                _JSON_ENVELOPE_SCHEMA,
            )
        return f"{base}\n{guard}\n", None

    @staticmethod
    def _decode_chat_answer(raw_answer: str, request: ChatRequest) -> str:
        if request.response_mode == "text" or request.has_active_tools:
            if not raw_answer:
                raise ProviderError("Codex CLI returned an empty reply", provider="codex")
            return raw_answer
        try:
            wrapped = json.loads(raw_answer)
            Draft202012Validator(_JSON_ENVELOPE_SCHEMA).validate(wrapped)
            value = json.loads(wrapped["result_json"])
            if request.response_mode == "json_schema" and request.json_schema is not None:
                Draft202012Validator(request.json_schema).validate(value)
            elif request.response_mode == "json_object" and not isinstance(value, dict):
                raise ValueError("Expected a JSON object")
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        except Exception as exc:
            raise ProviderError(f"Codex CLI returned invalid structured JSON: {exc}", provider="codex") from None

    @staticmethod
    def _materialize_chat_images(images: tuple[Any, ...], working_directory: Path) -> tuple[Path, ...]:
        if not images:
            return ()
        ext_map = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/gif": ".gif",
            "image/webp": ".webp",
        }
        paths: list[Path] = []
        for idx, attachment in enumerate(images, start=1):
            ext = ext_map.get(str(attachment.mime_type).lower(), ".png")
            target = working_directory / f"chat-image-{idx}{ext}"
            target.write_bytes(base64.b64decode(attachment.data_b64))
            paths.append(target)
        return tuple(paths)

    def chat(self, request: ChatRequest, *, timeout_seconds: float | None = None) -> ChatResult:
        executable = self._resolve_executable()
        prepared = prepare_conversation(request.messages, max_prompt_chars=0, max_images=200)
        system_instruction, user_prompt = prepared.system_instruction, prepared.user_prompt
        instructions, envelope_schema = self._build_chat_instructions(request, system_instruction)
        effective_timeout = self.text_timeout_seconds if timeout_seconds is None else max(0.01, float(timeout_seconds))
        working_directory = Path(tempfile.mkdtemp(prefix="codex-agy-chat-"))
        try:
            instructions_path = working_directory / "instructions.md"
            answer_path = working_directory / "answer.txt"
            instructions_path.write_text(instructions, encoding="utf-8")
            schema_path: Path | None = None
            if envelope_schema is not None:
                schema_path = working_directory / "schema.json"
                schema_path.write_text(json.dumps(envelope_schema, ensure_ascii=False), encoding="utf-8")
            source_images = self._materialize_chat_images(prepared.images, working_directory)

            command = self._build_exec_command(
                executable,
                model=request.model,
                instructions_path=instructions_path,
                answer_path=answer_path,
                output_schema_path=schema_path,
                source_images=source_images,
            )
            returncode, stdout_text, stderr_text = self._run_exec_buffered(
                command,
                working_directory=working_directory,
                prompt_text=user_prompt,
                timeout_seconds=effective_timeout,
            )
            events = _CodexEvents()
            for line in stdout_text.splitlines():
                parsed = _parse_event_line(line)
                if parsed is not None:
                    _apply_event(events, parsed)
            answer_text = (
                answer_path.read_text(encoding="utf-8", errors="replace").strip()
                if answer_path.is_file()
                else ""
            )
            if returncode != 0 or not events.completed or events.turn_error or events.fatal_error:
                detail = _format_failure(events, stderr_text, answer_text, returncode)
                raise classify_codex_failure(detail, returncode=returncode, completed=events.completed)
            if request.response_mode != "text" and events.native_tool_used:
                raise ProviderError("Codex attempted an unexpected native tool during structured output", provider=self.name)

            content = self._decode_chat_answer(answer_text or events.last_message, request)
            return ChatResult(
                content=content,
                provider=self.name,
                model=request.model or "default",
                prompt_tokens=events.prompt_tokens,
                completion_tokens=events.completion_tokens,
            )
        finally:
            shutil.rmtree(working_directory, ignore_errors=True)

    def stream_chat(self, request: ChatRequest, *, usage_out: Any | None = None) -> Iterator[str]:
        """逐行读取 `codex exec --json` 事件并输出增量文本。结构化模式先校验再整段输出。"""
        if request.response_mode != "text" and not request.has_active_tools:
            result = self.chat(request)
            if usage_out is not None:
                usage_out.prompt_tokens = result.prompt_tokens
                usage_out.completion_tokens = result.completion_tokens
            yield result.content
            return

        executable = self._resolve_executable()
        prepared = prepare_conversation(request.messages, max_prompt_chars=0, max_images=200)
        system_instruction, user_prompt = prepared.system_instruction, prepared.user_prompt
        instructions, _ = self._build_chat_instructions(request, system_instruction)
        working_directory = Path(tempfile.mkdtemp(prefix="codex-agy-stream-"))
        try:
            instructions_path = working_directory / "instructions.md"
            answer_path = working_directory / "answer.txt"
            instructions_path.write_text(instructions, encoding="utf-8")
            source_images = self._materialize_chat_images(prepared.images, working_directory)
            command = self._build_exec_command(
                executable,
                model=request.model,
                instructions_path=instructions_path,
                answer_path=answer_path,
                source_images=source_images,
            )
            env = cli_environment()
            env["CODEX_HOME"] = str(self.codex_home)
            line_queue: queue.Queue[str | None] = queue.Queue()
            stderr_chunks: list[str] = []

            process = subprocess.Popen(
                command,
                cwd=working_directory,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            register_process(process)

            def _read_stdout() -> None:
                assert process.stdout is not None
                try:
                    for raw in process.stdout:
                        line_queue.put(raw.decode("utf-8", errors="replace"))
                finally:
                    line_queue.put(None)

            def _read_stderr() -> None:
                assert process.stderr is not None
                stderr_chunks.append(process.stderr.read(_MAX_STDERR_BYTES).decode("utf-8", errors="replace"))

            stdout_thread = threading.Thread(target=_read_stdout, daemon=True)
            stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
            stdout_thread.start()
            stderr_thread.start()

            events = _CodexEvents()
            emitted_by_item: dict[str, int] = {}
            emitted_any = False
            deadline = time.monotonic() + self.text_timeout_seconds
            try:
                assert process.stdin is not None
                process.stdin.write(user_prompt.encode("utf-8"))
                process.stdin.close()

                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ProviderTimeoutError(
                            f"Codex CLI timed out after {self.text_timeout_seconds:.0f}s",
                            provider=self.name,
                        )
                    try:
                        raw_line = line_queue.get(timeout=min(0.25, remaining))
                    except queue.Empty:
                        continue
                    if raw_line is None:
                        break
                    parsed = _parse_event_line(raw_line)
                    if parsed is None:
                        continue
                    _apply_event(events, parsed)
                    if parsed.get("type") in {"item.updated", "item.completed"}:
                        item = parsed.get("item")
                        if isinstance(item, dict) and item.get("type") == "agent_message":
                            text = str(item.get("text") or "")
                            item_id = str(item.get("id") or "default")
                            already = emitted_by_item.get(item_id, 0)
                            if len(text) > already:
                                delta = text[already:]
                                emitted_by_item[item_id] = len(text)
                                emitted_any = True
                                yield delta

                wait_safely(process, timeout=max(1.0, min(5.0, deadline - time.monotonic())))
                stderr_thread.join(timeout=1.0)
                returncode = int(process.returncode if process.returncode is not None else -1)
                stderr_text = "".join(stderr_chunks)
                answer_text = (
                    answer_path.read_text(encoding="utf-8", errors="replace").strip()
                    if answer_path.is_file()
                    else ""
                )
                if returncode != 0 or not events.completed or events.turn_error or events.fatal_error:
                    detail = _format_failure(events, stderr_text, answer_text, returncode)
                    raise classify_codex_failure(detail, returncode=returncode, completed=events.completed)
                if not emitted_any:
                    fallback = answer_text or events.last_message
                    if not fallback:
                        raise ProviderError("Codex CLI returned an empty reply", provider=self.name)
                    yield fallback
            finally:
                if usage_out is not None:
                    usage_out.prompt_tokens = events.prompt_tokens
                    usage_out.completion_tokens = events.completion_tokens
                kill_process_tree(process)
                wait_safely(process)
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                stdout_thread.join(timeout=1.0)
                stderr_thread.join(timeout=1.0)
                unregister_process(process)
        finally:
            shutil.rmtree(working_directory, ignore_errors=True)

    @staticmethod
    def _build_image_prompt(request: ImageRequest, resolved_sources: tuple[Path, ...]) -> str:
        aspect_ratio = resolve_closest_aspect_ratio(request.expected_size)
        orientation = orientation_label(request.expected_size)
        transparent = request.background == "transparent"
        if resolved_sources:
            refs = "\n".join(f"- Reference {idx + 1}: {path}" for idx, path in enumerate(resolved_sources))
            ref_block = (
                f"Reference images (also attached via --image):\n{refs}\n"
                "Pass these paths in `referenced_image_paths` (do not also pass `num_last_images_to_include`)."
            )
        else:
            ref_block = (
                "No reference images. Omit both `referenced_image_paths` and `num_last_images_to_include`."
            )
        size_line = (
            f"- Target composition: {orientation}, aspect ratio ~{aspect_ratio} "
            f"(requested size {request.expected_size[0]}x{request.expected_size[1]})."
            if request.expected_size
            else "- Target composition: follow the prompt naturally (default aspect ratio)."
        )
        return (
            "Call `image_gen.imagegen` exactly once to generate one image matching the request below, "
            "then reply with `IMAGE_READY`.\n\n"
            f"Prompt:\n{request.prompt}\n\n"
            f"{ref_block}\n\n"
            "Output guidance:\n"
            f"{size_line}\n"
            f"- `transparent_background`: {'true' if transparent else 'false'}.\n"
        )

    def _session_artifact_dir(self, thread_id: str | None) -> Path | None:
        if not thread_id:
            return None
        root = (self.codex_home / _ARTIFACT_DIR_NAME).resolve()
        candidate = (root / _sanitize_segment(thread_id)).resolve()
        if not candidate.is_relative_to(root) or candidate == root:
            return None
        return candidate

    @staticmethod
    def _find_artifact(session_dir: Path | None, working_directory: Path) -> Path | None:
        search_dirs: list[Path] = []
        if session_dir is not None and session_dir.is_dir():
            search_dirs.append(session_dir)
        workspace_dir = working_directory / _ARTIFACT_DIR_NAME
        if workspace_dir.is_dir():
            search_dirs.append(workspace_dir)

        candidates: list[Path] = []
        for directory in search_dirs:
            for entry in directory.iterdir():
                if entry.is_symlink() or not entry.is_file():
                    continue
                if entry.suffix.lower() not in _IMAGE_EXTENSIONS:
                    continue
                if entry.stat().st_size > 0:
                    candidates.append(entry)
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
        executable = self._resolve_executable()
        resolved_sources = tuple(path.resolve() for path in request.source_paths)
        working_directory = Path(tempfile.mkdtemp(prefix="codex-agy-img-"))
        session_dir: Path | None = None
        try:
            instructions_path = working_directory / "instructions.md"
            answer_path = working_directory / "answer.txt"
            target_path = working_directory / f"final-{uuid4().hex}.png"
            instructions_path.write_text(_IMAGE_SYSTEM_INSTRUCTIONS, encoding="utf-8")
            prompt_text = self._build_image_prompt(request, resolved_sources)
            command = self._build_exec_command(
                executable,
                model=request.model,
                instructions_path=instructions_path,
                answer_path=answer_path,
                enable_image_generation=True,
                source_images=resolved_sources,
            )
            timeout_stdout: list[str] = []
            try:
                returncode, stdout_text, stderr_text = self._run_exec_buffered(
                    command,
                    working_directory=working_directory,
                    prompt_text=prompt_text,
                    timeout_seconds=self.image_timeout_seconds,
                    on_timeout_stdout=timeout_stdout.append,
                )
            except ProviderTimeoutError:
                events = _CodexEvents()
                for chunk in timeout_stdout:
                    for line in chunk.splitlines():
                        parsed = _parse_event_line(line)
                        if parsed is not None:
                            _apply_event(events, parsed)
                session_dir = self._session_artifact_dir(events.thread_id)
                artifact = self._find_artifact(session_dir, working_directory)
                if artifact is not None and on_failure_artifact is not None:
                    try:
                        on_failure_artifact(artifact)
                    except OSError:
                        pass
                raise
            events = _CodexEvents()
            for line in stdout_text.splitlines():
                parsed = _parse_event_line(line)
                if parsed is not None:
                    _apply_event(events, parsed)
            answer_text = (
                answer_path.read_text(encoding="utf-8", errors="replace").strip()
                if answer_path.is_file()
                else ""
            )
            session_dir = self._session_artifact_dir(events.thread_id)
            artifact = self._find_artifact(session_dir, working_directory)
            failed = returncode != 0 or not events.completed or bool(events.turn_error) or bool(events.fatal_error)
            if failed or artifact is None:
                if artifact is not None and on_failure_artifact is not None:
                    try:
                        on_failure_artifact(artifact)
                    except OSError:
                        pass
                detail = _format_failure(events, stderr_text, answer_text, returncode)
                raise classify_codex_failure(
                    detail,
                    returncode=returncode,
                    completed=events.completed,
                    missing_artifact=artifact is None,
                )

            try:
                with Image.open(artifact) as raw_image:
                    raw_size = raw_image.size
                final_size = finalize_image(
                    artifact,
                    target_path,
                    expected_size=request.expected_size,
                    resize_mode=request.resize_mode,
                    preserve_alpha=request.background == "transparent",
                )
                png_bytes = target_path.read_bytes()
            except (OSError, UnidentifiedImageError) as exc:
                if on_failure_artifact is not None:
                    try:
                        on_failure_artifact(artifact)
                    except OSError:
                        pass
                raise ProviderConfigurationError("Codex CLI produced an invalid image file", provider=self.name) from exc

            return ImageResult(
                png_bytes=png_bytes,
                provider=self.name,
                model=request.model or "default",
                size=final_size,
                raw_size=raw_size,
            )
        finally:
            shutil.rmtree(working_directory, ignore_errors=True)
            if session_dir is not None:
                shutil.rmtree(session_dir, ignore_errors=True)

    @staticmethod
    def _normalize_catalog(payload: Any) -> list[ModelEntry]:
        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            raise ValueError("Invalid Codex model catalog payload")
        models: dict[str, ModelEntry] = {}
        for item in payload["models"]:
            if not isinstance(item, dict):
                continue
            slug = item.get("slug")
            if not isinstance(slug, str) or not _MODEL_SLUG_PATTERN.fullmatch(slug):
                continue
            if item.get("visibility") != "list" or item.get("supported_in_api") is not True:
                continue
            modalities = item.get("input_modalities")
            if not isinstance(modalities, list) or "text" not in modalities:
                continue
            models[slug] = ModelEntry(
                model_id=slug,
                display_name=str(item.get("display_name") or slug),
                provider="codex",
                supports_image_input="image" in modalities,
            )
        return list(models.values())

    def _run_models_cli(self) -> bytes:
        executable = self._resolve_executable()
        env = cli_environment()
        env["CODEX_HOME"] = str(self.codex_home)
        with tempfile.TemporaryDirectory(prefix="codex-agy-models-") as folder, \
                tempfile.TemporaryFile() as stdout_file, \
                tempfile.TemporaryFile() as stderr_file:
            process = subprocess.Popen(
                [executable, "debug", "models"],
                cwd=folder,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                shell=False,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            try:
                process.wait(timeout=_CATALOG_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                kill_process_tree(process)
                wait_safely(process)
                raise TimeoutError("codex debug models timed out") from None
            finally:
                kill_process_tree(process)
            if process.returncode != 0:
                raise RuntimeError(f"codex debug models exited with {process.returncode}")
            stdout_file.seek(0)
            raw = stdout_file.read(_MAX_CATALOG_BYTES + 1)
            if len(raw) > _MAX_CATALOG_BYTES:
                raise ValueError("Codex model catalog exceeded size limit")
            return raw

    def _fallback_entries(self) -> list[ModelEntry]:
        return [ModelEntry(model_id=slug, display_name=slug, provider="codex") for slug in self.fallback_models]

    def _restore_catalog_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.is_file():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if data.get("identity") != self._catalog_identity:
                return
            updated = float(data["updated"])
            if not 0 < updated <= time.time():
                return
            entries = [
                ModelEntry(
                    model_id=str(item["model_id"]),
                    display_name=str(item.get("display_name") or item["model_id"]),
                    provider="codex",
                    supports_image_input=bool(item.get("supports_image_input", True)),
                )
                for item in data["models"]
            ]
            self._catalog_models, self._catalog_updated = entries, updated
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass

    def _persist_catalog_cache(self) -> None:
        if self.cache_path is None or self._catalog_models is None:
            return
        temporary = self.cache_path.with_name(f".{self.cache_path.name}.{uuid4().hex}.tmp")
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "identity": self._catalog_identity,
                "updated": self._catalog_updated,
                "models": [
                    {
                        "model_id": item.model_id,
                        "display_name": item.display_name,
                        "supports_image_input": item.supports_image_input,
                    }
                    for item in self._catalog_models
                ],
            }
            temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, self.cache_path)
        except OSError:
            logger.warning("Failed to persist Codex catalog cache")
        finally:
            temporary.unlink(missing_ok=True)

    def list_models(self, *, force_refresh: bool = False) -> CatalogResult:
        """先确认 `codex login status` 已登录，再通过 `codex debug models` 拉取并缓存目录。"""
        generation = self._catalog_generation
        requested = time.monotonic()
        with self._catalog_lock:
            status = check_codex_login_status(codex_home=self.codex_home, cli_path=self.cli_path)
            if not status:
                self._catalog_models = None
                self._catalog_updated = 0.0
                self._catalog_identity = None
                self._catalog_error = "Codex CLI is not logged in"
                return CatalogResult(models=self._fallback_entries(), source="fallback", stale=True, error=self._catalog_error)

            identity = hashlib.sha256(f"{self.codex_home.resolve()}\0{status}".encode("utf-8")).hexdigest()
            if identity != self._catalog_identity:
                self._catalog_identity = identity
                self._catalog_models = None
                self._catalog_updated = 0.0
                self._catalog_attempted = float("-inf")
                self._catalog_error = None
                self._restore_catalog_cache()

            coalesced = self._catalog_generation != generation
            fresh = self._catalog_models is not None and (time.time() - self._catalog_updated) < _CATALOG_TTL_SECONDS
            backing_off = bool(self._catalog_error) and (requested - self._catalog_attempted) < _CATALOG_RETRY_SECONDS
            source: str = "cache"
            if not coalesced and (force_refresh or ((not fresh or self._catalog_error) and not backing_off)):
                try:
                    raw = self._run_models_cli()
                    parsed = self._normalize_catalog(json.loads(raw))
                    if not parsed:
                        raise ValueError("Empty Codex catalog")
                    post_status = check_codex_login_status(codex_home=self.codex_home, cli_path=self.cli_path)
                    post_identity = (
                        hashlib.sha256(f"{self.codex_home.resolve()}\0{post_status}".encode("utf-8")).hexdigest()
                        if post_status
                        else None
                    )
                    if post_identity != identity:
                        self._catalog_models = None
                        self._catalog_updated = 0.0
                        self._catalog_identity = None
                        self._catalog_error = "Codex login status changed during refresh"
                    else:
                        self._catalog_models = parsed
                        self._catalog_updated = time.time()
                        self._catalog_error = None
                        source = "live"
                        self._persist_catalog_cache()
                except Exception:
                    post_status = check_codex_login_status(codex_home=self.codex_home, cli_path=self.cli_path)
                    post_identity = (
                        hashlib.sha256(f"{self.codex_home.resolve()}\0{post_status}".encode("utf-8")).hexdigest()
                        if post_status
                        else None
                    )
                    if post_identity != identity:
                        self._catalog_models = None
                        self._catalog_updated = 0.0
                        self._catalog_identity = None
                        self._catalog_error = "Codex login status changed during refresh"
                    else:
                        self._catalog_error = "Failed to refresh Codex model catalog"
                finally:
                    self._catalog_attempted = time.monotonic()
                    self._catalog_generation += 1

            if self._catalog_models is None:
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
