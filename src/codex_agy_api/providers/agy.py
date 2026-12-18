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
from pathlib import Path
from typing import Any, Iterable, Iterator
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from codex_agy_api.errors import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderTimeoutError,
    is_auth_message,
    is_config_message,
    is_quota_message,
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
from codex_agy_api.providers.base import (
    CatalogResult,
    ChatRequest,
    ChatResult,
    ImageRequest,
    ImageResult,
    ModelEntry,
    format_conversation,
)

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


def _is_final_auth_failure(text: str) -> bool:
    if not is_auth_message(text):
        return False
    lowered = text.lower()
    last_success = max((lowered.rfind(marker) for marker in _AUTH_SUCCESS_MARKERS), default=-1)
    # agy 启动期可能先打印短暂未登录再静默从钥匙串恢复，不能误判为鉴权失败。
    return last_success < 0 or lowered.rfind("not logged in") > last_success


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
        timeout_seconds: float = 300.0,
        fallback_models: tuple[str, ...] = (
            "gemini-4-carbon-medium",
            "gemini-4-neon-high",
            "claude-sonnet-5-5-medium",
        ),
    ) -> None:
        self.cli_path = cli_path
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.fallback_models = fallback_models

        self._catalog_lock = threading.Lock()
        self._catalog_models: list[ModelEntry] = []
        self._catalog_updated = 0.0
        self._next_refresh_at = float("-inf")
        self._refresh_generation = 0
        self._catalog_error: str | None = None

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
        log_file = working_directory / f"agy-{uuid4().hex[:8]}.log"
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
            env=os.environ.copy(),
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
        early_completed = False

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
                    # 仅实时拦截诊断流，避免误把正文里讨论 "429" 的回复当成限流。
                    if _has_quota_signal(delta):
                        raise self._classify_failure(int(process.returncode or 1), "".join(stderr_chunks + log_chunks))

                try:
                    chunk = stderr_queue.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    continue
                stderr_chunks.append(chunk)
                if _has_quota_signal(chunk):
                    raise self._classify_failure(int(process.returncode or 1), "".join(stderr_chunks + log_chunks))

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

    def chat(self, request: ChatRequest) -> ChatResult:
        system_instruction, user_prompt = format_conversation(request.messages)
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

    def stream_chat(self, request: ChatRequest) -> Iterator[str]:
        """agy headless `--output-format json` 在完成后输出完整信封，此处单块转发。"""
        yield self.chat(request).content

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

    def generate_image(self, request: ImageRequest) -> ImageResult:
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
                raise ProviderError("AGY CLI produced an invalid image file", provider=self.name) from exc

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
            env=os.environ.copy(),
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
                )
            stale = (time.time() - self._catalog_updated) >= _CATALOG_TTL_SECONDS or (
                bool(self._catalog_error) and source != "live"
            )
            return CatalogResult(
                models=list(self._catalog_models),
                source="live" if source == "live" else "cache",
                stale=stale,
                error=self._catalog_error,
            )
