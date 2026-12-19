"""Persistent thread-safe Agent Client Protocol (ACP) stdio client for `agy acp`."""
from __future__ import annotations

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
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from codex_agy_api import __version__
from codex_agy_api.config import cli_environment
from codex_agy_api.errors import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderContentBlockedError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderTimeoutError,
    ProviderTransientError,
    ProviderVerificationRequiredError,
    could_be_agy_soft_error,
    detect_agy_soft_error,
    is_auth_message,
    is_config_message,
    is_quota_message,
    is_transient_message,
    parse_reset_cooldown_seconds,
)
from codex_agy_api.process import (
    kill_process_tree,
    register_process,
    unregister_process,
    wait_safely,
)
from codex_agy_api.providers.base import StreamDelta

logger = logging.getLogger(__name__)

_SOFT_ERROR_HOLD_CHARS = 400
_INIT_TIMEOUT_SECONDS = 60.0
_SESSION_NEW_TIMEOUT_SECONDS = 120.0
_SESSION_CONFIG_TIMEOUT_SECONDS = 60.0
_SESSION_CLOSE_TIMEOUT_SECONDS = 5.0
_EFFORT_ORDER: tuple[str, ...] = ("low", "medium", "high", "xhigh")
_EFFORT_SUFFIX_PATTERN = re.compile(r"^(.+)-(xhigh|high|medium|low)$", re.IGNORECASE)
_DATE_OR_LATEST_PATTERN = re.compile(r"-(?:20\d{6}|latest)$", re.IGNORECASE)
_DISPLAY_LEVEL_PATTERN = re.compile(r"\s*[（(]\s*(xhigh|high|medium|low)\s*[)）]\s*$", re.IGNORECASE)
_GEMINI4_DISPLAY_PATTERN = re.compile(r"^gemini\s+(?:4\s+)?(neon|carbon|hydrogen)(?:-(xhigh|high|medium|low))?$", re.IGNORECASE)
_CONTINUE_PROMPT = "Continue exactly where you stopped. Do not repeat anything already written."
_BRIDGE_AGENT_NAME = "codex-agy-bridge"
_BRIDGE_AGENT_MARKDOWN = (
    "---\n"
    f"name: {_BRIDGE_AGENT_NAME}\n"
    'description: "Stateless tool-less API bridge for codex-agy-api"\n'
    "tools: []\n"
    "excludeDefaultComponents: true\n"
    "mainAgent: true\n"
    "---\n"
    "This agent has no local tools; answer strictly from the conversation itself.\n"
    "Do not call any built-in tools or MCP resource helpers.\n"
    "If the appended system instructions define external client-side tools using the `<tool_calls>` text protocol, "
    "emit only that protocol when requesting tools and stop right after `</tool_calls>`.\n"
    "Otherwise reply directly in text and follow the appended system instructions exactly.\n"
)
_NO_TOOLS_SYSTEM_GUARD = (
    "Answer directly from the conversation. Do NOT invoke any built-in local CLI tools, "
    "shell commands, or filesystem tools."
)


class AcpTransportError(ProviderTransientError):
    """Raised when the persistent `agy acp` child process disconnects unexpectedly."""

    error_code = "acp_transport_error"


@dataclass
class AcpUsage:
    """Aggregated token usage reported by an ACP `session/prompt` result."""

    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class _TurnEvent:
    kind: str  # "text" | "done" | "error"
    text: str = ""
    payload: dict[str, Any] | None = None
    error: Exception | None = None


def normalize_agy_model_name(name: str, aliases: dict[str, str] | None = None) -> str:
    """规范化模型名：应用别名、去除 `-YYYYMMDD`/`-latest` 后缀并兼容常见展示名。"""
    cleaned = (name or "").strip()
    if not cleaned:
        return ""
    if aliases:
        mapped = aliases.get(cleaned.lower())
        if mapped:
            cleaned = mapped.strip()
        else:
            stripped_for_alias = _DATE_OR_LATEST_PATTERN.sub("", cleaned)
            mapped = aliases.get(stripped_for_alias.lower())
            if mapped:
                cleaned = mapped.strip()
    cleaned = _DISPLAY_LEVEL_PATTERN.sub(lambda m: f"-{m.group(1).lower()}", cleaned)
    gemini_match = _GEMINI4_DISPLAY_PATTERN.match(cleaned)
    if gemini_match:
        base = f"gemini-4-{gemini_match.group(1).lower()}"
        suffix = gemini_match.group(2)
        return f"{base}-{suffix.lower()}" if suffix else base
    return _DATE_OR_LATEST_PATTERN.sub("", cleaned)


def select_nearest_thought_level(effort: str | None, offered_levels: list[str]) -> str | None:
    """若请求档位不在可用列表中，按 `low/medium/high/xhigh` 距离选择最近档位（如 `xhigh` → `high`）。"""
    if not effort:
        return None
    normalized = effort.strip().lower()
    if not offered_levels:
        return normalized if normalized in _EFFORT_ORDER else None
    lowered_map = {level.strip().lower(): level for level in offered_levels if level.strip()}
    if normalized in lowered_map:
        return lowered_map[normalized]
    if normalized not in _EFFORT_ORDER:
        return None
    target_idx = _EFFORT_ORDER.index(normalized)
    ranked = [
        (abs(_EFFORT_ORDER.index(key) - target_idx), key, original)
        for key, original in lowered_map.items()
        if key in _EFFORT_ORDER
    ]
    if not ranked:
        return None
    # 距离相同时优先向更低档位降级，避免意外超额消耗思考配额。
    ranked.sort(key=lambda item: (item[0], _EFFORT_ORDER.index(item[1])))
    return ranked[0][2]


def _extract_config_option(
    options: list[dict[str, Any]],
    option_id: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    for opt in options:
        if not isinstance(opt, dict):
            continue
        if opt.get("id") == option_id or opt.get("category") == option_id:
            values = [
                str(entry.get("value"))
                for entry in (opt.get("options") or [])
                if isinstance(entry, dict) and entry.get("value") is not None
            ]
            return opt, values
    return None, []


def _classify_rpc_error(message: str) -> ProviderError:
    cleaned = message.strip()[:500]
    lowered = cleaned.lower()
    if "verify your account" in lowered or "verification required" in lowered or "not eligible for antigravity" in lowered:
        return ProviderVerificationRequiredError(f"AGY ACP account verification required: {cleaned}", provider="agy")
    if is_quota_message(cleaned) or "model_capacity_exhausted" in lowered or "overloaded" in lowered:
        return ProviderQuotaExceededError(
            f"AGY ACP quota or rate limit exceeded: {cleaned}",
            provider="agy",
            retry_after_seconds=parse_reset_cooldown_seconds(cleaned),
        )
    if is_auth_message(cleaned) or "unauthenticated" in lowered or "invalid_grant" in lowered:
        return ProviderAuthenticationError(f"AGY ACP is not authenticated: {cleaned}", provider="agy")
    if is_config_message(cleaned) or "unknown model" in lowered or "invalid argument" in lowered:
        return ProviderConfigurationError(f"AGY ACP rejected request configuration: {cleaned}", provider="agy")
    if any(word in lowered for word in ("safety", "blocked", "prohibited", "recitation")):
        return ProviderContentBlockedError(f"AGY ACP blocked the request: {cleaned}", provider="agy")
    if is_transient_message(cleaned):
        return ProviderTransientError(f"AGY ACP backend temporarily unavailable: {cleaned}", provider="agy")
    return ProviderError(f"AGY ACP RPC error: {cleaned}", provider="agy")


def _extract_usage(raw_usage: Any) -> AcpUsage:
    if not isinstance(raw_usage, dict):
        return AcpUsage()
    prompt_tokens = int(raw_usage.get("inputTokens") or raw_usage.get("input_tokens") or 0)
    prompt_tokens += int(raw_usage.get("cachedReadTokens") or raw_usage.get("cached_read_tokens") or 0)
    completion_tokens = int(raw_usage.get("outputTokens") or raw_usage.get("output_tokens") or 0)
    completion_tokens += int(raw_usage.get("thoughtTokens") or raw_usage.get("thought_tokens") or 0)
    return AcpUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


class AgyAcpClient:
    """管理单个长驻 `agy acp --stdio` 子进程，支持多线程并发 `sessionId` 复用与真流式消费。"""

    def __init__(
        self,
        *,
        executable_resolver: Callable[[], str],
        recycle_sessions: int = 100,
        toolless_agent: bool = True,
        gemini_dir: Path | None = None,
        env_factory: Callable[[], dict[str, str]] | None = None,
        popen_factory: Callable[..., subprocess.Popen[Any]] | None = None,
        on_session_closed: Callable[[str], None] | None = None,
    ) -> None:
        self._resolve_executable = executable_resolver
        self._recycle_sessions = max(0, int(recycle_sessions))
        self._toolless_agent = bool(toolless_agent)
        self._gemini_dir = gemini_dir
        self._env_factory = env_factory
        self._popen_factory = popen_factory
        self._on_session_closed = on_session_closed

        self._lifecycle_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._send_lock = threading.Lock()

        self._process: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._work_dir: Path | None = None
        self._initialized = False
        self._next_id = 0
        self._pending: dict[int, Future[dict[str, Any]]] = {}
        self._turns: dict[str, queue.Queue[_TurnEvent]] = {}
        self._sessions_opened = 0
        self._active_sessions = 0

    def is_running(self) -> bool:
        with self._state_lock:
            return self._process is not None and self._process.poll() is None and self._initialized

    def active_session_count(self) -> int:
        with self._state_lock:
            return self._active_sessions

    def ensure_started(self, *, timeout_seconds: float | None = None) -> None:
        with self._lifecycle_lock:
            if self.is_running():
                return
            self._stop_locked()
            self._start_locked(timeout_seconds=timeout_seconds)

    def prewarm(self, *, timeout_seconds: float | None = None) -> bool:
        """预热长驻 ACP 进程并开关一次空会话，不向模型发送提示词，不消耗额度。"""
        try:
            self.ensure_started(timeout_seconds=timeout_seconds)
            work_dir = self._current_work_dir()
            session = self.request(
                "session/new",
                {"cwd": str(work_dir), "mcpServers": []},
                timeout=(
                    min(_SESSION_NEW_TIMEOUT_SECONDS, max(1.0, float(timeout_seconds)))
                    if timeout_seconds is not None
                    else _SESSION_NEW_TIMEOUT_SECONDS
                ),
            )
            session_id = str(session.get("sessionId") or "")
            if session_id:
                self._close_session_quietly(session_id)
            return True
        except Exception as exc:
            logger.info("AGY ACP prewarm skipped: %s", str(exc)[:200])
            return False

    def close(self) -> None:
        """关闭长驻 ACP 进程树并清理临时工作目录。"""
        with self._lifecycle_lock:
            self._stop_locked()

    def _current_work_dir(self) -> Path:
        with self._state_lock:
            if self._work_dir is not None:
                return self._work_dir
        return Path.cwd()

    def _start_locked(self, *, timeout_seconds: float | None = None) -> None:
        executable = self._resolve_executable()
        work_dir = Path(tempfile.mkdtemp(prefix="codex-agy-acp-"))
        log_file = work_dir / "acp.log"
        # 放置空 .git 目录作为工作区根边界，防止 agy 沿临时目录向上扫描宿主机的 AGENTS.md / skills。
        (work_dir / ".git").mkdir(exist_ok=True)
        # 绝不修改用户 ~/.gemini 或 settings.json，也不传 --dangerously-skip-permissions；
        # 仅在临时工作目录的 `.agents/agents/` 写入 `tools: []` 的隔离 Agent，随进程关闭一并删除。
        command = [
            executable,
            "acp",
            "--stdio",
            "--sandbox",
            "--disable-telemetry",
            "--include-default-customizations=false",
            "--log-file",
            str(log_file),
        ]
        if self._gemini_dir is not None:
            command.extend(["--gemini-dir", str(self._gemini_dir.expanduser())])
        if self._toolless_agent:
            agents_dir = work_dir / ".agents" / "agents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            (agents_dir / f"{_BRIDGE_AGENT_NAME}.md").write_text(_BRIDGE_AGENT_MARKDOWN, encoding="utf-8")
            command.extend(["--agent", _BRIDGE_AGENT_NAME])
        popen = self._popen_factory or subprocess.Popen
        process: subprocess.Popen[str] = popen(
            command,
            cwd=work_dir,
            env=self._env_factory() if self._env_factory is not None else cli_environment(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            bufsize=1,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        register_process(process)
        with self._state_lock:
            self._process = process
            self._work_dir = work_dir
            self._initialized = False
            self._sessions_opened = 0
            self._pending.clear()
            self._turns.clear()

        reader = threading.Thread(target=self._reader_loop, args=(process,), daemon=True, name="agy-acp-reader")
        self._reader_thread = reader
        reader.start()

        try:
            self._send_request_on(
                process,
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                    "clientInfo": {"name": "codex-agy-api", "version": __version__},
                },
                timeout=(
                    min(_INIT_TIMEOUT_SECONDS, max(1.0, float(timeout_seconds)))
                    if timeout_seconds is not None
                    else _INIT_TIMEOUT_SECONDS
                ),
            )
            with self._state_lock:
                self._initialized = True
            logger.info("Started persistent AGY ACP process (pid=%s)", getattr(process, "pid", None))
        except Exception:
            self._stop_locked()
            raise

    def _stop_locked(self) -> None:
        with self._state_lock:
            process = self._process
            work_dir = self._work_dir
            self._process = None
            self._work_dir = None
            self._initialized = False
            pending = list(self._pending.values())
            self._pending.clear()
            turns = list(self._turns.values())
            self._turns.clear()

        error = AcpTransportError("AGY ACP process was stopped", provider="agy")
        for fut in pending:
            if not fut.done():
                fut.set_exception(error)
        for turn_queue in turns:
            turn_queue.put(_TurnEvent(kind="error", error=error))

        if process is not None:
            kill_process_tree(process)
            wait_safely(process, timeout=5.0)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            unregister_process(process)

        if self._reader_thread is not None and self._reader_thread is not threading.current_thread():
            self._reader_thread.join(timeout=1.5)
        self._reader_thread = None

        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _maybe_recycle(self) -> None:
        if self._recycle_sessions <= 0:
            return
        with self._state_lock:
            should_recycle = (
                self._process is not None
                and self._sessions_opened >= self._recycle_sessions
                and self._active_sessions == 0
                and not self._turns
            )
        if not should_recycle:
            return
        if not self._lifecycle_lock.acquire(blocking=False):
            return
        try:
            with self._state_lock:
                still_idle = (
                    self._process is not None
                    and self._sessions_opened >= self._recycle_sessions
                    and self._active_sessions == 0
                    and not self._turns
                )
            if still_idle:
                logger.info("Recycling idle AGY ACP process after %d sessions", self._sessions_opened)
                self._stop_locked()
        finally:
            self._lifecycle_lock.release()

    def _write_message(self, process: subprocess.Popen[str], payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._send_lock:
            if process.poll() is not None or process.stdin is None:
                raise AcpTransportError("AGY ACP process is not running", provider="agy")
            try:
                process.stdin.write(line)
                process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise AcpTransportError(f"Failed writing to AGY ACP stdin: {exc}", provider="agy") from None

    def _send_request_on(
        self,
        process: subprocess.Popen[str],
        method: str,
        params: dict[str, Any],
        *,
        timeout: float,
    ) -> dict[str, Any]:
        future: Future[dict[str, Any]] = Future()
        with self._state_lock:
            if self._process is not process:
                raise AcpTransportError("AGY ACP process changed before request was sent", provider="agy")
            self._next_id += 1
            request_id = self._next_id
            self._pending[request_id] = future
        try:
            self._write_message(process, {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            return future.result(timeout=max(0.1, float(timeout)))
        except FutureTimeoutError:
            raise ProviderTimeoutError(f"AGY ACP {method} timed out after {timeout:.0f}s", provider="agy") from None
        finally:
            with self._state_lock:
                self._pending.pop(request_id, None)

    def request(self, method: str, params: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        with self._state_lock:
            process = self._process
        if process is None or process.poll() is not None:
            raise AcpTransportError("AGY ACP process is not running", provider="agy")
        return self._send_request_on(process, method, params, timeout=timeout)

    def notify(self, method: str, params: dict[str, Any]) -> None:
        with self._state_lock:
            process = self._process
        if process is None or process.poll() is not None:
            return
        try:
            self._write_message(process, {"jsonrpc": "2.0", "method": method, "params": params})
        except AcpTransportError:
            pass

    def _close_session_quietly(self, session_id: str) -> None:
        try:
            self.request("session/close", {"sessionId": session_id}, timeout=_SESSION_CLOSE_TIMEOUT_SECONDS)
        except Exception:
            pass

    def _reader_loop(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        try:
            for raw_line in iter(process.stdout.readline, ""):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if isinstance(message, dict):
                    self._dispatch_message(process, message)
        except (OSError, ValueError):
            pass
        finally:
            work_dir: Path | None = None
            with self._state_lock:
                if self._process is process:
                    self._process = None
                    self._initialized = False
                    work_dir = self._work_dir
                    self._work_dir = None
                    pending = list(self._pending.values())
                    self._pending.clear()
                    turns = list(self._turns.values())
                    self._turns.clear()
                else:
                    pending = []
                    turns = []
            # 异常退出时主动回收进程树、关闭管道并注销追踪，防止 fd 与 _active_processes 泄漏。
            kill_process_tree(process)
            wait_safely(process, timeout=2.0)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            unregister_process(process)
            if work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)
            error = AcpTransportError("AGY ACP process exited unexpectedly", provider="agy")
            for fut in pending:
                if not fut.done():
                    fut.set_exception(error)
            for turn_queue in turns:
                turn_queue.put(_TurnEvent(kind="error", error=error))

    def _dispatch_message(self, process: subprocess.Popen[str], message: dict[str, Any]) -> None:
        if "id" in message and "method" not in message and ("result" in message or "error" in message):
            with self._state_lock:
                fut = self._pending.pop(message["id"], None)
            if fut is None or fut.done():
                return
            if "error" in message and message["error"] is not None:
                err = message["error"]
                if isinstance(err, dict):
                    text = str(err.get("message") or err)
                    data = err.get("data")
                    if data is not None:
                        text = f"{text} | {json.dumps(data, ensure_ascii=False)[:400]}"
                else:
                    text = str(err)
                fut.set_exception(_classify_rpc_error(text))
            else:
                result = message.get("result")
                fut.set_result(result if isinstance(result, dict) else {})
            return

        method = message.get("method")
        if method == "session/update":
            params = message.get("params") if isinstance(message.get("params"), dict) else {}
            session_id = params.get("sessionId")
            update = params.get("update") if isinstance(params.get("update"), dict) else {}
            if not isinstance(session_id, str):
                return
            kind = update.get("sessionUpdate")
            content = update.get("content") if isinstance(update.get("content"), dict) else {}
            if kind in {"agent_message_chunk", "agent_thought_chunk"} and content.get("type") == "text":
                text = str(content.get("text") or "")
                if text:
                    event_kind = "text" if kind == "agent_message_chunk" else "thought"
                    with self._state_lock:
                        turn_queue = self._turns.get(session_id)
                    if turn_queue is not None:
                        turn_queue.put(_TurnEvent(kind=event_kind, text=text))
            return

        if "method" in message and "id" in message:
            request_id = message["id"]
            try:
                if method == "session/request_permission":
                    # 严格拒绝一切本地工具权限请求，保证 ACP 会话无法擅自读写文件或执行命令。
                    self._write_message(
                        process,
                        {"jsonrpc": "2.0", "id": request_id, "result": {"outcome": {"outcome": "cancelled"}}},
                    )
                else:
                    self._write_message(
                        process,
                        {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "error": {"code": -32601, "message": f"Method not supported: {method}"},
                        },
                    )
            except AcpTransportError:
                pass

    def _configure_session_model(
        self,
        *,
        session_id: str,
        config_options: list[dict[str, Any]],
        requested_model: str,
        reasoning_effort: str | None,
        model_aliases: dict[str, str] | None = None,
    ) -> None:
        model_opt, offered_models = _extract_config_option(config_options, "model")
        chosen_model = normalize_agy_model_name(requested_model, model_aliases)
        chosen_effort = reasoning_effort.strip().lower() if reasoning_effort else None

        if chosen_model and offered_models:
            if chosen_model not in offered_models:
                match = _EFFORT_SUFFIX_PATTERN.match(chosen_model)
                if match and match.group(1) in offered_models:
                    # `agy acp` 的 configOptions 将基模型与 thought_level 分开，兼容 `gemini-4-carbon-medium` 写法。
                    chosen_model = match.group(1)
                    if not chosen_effort:
                        chosen_effort = match.group(2).lower()
                else:
                    available = ", ".join(offered_models[:20])
                    raise ProviderConfigurationError(
                        f"AGY ACP does not offer model '{requested_model}' (available: {available})",
                        provider="agy",
                    )

        if chosen_model and (model_opt is None or model_opt.get("currentValue") != chosen_model):
            config_id = str((model_opt or {}).get("id") or "model")
            updated = self.request(
                "session/set_config_option",
                {"sessionId": session_id, "configId": config_id, "value": chosen_model},
                timeout=_SESSION_CONFIG_TIMEOUT_SECONDS,
            )
            if isinstance(updated.get("configOptions"), list):
                config_options = updated["configOptions"]

        if chosen_effort:
            level_opt, offered_levels = _extract_config_option(config_options, "thought_level")
            resolved_level = select_nearest_thought_level(chosen_effort, offered_levels)
            if level_opt is not None and resolved_level and level_opt.get("currentValue") != resolved_level:
                self.request(
                    "session/set_config_option",
                    {"sessionId": session_id, "configId": str(level_opt.get("id") or "thought_level"), "value": resolved_level},
                    timeout=_SESSION_CONFIG_TIMEOUT_SECONDS,
                )

    def stream_prompt(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        timeout_seconds: float,
        prompt_blocks: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
        model_aliases: dict[str, str] | None = None,
        max_continue: int = 0,
        include_thoughts: bool = False,
        thoughts_out: list[str] | None = None,
        stop_predicate: Callable[[str], int | None] | None = None,
        usage_out: AcpUsage | None = None,
    ) -> Iterator[Any]:
        """执行一次 ACP 会话并逐块输出真流式内容，内置软错误缓冲、思考透传、自动续写与提前取消。"""
        self.ensure_started(timeout_seconds=timeout_seconds)
        work_dir = self._current_work_dir()
        full_system = f"{_NO_TOOLS_SYSTEM_GUARD}\n\n{system_prompt}".strip() if system_prompt else _NO_TOOLS_SYSTEM_GUARD
        params: dict[str, Any] = {
            "cwd": str(work_dir),
            "mcpServers": [],
            "_meta": {"antigravity": {"systemPrompt": {"append": full_system}}},
        }
        session_id: str | None = None
        turn_queue: queue.Queue[_TurnEvent] = queue.Queue()
        completed_normally = False

        def _wrap(kind: str, text: str) -> Any:
            return StreamDelta(kind="thought" if kind == "thought" else "text", text=text) if include_thoughts else text

        with self._state_lock:
            self._active_sessions += 1
        try:
            session = self.request("session/new", params, timeout=min(_SESSION_NEW_TIMEOUT_SECONDS, timeout_seconds))
            session_id = str(session.get("sessionId") or "")
            if not session_id:
                raise ProviderError("AGY ACP session/new returned no sessionId", provider="agy")
            with self._state_lock:
                self._sessions_opened += 1
                self._turns[session_id] = turn_queue

            config_options = session.get("configOptions") if isinstance(session.get("configOptions"), list) else []
            self._configure_session_model(
                session_id=session_id,
                config_options=config_options,
                requested_model=model,
                reasoning_effort=reasoning_effort,
                model_aliases=model_aliases,
            )

            deadline = time.monotonic() + max(1.0, float(timeout_seconds))
            current_blocks = prompt_blocks if prompt_blocks else [{"type": "text", "text": user_prompt}]
            held: list[str] = []
            held_len = 0
            released = False
            accumulated = ""

            def _flush_held() -> Iterator[Any]:
                nonlocal held, held_len, released
                released = True
                items = held
                held = []
                held_len = 0
                for part in items:
                    if part:
                        yield _wrap("text", part)

            def _emit_text(delta: str) -> Iterator[Any]:
                nonlocal held_len
                if released:
                    if delta:
                        yield _wrap("text", delta)
                    return
                held.append(delta)
                held_len += len(delta)
                joined = "".join(held)
                soft = detect_agy_soft_error(joined, provider="agy", final=held_len >= _SOFT_ERROR_HOLD_CHARS)
                if soft is not None:
                    self.notify("session/cancel", {"sessionId": session_id})
                    raise soft
                if held_len >= _SOFT_ERROR_HOLD_CHARS or not could_be_agy_soft_error(joined):
                    yield from _flush_held()

            for continuation in range(max(0, int(max_continue)) + 1):
                prompt_payload = {"sessionId": session_id, "prompt": current_blocks}
                turn_remaining = max(1.0, deadline - time.monotonic())

                def _run_prompt(payload: dict[str, Any] = prompt_payload, budget: float = turn_remaining) -> None:
                    try:
                        result = self.request("session/prompt", payload, timeout=budget + 5.0)
                        turn_queue.put(_TurnEvent(kind="done", payload=result))
                    except Exception as exc:
                        turn_queue.put(_TurnEvent(kind="error", error=exc))

                caller = threading.Thread(target=_run_prompt, daemon=True, name="agy-acp-prompt")
                caller.start()

                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.notify("session/cancel", {"sessionId": session_id})
                        raise ProviderTimeoutError(f"AGY ACP timed out after {timeout_seconds:.0f}s", provider="agy")
                    try:
                        event = turn_queue.get(timeout=min(0.25, remaining))
                    except queue.Empty:
                        continue

                    if event.kind == "thought":
                        if event.text:
                            if thoughts_out is not None:
                                thoughts_out.append(event.text)
                            if include_thoughts:
                                yield _wrap("thought", event.text)
                        continue

                    if event.kind == "text":
                        delta = event.text
                        if stop_predicate is not None and delta:
                            prev_len = len(accumulated)
                            accumulated += delta
                            stop_at = stop_predicate(accumulated)
                            if stop_at is not None:
                                keep = delta[: max(0, stop_at - prev_len)]
                                if not released:
                                    if keep:
                                        held.append(keep)
                                    soft = detect_agy_soft_error("".join(held), provider="agy", final=True)
                                    if soft is not None:
                                        self.notify("session/cancel", {"sessionId": session_id})
                                        raise soft
                                    yield from _flush_held()
                                elif keep:
                                    yield _wrap("text", keep)
                                # ACP 不支持 stop_sequences；合法 `</tool_calls>` 闭合后立即取消，防止继续幻觉。
                                self.notify("session/cancel", {"sessionId": session_id})
                                completed_normally = True
                                return
                        yield from _emit_text(delta)
                        continue

                    if event.kind == "error":
                        assert event.error is not None
                        raise event.error

                    if event.kind == "done":
                        result = event.payload or {}
                        stop_reason = result.get("stopReason")
                        if usage_out is not None and "usage" in result:
                            parsed_usage = _extract_usage(result.get("usage"))
                            usage_out.prompt_tokens += parsed_usage.prompt_tokens
                            usage_out.completion_tokens += parsed_usage.completion_tokens
                        if not released and held:
                            soft = detect_agy_soft_error("".join(held), provider="agy", final=True)
                            if soft is not None:
                                raise soft
                            if stop_reason != "max_tokens":
                                yield from _flush_held()
                        if stop_reason == "refusal":
                            raise ProviderContentBlockedError("AGY model refused to answer", provider="agy")
                        if stop_reason == "max_tokens" and continuation < max(0, int(max_continue)):
                            current_blocks = [{"type": "text", "text": _CONTINUE_PROMPT}]
                            break
                        if not released and held:
                            yield from _flush_held()
                        completed_normally = True
                        return
        finally:
            if session_id is not None:
                if not completed_normally:
                    self.notify("session/cancel", {"sessionId": session_id})
                with self._state_lock:
                    self._turns.pop(session_id, None)
                self._close_session_quietly(session_id)
                if self._on_session_closed is not None:
                    try:
                        self._on_session_closed(session_id)
                    except Exception:
                        pass
            with self._state_lock:
                self._active_sessions = max(0, self._active_sessions - 1)
            self._maybe_recycle()
