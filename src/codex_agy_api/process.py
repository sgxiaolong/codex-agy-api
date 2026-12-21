"""Cross-platform CLI discovery, login-status probing, and process-tree cleanup."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from threading import Lock
from typing import Any

from codex_agy_api.config import cli_environment

# 导入期绑定真实 Popen，防止单元测试 patch subprocess.Popen 时拦截 taskkill。
_REAL_POPEN = subprocess.Popen
_LOGIN_STATUS_MAX_BYTES = 4096

_active_processes: set[subprocess.Popen[Any]] = set()
_active_lock = Lock()


def register_process(process: subprocess.Popen[Any]) -> None:
    with _active_lock:
        _active_processes.add(process)


def unregister_process(process: subprocess.Popen[Any]) -> None:
    with _active_lock:
        _active_processes.discard(process)


def close_all_active_processes() -> None:
    """服务关闭或退出时终止全部仍在运行的子进程树。"""
    with _active_lock:
        snapshot = list(_active_processes)
    for process in snapshot:
        kill_process_tree(process)


def active_process_count() -> int:
    with _active_lock:
        return len(_active_processes)


def find_codex_executable(configured_path: str) -> str | None:
    return shutil.which(configured_path)


def find_agy_executable(configured_path: str) -> str | None:
    return shutil.which(configured_path) or shutil.which("agy")


def kill_process_tree(process: subprocess.Popen[Any]) -> None:
    """Terminate the full Windows process tree or isolated POSIX process group."""
    try:
        if os.name == "nt":
            if process.poll() is not None:
                return
            pid = getattr(process, "pid", None)
            # Windows 上 npm 安装的 codex.CMD 会拉起 node -> codex.exe，需要 /T 整树回收。
            if isinstance(process, _REAL_POPEN) and isinstance(pid, int) and pid > 0:
                try:
                    killer = _REAL_POPEN(
                        ["taskkill", "/PID", str(pid), "/T", "/F"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                    killer.wait(timeout=5)
                except (OSError, subprocess.SubprocessError):
                    pass
            if process.poll() is None:
                process.kill()
        else:
            if process.poll() is not None:
                return
            os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        pass


def wait_safely(process: subprocess.Popen[Any], timeout: float = 5.0) -> None:
    try:
        process.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        pass


def check_codex_login_status(
    *,
    codex_home: Path,
    cli_path: str,
    timeout_seconds: float = 5.0,
    raise_probe_errors: bool = False,
) -> str | None:
    """调用官方 `codex login status` 检测登录态，不读取 `auth.json` 文件内容。"""
    executable = find_codex_executable(cli_path)
    if not executable:
        if raise_probe_errors:
            raise FileNotFoundError("Codex CLI not found")
        return None
    env = cli_environment()
    env["CODEX_HOME"] = str(codex_home.expanduser())
    try:
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            process = subprocess.Popen(
                [executable, "login", "status"],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                shell=False,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            try:
                process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                kill_process_tree(process)
                wait_safely(process, timeout=2.0)
                if raise_probe_errors:
                    raise TimeoutError("Codex login status timed out") from None
                return None
            finally:
                kill_process_tree(process)
            stdout_file.seek(0)
            stderr_file.seek(0)
            out = stdout_file.read(_LOGIN_STATUS_MAX_BYTES).decode("utf-8", errors="replace").strip()
            err = stderr_file.read(_LOGIN_STATUS_MAX_BYTES).decode("utf-8", errors="replace").strip()
            if process.returncode != 0:
                if raise_probe_errors and "not logged in" not in (out + err).lower():
                    raise OSError("Codex login status failed")
                return None
            # codex-cli 0.172+ 将登录状态打印到 stderr，双流兜底。
            for line in (out + "\n" + err).splitlines():
                if line.strip().lower().startswith(("logged in ", "logged in.")) or line.strip().lower() == "logged in":
                    return line.strip()
            if raise_probe_errors and "not logged in" not in (out + err).lower():
                raise OSError("Unrecognized Codex login status")
            return None
    except OSError:
        if raise_probe_errors:
            raise
        return None
