"""Manage interactive Codex device login without exposing CLI output or token files."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from codex_agy_api.config import cli_environment
from codex_agy_api.errors import ConflictError, ProviderConfigurationError
from codex_agy_api.process import (
    check_codex_login_status,
    find_codex_executable,
    kill_process_tree,
    register_process,
    unregister_process,
    wait_safely,
)
from codex_agy_api.profiles import CodexProfile, normalize_profile_name

_DEVICE_URL = "https://auth.openai.com/codex/device"
_ANSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
_CODE = re.compile(r"[A-Z0-9]{4,6}-[A-Z0-9]{4,6}")
_ACTIVE = {"starting", "waiting", "verifying"}


@dataclass
class _Login:
    profile: CodexProfile
    owner: bytes
    process: subprocess.Popen
    state: str = "starting"
    code: str = field(default="", repr=False)
    deadline: float = 0
    timer: threading.Timer | None = None


def _owner(session: str) -> bytes:
    return hashlib.sha256(session.encode()).digest()


class CodexLoginManager:
    """One active wizard per panel session and profile. The CLI performs all OAuth steps."""

    def __init__(self, cli_path: str, on_success: Callable[[CodexProfile], None]):
        self._cli = cli_path
        self._on_success = on_success
        self._lock = threading.Lock()
        self._jobs: dict[str, _Login] = {}
        self._stopping: set[str] = set()

    @staticmethod
    def _snapshot(job: _Login) -> dict:
        result = {"profile": job.profile.name, "state": job.state}
        if job.state == "waiting":
            result.update(auth_url=_DEVICE_URL, device_code=job.code,
                          expires_in=max(0, int(job.deadline - time.monotonic())))
        return result

    def _arm(self, job: _Login, seconds: int) -> None:
        if job.timer:
            job.timer.cancel()
        job.deadline = time.monotonic() + seconds
        job.timer = threading.Timer(seconds, self._expire, (job, job.deadline))
        job.timer.daemon = True
        job.timer.start()

    def _expire(self, job: _Login, deadline: float) -> None:
        with self._lock:
            if job.state not in _ACTIVE or job.deadline != deadline:
                return
            self._finish_locked(job, "expired" if job.state == "waiting" else "failed")
        self._reap(job)

    def _finish_locked(self, job: _Login, state: str) -> None:
        self._stopping.add(job.profile.name)
        job.code = ""
        job.state = state
        if job.timer:
            job.timer.cancel()
            job.timer = None

    def _reap(self, job: _Login) -> None:
        try:
            if job.process.poll() is None:
                kill_process_tree(job.process)
                wait_safely(job.process, timeout=2)
        finally:
            unregister_process(job.process)
            with self._lock:
                self._stopping.discard(job.profile.name)

    def active_profiles(self) -> list[str]:
        with self._lock:
            return [name for name, job in self._jobs.items() if job.state in _ACTIVE]

    def start(self, profile: CodexProfile, session: str) -> dict:
        owner = _owner(session)
        with self._lock:
            if profile.name in self._stopping:
                raise ConflictError(f"账号 {profile.name} 的向导正在关闭，请稍后重试。", code="login_in_progress")
            for name, old in list(self._jobs.items()):
                if old.state not in _ACTIVE:
                    if old.owner == owner or time.monotonic() > old.deadline + 300:
                        self._jobs.pop(name)
                elif old.owner == owner and name == profile.name:
                    return self._snapshot(old)
                elif old.owner == owner or name == profile.name:
                    raise ConflictError(f"账号 {name} 正在登录，请先完成或取消该向导。", code="login_in_progress")
            exe = find_codex_executable(self._cli)
            if not exe or not profile.codex_home.is_dir():
                raise ProviderConfigurationError("未找到 Codex CLI 或账号目录。", provider="codex")
            env = cli_environment()
            env["CODEX_HOME"] = str(profile.codex_home)
            try:
                process = subprocess.Popen(
                    [exe, "login", "--device-auth"], env=env, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, shell=False,
                    start_new_session=os.name != "nt",
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except OSError:
                raise ProviderConfigurationError("无法启动 Codex 登录，请检查 CLI 权限。", provider="codex") from None
            register_process(process)
            job = _Login(profile, owner, process)
            self._jobs[profile.name] = job
            self._arm(job, 45)
            threading.Thread(target=self._watch, args=(job,), daemon=True, name="codex-login").start()
            return self._snapshot(job)

    def _watch(self, job: _Login) -> None:
        process = job.process
        verified = False
        try:
            assert process.stdout is not None
            with process.stdout as output:
                saw_url = False
                while line := output.readline(4096):
                    text = _ANSI.sub(b"", line).decode("utf-8", errors="replace").strip()
                    if text.rstrip("/") == _DEVICE_URL:
                        saw_url = True
                    elif saw_url and _CODE.fullmatch(text):
                        with self._lock:
                            if job.state == "starting":
                                job.code = text
                                job.state = "waiting"
                                self._arm(job, 900)
                        saw_url = False
            rc = process.wait()
            with self._lock:
                if rc != 0 or job.state != "waiting":
                    return
                job.code = ""
                job.state = "verifying"
                self._arm(job, 10)
            verified = bool(check_codex_login_status(codex_home=job.profile.codex_home, cli_path=self._cli))
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            with self._lock:
                finish = job.state in _ACTIVE
                if finish:
                    self._finish_locked(job, "success" if verified else "failed")
            if finish:
                try:
                    if verified:
                        self._on_success(job.profile)
                finally:
                    self._reap(job)

    def status(self, name: str, session: str, *, cancel: bool = False) -> dict:
        name = normalize_profile_name(name)
        with self._lock:
            job = self._jobs.get(name)
            if not job or job.owner != _owner(session):
                return {"profile": name, "state": "idle"}
            if not cancel or job.state not in _ACTIVE:
                return self._snapshot(job)
            self._finish_locked(job, "cancelled")
        self._reap(job)
        return self._snapshot(job)

    def force_cancel(self, name: str) -> dict:
        """An administrator may stop an abandoned job without accessing its code."""
        name = normalize_profile_name(name)
        with self._lock:
            job = self._jobs.get(name)
            if not job or job.state not in _ACTIVE:
                return {"profile": name, "state": "idle"}
            self._finish_locked(job, "cancelled")
        self._reap(job)
        return {"profile": name, "state": "cancelled"}

    def before_delete(self, name: str) -> None:
        with self._lock:
            job = self._jobs.get(name)
            if name in self._stopping or (job and job.state in _ACTIVE):
                raise ConflictError("请先完成或取消该账号的登录。", code="login_in_progress")
            self._jobs.pop(name, None)

    def close(self, session: str | None = None) -> None:
        stopping = []
        with self._lock:
            for name, job in list(self._jobs.items()):
                if session is None or job.owner == _owner(session):
                    if job.state in _ACTIVE:
                        self._finish_locked(job, "cancelled")
                        stopping.append(job)
                    self._jobs.pop(name)
        for job in stopping:
            self._reap(job)
