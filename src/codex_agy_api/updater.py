"""Read-only GitHub CHANGELOG update checker and gated self-updater for systemd-managed git installs."""
from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from codex_agy_api import __version__
from codex_agy_api.config import get_project_root
from codex_agy_api.events import EventLog

logger = logging.getLogger(__name__)

_REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_HEADING_PATTERN = re.compile(r"^##\s+\[?v?(\d+\.\d+\.\d+(?:-[A-Za-z0-9.]+)?)\]?", re.MULTILINE)
_FETCH_TIMEOUT_SECONDS = 10.0
_MAX_CHANGELOG_BYTES = 256 * 1024
_DRAIN_TIMEOUT_SECONDS = 60.0


def parse_semver(version: str) -> tuple[int, int, int, int, str]:
    """将语义化版本号转为可比较元组（正式版高于同号预发布版）。"""
    cleaned = (version or "").strip().lstrip("vV")
    core, _, pre = cleaned.partition("-")
    parts = core.split(".")
    nums: list[int] = []
    for idx in range(3):
        try:
            nums.append(int(re.sub(r"[^0-9].*$", "", parts[idx])) if idx < len(parts) and parts[idx] else 0)
        except ValueError:
            nums.append(0)
    return (nums[0], nums[1], nums[2], 0 if pre else 1, pre)


def parse_latest_changelog_entry(markdown: str) -> tuple[str | None, str]:
    """从 Keep-a-Changelog 风格 Markdown 提取最新版本号与对应变更正文。"""
    matches = list(_HEADING_PATTERN.finditer(markdown or ""))
    if not matches:
        return None, ""
    first = matches[0]
    version = first.group(1).strip()
    start = first.end()
    end = matches[1].start() if len(matches) > 1 else len(markdown)
    # 跳过标题行剩余内容（如日期 ` - 2026-12-19`）。
    body = markdown[start:end]
    if "\n" in body:
        body = body.split("\n", 1)[1]
    else:
        body = ""
    return version, body.strip()[:4000]


def is_running_in_docker() -> bool:
    if os.name == "nt":
        return False
    if Path("/.dockerenv").exists():
        return True
    try:
        cgroup = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="ignore")
        return any(tag in cgroup for tag in ("docker", "containerd", "kubepods"))
    except OSError:
        return False


def _run_git(repo_root: Path, *args: str, timeout: float = 30.0) -> tuple[int, str, str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        shell=False,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    return int(completed.returncode), completed.stdout.strip(), completed.stderr.strip()


@dataclass
class UpdateState:
    current_version: str = __version__
    latest_version: str | None = None
    update_available: bool = False
    release_notes: str = ""
    last_checked_at: str | None = None
    last_check_error: str | None = None
    updating: bool = False
    update_stage: str = "idle"
    last_update_error: str | None = None
    last_updated_at: str | None = None
    logs: list[str] = field(default_factory=list)


class UpdateManager:
    """定时检查远端 `CHANGELOG.md` 并在满足安全前置条件时执行受控自更新重启。"""

    def __init__(
        self,
        *,
        repo: str = "sgxiaolong/codex-agy-api",
        check_interval_hours: float = 6.0,
        enable_self_update: bool = False,
        repo_root: Path | None = None,
        current_version: str = __version__,
        events: EventLog | None = None,
        inflight_counter: Callable[[], int] | None = None,
        on_before_restart: Callable[[], None] | None = None,
        restart_fn: Callable[[], None] | None = None,
        fetch_fn: Callable[[str], str] | None = None,
        git_runner: Callable[..., tuple[int, str, str]] | None = None,
        pip_runner: Callable[[list[str], Path], tuple[int, str]] | None = None,
        is_docker_fn: Callable[[], bool] | None = None,
        is_systemd_fn: Callable[[], bool] | None = None,
        platform_name: str | None = None,
    ) -> None:
        cleaned_repo = (repo or "").strip()
        self.repo = cleaned_repo if _REPO_PATTERN.fullmatch(cleaned_repo) else "sgxiaolong/codex-agy-api"
        self.check_interval_seconds = max(0.0, float(check_interval_hours)) * 3600.0
        self.enable_self_update = bool(enable_self_update)
        self.repo_root = (repo_root or get_project_root()).resolve()
        self.current_version = current_version
        self._events = events
        self._inflight_counter = inflight_counter or (lambda: 0)
        self._on_before_restart = on_before_restart
        self._restart_fn = restart_fn or self._default_restart
        self._fetch_fn = fetch_fn or self._default_fetch
        self._git_runner = git_runner or _run_git
        self._pip_runner = pip_runner or self._default_pip_install
        self._is_docker = is_docker_fn or is_running_in_docker
        self._is_systemd = is_systemd_fn or (lambda: bool(os.getenv("INVOCATION_ID")))
        self._platform_name = platform_name if platform_name is not None else os.name

        self._lock = threading.Lock()
        self._state = UpdateState(current_version=current_version)

    @property
    def changelog_url(self) -> str:
        return f"https://raw.githubusercontent.com/{self.repo}/main/CHANGELOG.md"

    @staticmethod
    def _default_fetch(url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": f"codex-agy-api/{__version__}"})
        with urllib.request.urlopen(req, timeout=_FETCH_TIMEOUT_SECONDS) as resp:
            return resp.read(_MAX_CHANGELOG_BYTES).decode("utf-8", errors="replace")

    @staticmethod
    def _default_pip_install(args: list[str], cwd: Path) -> tuple[int, str]:
        completed = subprocess.run(
            [sys.executable, "-m", "pip", *args],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            shell=False,
            check=False,
        )
        return int(completed.returncode), completed.stdout.strip()

    @staticmethod
    def _default_restart() -> None:
        os.kill(os.getpid(), signal.SIGTERM)

    def _emit_event(self, level: str, message: str, detail: dict[str, Any] | None = None) -> None:
        if self._events is not None:
            self._events.record("update", message, level=level, detail=detail)  # type: ignore[arg-type]

    def manual_upgrade_command(self) -> str:
        if self._is_docker():
            return "docker compose pull && docker compose up -d"
        if self._platform_name == "nt":
            return "git pull --ff-only; pip install -e ."
        if (self.repo_root / ".git").exists():
            return "git pull --ff-only && ./install.sh"
        return f"pip install --upgrade git+https://github.com/{self.repo}.git"

    def evaluate_self_update(self) -> tuple[bool, str | None]:
        """检查当前运行环境是否满足受控一键自更新的全部安全前置条件。"""
        if not self.enable_self_update:
            return False, "Self-update is disabled (set PANEL_ENABLE_SELF_UPDATE=true to enable)."
        if self._is_docker():
            return False, "Running inside Docker; rebuild or pull the container image instead."
        if self._platform_name == "nt":
            return False, "Self-update is only supported on Linux systemd-managed installations."
        if not self._is_systemd():
            return False, "Not running under a systemd unit (INVOCATION_ID missing); restart would not auto-recover."
        if not (self.repo_root / ".git").exists():
            return False, "Installation directory is not a git clone."
        try:
            rc_branch, branch, _ = self._git_runner(self.repo_root, "symbolic-ref", "--short", "HEAD")
            if rc_branch != 0 or not branch:
                return False, "Git repository is in detached HEAD state."
            rc_status, dirty, _ = self._git_runner(self.repo_root, "status", "--porcelain")
            if rc_status != 0:
                return False, "Failed to inspect git working tree status."
            if dirty:
                return False, "Git working tree has uncommitted changes; commit or stash them first."
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"Git check failed: {exc}"
        return True, None

    def check_now(self) -> dict[str, Any]:
        """只读拉取远端 `CHANGELOG.md` 并刷新最新版本信息。"""
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            markdown = self._fetch_fn(self.changelog_url)
            latest, notes = parse_latest_changelog_entry(markdown)
            if not latest:
                raise ValueError("No version heading found in CHANGELOG.md")
            available = parse_semver(latest) > parse_semver(self.current_version)
            with self._lock:
                prev_latest = self._state.latest_version
                self._state.latest_version = latest
                self._state.update_available = available
                self._state.release_notes = notes
                self._state.last_checked_at = now_iso
                self._state.last_check_error = None
            if available and prev_latest != latest:
                self._emit_event("info", f"New version v{latest} is available (current v{self.current_version})")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            with self._lock:
                self._state.last_checked_at = now_iso
                self._state.last_check_error = str(exc)[:250]
            logger.debug("Update check failed: %s", exc)
        return self.status()

    def status(self) -> dict[str, Any]:
        eligible, reason = self.evaluate_self_update()
        with self._lock:
            return {
                "repo": self.repo,
                "changelog_url": self.changelog_url,
                "check_interval_hours": round(self.check_interval_seconds / 3600.0, 2),
                "current_version": self._state.current_version,
                "latest_version": self._state.latest_version,
                "update_available": self._state.update_available,
                "release_notes": self._state.release_notes,
                "last_checked_at": self._state.last_checked_at,
                "last_check_error": self._state.last_check_error,
                "self_update_enabled": self.enable_self_update,
                "can_self_update": eligible,
                "self_update_reason": reason,
                "manual_command": self.manual_upgrade_command(),
                "updating": self._state.updating,
                "update_stage": self._state.update_stage,
                "last_update_error": self._state.last_update_error,
                "last_updated_at": self._state.last_updated_at,
                "logs": list(self._state.logs[-20:]),
            }

    def _set_stage(self, stage: str, log_line: str | None = None) -> None:
        with self._lock:
            self._state.update_stage = stage
            if log_line:
                self._state.logs.append(log_line[:300])

    def _run_update_worker(self, *, drain_timeout: float) -> None:
        try:
            self._set_stage("pulling", "Running `git pull --ff-only`...")
            _, old_head, _ = self._git_runner(self.repo_root, "rev-parse", "HEAD")
            rc_pull, out_pull, err_pull = self._git_runner(self.repo_root, "pull", "--ff-only", timeout=120.0)
            if rc_pull != 0:
                raise RuntimeError(f"git pull failed: {err_pull or out_pull}")
            self._set_stage("installing", out_pull.splitlines()[-1] if out_pull else "Pulled latest changes.")

            _, new_head, _ = self._git_runner(self.repo_root, "rev-parse", "HEAD")
            deps_changed = False
            if old_head and new_head and old_head != new_head:
                _, diff_names, _ = self._git_runner(self.repo_root, "diff", "--name-only", old_head, new_head)
                deps_changed = "pyproject.toml" in diff_names.splitlines()

            pip_args = ["install", "-e", "."] if deps_changed else ["install", "--no-build-isolation", "--no-deps", "-e", "."]
            rc_pip, out_pip = self._pip_runner(pip_args, self.repo_root)
            if rc_pip != 0:
                raise RuntimeError(f"pip install failed: {out_pip[-400:]}")
            self._set_stage("draining", "Waiting for in-flight requests to finish...")

            deadline = time.monotonic() + max(0.0, float(drain_timeout))
            while self._inflight_counter() > 0 and time.monotonic() < deadline:
                time.sleep(0.25)

            self._set_stage("restarting", "Closing providers and requesting systemd restart...")
            with self._lock:
                self._state.last_updated_at = datetime.now(timezone.utc).isoformat()
                self._state.last_update_error = None
            self._emit_event("info", "Self-update installed; restarting service")
            if self._on_before_restart is not None:
                try:
                    self._on_before_restart()
                except Exception:
                    pass
            self._restart_fn()
        except Exception as exc:
            message = str(exc)[:400]
            with self._lock:
                self._state.last_update_error = message
                self._state.update_stage = "failed"
                self._state.logs.append(f"ERROR: {message}")
                self._state.updating = False
            self._emit_event("error", f"Self-update failed: {message[:180]}")
        else:
            with self._lock:
                self._state.updating = False

    def trigger_self_update(self, *, drain_timeout: float = _DRAIN_TIMEOUT_SECONDS, background: bool = True) -> dict[str, Any]:
        """校验前置条件并启动受控自更新；条件不满足时抛出 `RuntimeError` 或 `ValueError`。"""
        eligible, reason = self.evaluate_self_update()
        if not eligible:
            raise PermissionError(reason or "Self-update is not allowed in this environment.")
        with self._lock:
            if self._state.updating:
                raise RuntimeError("An update is already in progress.")
            self._state.updating = True
            self._state.last_update_error = None
            self._state.update_stage = "starting"
            self._state.logs = ["Update requested."]
        self._emit_event("info", "Self-update started")
        if background:
            thread = threading.Thread(
                target=self._run_update_worker,
                kwargs={"drain_timeout": drain_timeout},
                daemon=True,
                name="codex-agy-self-update",
            )
            thread.start()
        else:
            self._run_update_worker(drain_timeout=drain_timeout)
        return self.status()
