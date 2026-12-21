"""Provider routing, intra-provider quota rotation, cooldown tracking, and bounded concurrency queues."""
from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import BoundedSemaphore, Condition, Lock, Thread
from typing import Any, Callable, Iterator, Literal, Sequence, TypeVar
from uuid import uuid4

from codex_agy_api.account_health import AccountHealth
from codex_agy_api.agy_profiles import (
    AgyProfile,
    AgyProfileStatus,
    AgyProfileStore,
    AgyUsageScore,
    normalize_agy_profile_name,
    normalize_agy_usage_group,
    score_agy_usage,
    supports_isolated_agy_profiles,
    test_proxy_connectivity,
    windows_isolation_unsupported_message,
)
from codex_agy_api.codex_login import CodexLoginManager
from codex_agy_api.config import VALID_PROVIDERS, Settings
from codex_agy_api.cooldown import CooldownStore
from codex_agy_api.errors import (
    BadRequestError,
    ConflictError,
    NotFoundError,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderTimeoutError,
    ProviderVerificationRequiredError,
    ProviderQuotaExceededError,
    ProviderTransientError,
    QueueTimeoutError,
)
from codex_agy_api.events import EventLog
from codex_agy_api.metrics import Resources, Timings
from codex_agy_api.process import check_codex_login_status, find_agy_executable
from codex_agy_api.profiles import (
    CodexProfile,
    CodexProfileStatus,
    CodexProfileStore,
    normalize_profile_name,
)
from codex_agy_api.providers import (
    AgyProvider,
    CatalogResult,
    ChatMessage,
    ChatRequest,
    ChatResult,
    CodexProvider,
    ImageRequest,
    ImageResult,
    ModelEntry,
)
from codex_agy_api.providers.agy_acp import AcpUsage, normalize_agy_model_name
from codex_agy_api.providers.base import FinishReason, ResponseMode, StreamDelta
from codex_agy_api.session_cleanup import AgySessionTracker
from codex_agy_api.stats import UsageStatsStore
from codex_agy_api.tools import ToolDefinition, parse_tool_calls, tools_are_active

logger = logging.getLogger(__name__)
Capability = Literal["text", "image"]
_ProfileT = TypeVar("_ProfileT", CodexProfile, AgyProfile)
_MODEL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_IMAGE_ALIAS_MODELS: frozenset[str] = frozenset({"auto", "gpt-image-2", "gpt-image-1", "dall-e-3", "default"})
_TEXT_ALIAS_MODELS: frozenset[str] = frozenset({"auto", "default"})


class _ConcurrencyGate:
    """带有限等待超时的并发槽位控制器，超时请求不触发任何后端调用。"""

    def __init__(self, limit: int, timeout_seconds: float, label: str) -> None:
        self.limit = max(1, int(limit))
        self.timeout_seconds = max(0.1, float(timeout_seconds))
        self.label = label
        self._cond = Condition()
        self._active = 0
        self._waiting = 0
        self.timings = Timings()

    def acquire(self) -> tuple[float, float]:
        started = time.monotonic()
        with self._cond:
            if self._active >= self.limit:
                self._waiting += 1
                self.timings.peak_waiting = max(self.timings.peak_waiting, self._waiting)
                try:
                    ok = self._cond.wait_for(lambda: self._active < self.limit, timeout=self.timeout_seconds)
                finally:
                    self._waiting -= 1
                if not ok:
                    self.timings.timeouts += 1
                    raise QueueTimeoutError(
                        f"{self.label} queue is busy; no model was called. Please retry shortly."
                    )
            self._active += 1
            self.timings.peak_active = max(self.timings.peak_active, self._active)
            return started, time.monotonic()

    def upstream_call(self) -> None:
        with self._cond:
            self.timings.counts["upstream_calls"] += 1

    def upstream_error(self, exc: Exception) -> None:
        if isinstance(exc, ProviderQuotaExceededError):
            kind = "quota_errors"
        elif isinstance(exc, (ProviderAuthenticationError, ProviderVerificationRequiredError)):
            kind = "auth_errors"
        elif isinstance(exc, (ProviderTimeoutError, TimeoutError)):
            kind = "upstream_timeouts"
        else:
            kind = "other_errors"
        with self._cond:
            self.timings.counts[kind] += 1

    def release(self, ticket: tuple[float, float], *, success: bool, attempts: Sequence[dict]) -> None:
        started, acquired = ticket
        elapsed = time.monotonic() - started
        with self._cond:
            self.timings.record((acquired - started) * 1000, elapsed * 1000, success)
            self.timings.counts["cooldown_skips"] += sum(a.get("status") == "cooldown_skipped" for a in attempts)
            self._active = max(0, self._active - 1)
            self._cond.notify()

    @contextmanager
    def slot(self, attempts: Sequence[dict] = ()) -> Iterator[None]:
        ticket = self.acquire()
        success = False
        try:
            yield
            success = True
        finally:
            self.release(ticket, success=success, attempts=attempts)

    def set_limit(self, new_limit: int) -> None:
        with self._cond:
            self.limit = max(1, int(new_limit))
            # 调高并发上限后立即唤醒正在排队的请求。
            self._cond.notify_all()

    def performance(self) -> dict:
        with self._cond:
            return self.timings.snapshot()

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {"limit": self.limit, "active": self._active, "waiting": self._waiting}


@dataclass(frozen=True)
class StreamHandle:
    provider: str
    model: str
    attempts: list[dict[str, Any]]
    chunks: Iterator[Any]
    profile: str | None = None
    get_usage: Callable[[], tuple[int, int]] | None = None


@dataclass
class _ProfileRotation:
    """Members are bound to a profile generation, so reusing a name does not opt in a new account."""

    enabled: bool = False
    members: dict[str, str] = field(default_factory=dict)
    last: str = ""

    @classmethod
    def load(cls, raw: Any) -> _ProfileRotation:
        if not isinstance(raw, dict) or not isinstance(raw.get("members"), dict):
            return cls()
        return cls(enabled=raw.get("enabled") is True, members=raw["members"])

    def ordered(self, profiles: Sequence[_ProfileT]) -> list[_ProfileT]:
        # Both stores list profiles in name order. Keep the cursor stable across cooldowns.
        members = [
            p for p in profiles
            if self.members.get(p.name) == p.created_at
            and (p.codex_home if isinstance(p, CodexProfile) else p.home_dir).is_dir()
        ]
        return [p for p in members if p.name > self.last] + [p for p in members if p.name <= self.last]


def create_profile_store(settings: Settings) -> CodexProfileStore | None:
    """根据配置构建受托管的 Codex Profile 存储；未配置目录时返回 `None`。"""
    profiles_dir = settings.resolved_codex_profiles_dir
    if profiles_dir is None:
        return None
    return CodexProfileStore(
        profiles_dir,
        state_file=settings.resolved_codex_profiles_state_file,
    )


def create_agy_profile_store(settings: Settings) -> AgyProfileStore | None:
    """根据配置构建受托管的 AGY Profile 存储；未配置目录时返回 `None`。"""
    profiles_dir = settings.resolved_agy_profiles_dir
    if profiles_dir is None:
        return None
    return AgyProfileStore(
        profiles_dir,
        state_file=settings.resolved_agy_profiles_state_file,
    )


def codex_cooldown_key(profile_name: str | None) -> str:
    return f"codex:{profile_name}" if profile_name else "codex"


def agy_cooldown_key(profile_name: str | None) -> str:
    return f"agy:{profile_name}" if profile_name else "agy"


def _format_attempt_label(item: dict[str, Any]) -> str:
    provider = str(item.get("provider") or "")
    profile = item.get("profile")
    return f"{provider}({profile})" if profile else provider


class ProviderRouter:
    """Orchestrates Codex and AGY providers with explicit intra-provider quota rotation."""

    def __init__(
        self,
        settings: Settings,
        *,
        codex: Any | None = None,
        agy: Any | None = None,
        cooldowns: CooldownStore | None = None,
        stats: UsageStatsStore | None = None,
        events: EventLog | None = None,
        session_tracker: AgySessionTracker | None = None,
        clock: Callable[[], float] | None = None,
        profile_store: CodexProfileStore | None = None,
        codex_factory: Callable[[CodexProfile], Any] | None = None,
        agy_profile_store: AgyProfileStore | None = None,
        agy_factory: Callable[[AgyProfile], Any] | None = None,
        agy_profiles_supported: bool | None = None,
    ) -> None:
        self.settings = settings
        self._state_dir = settings.resolved_state_dir
        self._clock = clock
        self.health = AccountHealth(clock or time.time, self._state_dir)
        self._overrides_file = (self._state_dir / "runtime-overrides.json") if self._state_dir else None
        self.events = events or EventLog(max_entries=200, clock=clock)
        self._static_codex = codex if profile_store is None else None
        self.profile_store: CodexProfileStore | None = (
            profile_store if profile_store is not None else (None if codex is not None else create_profile_store(settings))
        )
        self.codex_login = CodexLoginManager(settings.codex_cli_path, self._login_completed)
        self._codex_factory = codex_factory
        self._codex_lock = Lock()
        self._probe_slots = BoundedSemaphore(3)
        self._codex_providers: dict[str, tuple[tuple[str, str], Any]] = {}

        self.agy_profiles_supported = (
            supports_isolated_agy_profiles() if agy_profiles_supported is None else bool(agy_profiles_supported)
        )
        self._agy_factory = agy_factory
        self._agy_lock = Lock()
        self._agy_providers: dict[str, tuple[tuple[str, str, str], Any, float]] = {}
        self._agy_trackers: dict[str, AgySessionTracker] = {}

        self.session_tracker = session_tracker or AgySessionTracker(
            state_file=(self._state_dir / "agy-sessions.json") if self._state_dir else None,
            retention_hours=settings.agy_conversation_retention_hours,
            clock=clock,
        )

        # 策略 A：Linux/WSL2/Docker 下启用 AGY 命名 Profile 严格隔离（不回退 ~/.gemini）；
        # Windows 下因 agy.exe 走系统 keyring 保持宿主单账号；显式注入 agy stub 时兼容单测。
        self._static_agy: Any | None = None
        self.agy_profile_store: AgyProfileStore | None = None
        if agy is not None and agy_profile_store is None:
            self._static_agy = agy
        elif self.agy_profiles_supported:
            store = agy_profile_store if agy_profile_store is not None else create_agy_profile_store(settings)
            if store is not None:
                self.agy_profile_store = store
            else:
                self._static_agy = self._build_agy_provider(profile=None, tracker=self.session_tracker)
        else:
            self._static_agy = self._build_agy_provider(profile=None, tracker=self.session_tracker)

        self.agy_login = None
        for provider, profiles in (("codex", self.profile_store), ("agy", self.agy_profile_store)):
            if profiles is not None:
                for profile in profiles.list_profiles():
                    self.health.bind(f"{provider}:{profile.name}", profile.created_at)
        self.providers: dict[str, Any] = {}
        if self._static_agy is not None:
            self.providers["agy"] = self._static_agy
        if self._static_codex is not None:
            self.providers["codex"] = self._static_codex
        self.cooldowns = cooldowns or CooldownStore(
            state_file=(self._state_dir / "cooldowns.json") if self._state_dir else None,
            default_cooldown_seconds=settings.provider_cooldown_seconds,
            clock=clock,
        )
        self.resources = Resources()
        self.stats = stats or UsageStatsStore(
            state_file=(self._state_dir / "usage-stats.json") if self._state_dir else None,
            clock=clock,
        )
        overrides = self._load_runtime_overrides()
        self._settings_lock = Lock()
        self._overrides = overrides
        self._rotations = {
            name: _ProfileRotation.load(overrides.get(f"{name}_rotation"))
            for name in VALID_PROVIDERS
        }
        acp_limit = overrides.get("agy_max_active_acp_profiles", settings.agy_max_active_acp_profiles)
        self._acp_configured = acp_limit if type(acp_limit) is int and acp_limit >= 0 else 0
        self.gates: dict[str, dict[str, _ConcurrencyGate]] = {}
        for name in sorted(VALID_PROVIDERS):
            self.gates[name] = {}
            for kind, maximum in (("text", 32), ("image", 16)):
                key = f"{name}_{kind}_concurrency"
                # Seed both channels from a saved pre-split limit until each is configured separately.
                limit = overrides.get(key, overrides.get(f"{kind}_concurrency"))
                if type(limit) is not int or limit < 1:
                    limit = getattr(settings, key)
                self.gates[name][kind] = _ConcurrencyGate(
                    min(limit, maximum), settings.queue_timeout_seconds, f"{name} {kind}"
                )

    def _load_runtime_overrides(self) -> dict[str, Any]:
        if self._overrides_file is None or not self._overrides_file.is_file():
            return {}
        try:
            data = json.loads(self._overrides_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, json.JSONDecodeError):
            return {}

    def _update_overrides_locked(self, **changes: Any) -> None:
        payload = {**self._overrides, **changes}
        if self._overrides_file is None:
            self._overrides = payload
            return
        tmp = self._overrides_file.with_name(f".{self._overrides_file.name}.{uuid4().hex}.tmp")
        try:
            self._overrides_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._overrides_file)
            self._overrides = payload
        except OSError as exc:
            logger.warning("Could not persist runtime overrides: %s", exc)
            raise ProviderTransientError("Failed to save runtime settings. Check STATE_DIR permissions.") from exc
        finally:
            tmp.unlink(missing_ok=True)

    def inflight_count(self) -> int:
        return sum(gate.stats()["active"] for gates in self.gates.values() for gate in gates.values())

    def queue_stats(self, provider: str) -> dict[str, dict[str, int]]:
        return {kind: gate.stats() for kind, gate in self.gates[provider].items()}

    def set_concurrency(
        self,
        provider: str,
        *,
        text_concurrency: int | None = None,
        image_concurrency: int | None = None,
    ) -> dict[str, dict[str, int]]:
        gates = self.gates[provider]
        with self._settings_lock:
            text = gates["text"].limit if text_concurrency is None else max(1, min(32, int(text_concurrency)))
            image = gates["image"].limit if image_concurrency is None else max(1, min(16, int(image_concurrency)))
            self._update_overrides_locked(**{
                f"{provider}_text_concurrency": text, f"{provider}_image_concurrency": image,
            })
            gates["text"].set_limit(text)
            gates["image"].set_limit(image)
        self.events.record("system", f"Updated {provider} concurrency limits: text={text}, image={image}")
        return self.queue_stats(provider)

    def _acp_limit(self) -> int:
        rotation = self._rotations["agy"]
        return self._acp_configured or max(3, len(rotation.members) if rotation.enabled else 0)

    def _trim_acp(self) -> None:
        with self._agy_lock:
            self._evict_idle_agy_providers_locked(keep_name="", reserve_for_keep=False)

    def set_acp_limit(self, limit: int) -> dict[str, int]:
        if type(limit) is not int or limit < 0:
            raise BadRequestError("Use 0 for automatic sizing or a positive ACP limit.")
        with self._settings_lock:
            self._update_overrides_locked(agy_max_active_acp_profiles=limit)
            self._acp_configured = limit
        self._trim_acp()
        self.events.record("system", f"Updated AGY ACP limit to {limit or 'auto'}")
        return {"configured": limit, "effective": self._acp_limit()}

    def set_rotation(self, provider: str, *, enabled: bool, profiles: list[str]) -> dict[str, Any]:
        if provider not in VALID_PROVIDERS:
            raise BadRequestError("Unknown rotation provider.", param="provider")
        store = self._require_profile_store() if provider == "codex" else self._require_agy_profile_store()
        normalize = normalize_profile_name if provider == "codex" else normalize_agy_profile_name
        names = {normalize(name, param="profiles") for name in profiles}
        if enabled and not names:
            raise BadRequestError("Select at least one profile for rotation.", param="profiles")
        with self._settings_lock:
            current = store.list_profiles()
            members = {p.name: p.created_at for p in current if p.name in names}
            rotation = _ProfileRotation(enabled=enabled, members=members)
            if len(rotation.ordered(current)) != len(profiles):
                raise BadRequestError("Check for duplicates or missing profiles and directories.", param="profiles")
            self._update_overrides_locked(**{f"{provider}_rotation": {"enabled": enabled, "members": members}})
            self._rotations[provider] = rotation
        if provider == "agy":
            self._trim_acp()
        self.events.record("profile", f"{provider} rotation {'enabled' if enabled else 'disabled'} ({len(members)} profiles)")
        return self.rotation_status(provider, current)

    def _quota_group(self, provider: str, model: str) -> str:
        if provider != "agy":
            return ""
        name = normalize_agy_model_name(model, self.settings.agy_model_aliases).lower()
        if "claude" in name or "gpt" in name:
            return "claude_gpt"
        if "gemini" in name:
            return "gemini"
        return "default"

    def active_logins(self, provider: str) -> set[str]:
        manager = self.codex_login if provider == "codex" else self.agy_login
        return set(manager.active_profiles()) if hasattr(manager, "active_profiles") else set()

    def account_state(self, key: str) -> str:
        provider, _, name = key.partition(":")
        if name and name in self.active_logins(provider):
            return "logging_in"
        return self.health.state(key)

    def rotation_status(self, provider: str, profiles: Sequence[_ProfileT]) -> dict[str, Any]:
        """Preview each pool without consuming a turn or starting a CLI."""
        active_logins = self.active_logins(provider)
        with self._settings_lock:
            rotation = self._rotations[provider]
            members = rotation.ordered(profiles)
            states = {}
            agy_missing = provider == "agy" and self._agy_factory is None and not find_agy_executable(self.settings.agy_cli_path)
            for profile in profiles:
                key = f"{provider}:{profile.name}"
                self.health.bind(key, profile.created_at)
                state = "logging_in" if profile.name in active_logins else self.health.state(key)
                home = profile.codex_home if isinstance(profile, CodexProfile) else profile.home_dir
                if not home.is_dir():
                    state = "missing"
                elif agy_missing and state == "verified":
                    state = "error"
                states[profile.name] = state
            paused = {p.name: reason for p in members
                      if (reason := self.health.reason(f"{provider}:{p.name}"))}
            eligible = [p.name for p in members if states[p.name] == "verified"]

            def preview(group: str) -> dict[str, Any]:
                ready = [n for n in eligible if not self.cooldowns.remaining_for(f"{provider}:{n}", group)]
                return {"available": len(ready), "cooling": len(eligible) - len(ready),
                        "next_profile": ready[0] if rotation.enabled and ready else None}

            result = {
                "enabled": rotation.enabled, "profiles": sorted(p.name for p in members),
                "states": {name: "cooling" if state == "verified" and self.cooldowns.remaining_for(
                    f"{provider}:{name}") else state for name, state in states.items()},
                "paused": paused, **preview(""),
            }
            if provider == "agy":
                result["groups"] = {g: preview(g) for g in ("gemini", "claude_gpt", "default")}
            return result

    def _preview_profile(
        self,
        provider: str,
        store: CodexProfileStore | AgyProfileStore,
    ) -> CodexProfile | AgyProfile | None:
        """Catalog, readiness and prewarm probes must not advance the request cursor."""
        with self._settings_lock:
            rotation = self._rotations[provider]
        if not rotation.enabled:
            return store.get_active_profile()
        profiles = store.list_profiles()
        with self._settings_lock:
            members = rotation.ordered(profiles)
            return next(
                (p for p in members if not self.health.reason(f"{provider}:{p.name}")
                 and not self.cooldowns.remaining_for(f"{provider}:{p.name}")),
                members[0] if members else None,
            )

    def _build_agy_provider(self, *, profile: AgyProfile | None, tracker: AgySessionTracker) -> AgyProvider:
        return AgyProvider(
            cli_path=self.settings.agy_cli_path,
            profile_home=profile.home_dir if profile is not None else None,
            proxy_url=profile.proxy_url if profile is not None else "",
            transport=self.settings.agy_transport,
            acp_recycle_sessions=self.settings.agy_acp_recycle_sessions,
            acp_toolless_agent=self.settings.agy_acp_toolless_agent,
            max_prompt_chars=self.settings.agy_max_prompt_chars,
            history_tool_result_chars=self.settings.agy_history_tool_result_chars,
            max_images=self.settings.agy_max_images,
            max_continue=self.settings.agy_max_continue,
            model_aliases=self.settings.agy_model_aliases,
            on_session_closed=tracker.record_session,
            timeout_seconds=self.settings.agy_timeout_seconds,
            fallback_models=self.settings.agy_fallback_models,
        )

    def resolve_agy_executable(self) -> str:
        executable = find_agy_executable(self.settings.agy_cli_path)
        if not executable:
            raise ProviderConfigurationError(
                f"Antigravity CLI (agy) executable not found: {self.settings.agy_cli_path}",
                provider="agy",
            )
        return executable

    def prewarm(self) -> None:
        """按配置预热支持长驻连接的提供方（如 AGY ACP），不消耗额度。"""
        target = self._static_agy
        if target is None and self.agy_profile_store is not None:
            active = self._preview_profile("agy", self.agy_profile_store)
            if active is not None:
                target = self._get_or_create_agy_provider(active)
        prewarm_fn = getattr(target, "prewarm", None)
        if callable(prewarm_fn):
            prewarm_fn()

    def cleanup_agy_sessions(self) -> int:
        """清理本网关创建且已过期的 AGY 本地会话产物（含所有受托管 Profile）。"""
        removed = self.session_tracker.cleanup_expired()
        with self._agy_lock:
            trackers = list(self._agy_trackers.values())
        for tracker in trackers:
            removed += tracker.cleanup_expired()
        if self.agy_profile_store is not None:
            for profile in self.agy_profile_store.list_profiles():
                tracker = self._get_agy_tracker(profile)
                if tracker not in trackers:
                    removed += tracker.cleanup_expired()
        if removed > 0:
            self.events.record("system", f"Cleaned up {removed} expired AGY session(s)")
        return removed

    def reset_cooldown(self, key: str) -> bool:
        """手动解除指定提供方或 Profile（如 `agy`、`codex:work`）的冷却状态。"""
        normalized = key.strip().lower()
        if not normalized:
            raise BadRequestError("cooldown key must not be empty", param="key")
        if normalized == "agy" or (normalized.startswith("agy:") and normalized.count(":") == 1):
            cleared = self.cooldowns.clear_account(normalized)
        else:
            cleared = self.cooldowns.clear(normalized)
        if cleared:
            self.events.record("cooldown", f"Manually cleared cooldown for '{normalized}'")
        return cleared

    def reset_all_cooldowns(self, provider: str | None = None) -> list[str]:
        """手动解除全部冷却状态，返回被清除的键列表。"""
        cleared = self.cooldowns.clear_all(provider)
        if cleared:
            self.events.record("cooldown", f"Manually cleared all cooldowns ({', '.join(cleared)})")
        return cleared

    def usage_stats(self, provider: str | None = None) -> dict[str, Any]:
        """返回今日与近 7 天按提供方汇总的请求成败与 Token 用量及当前冷却快照。"""
        return {
            **self.stats.snapshot(provider),
            "cooldowns_seconds": self.cooldowns.snapshot(provider),
        }

    def close(self) -> None:
        """关闭所有受管理提供方的长驻子进程与临时资源，并触发一次过期会话清理。"""
        self.codex_login.close()
        targets: list[Any] = []
        if self._static_agy is not None:
            targets.append(self._static_agy)
        with self._agy_lock:
            targets.extend(entry[1] for entry in self._agy_providers.values())
        for target in targets:
            close_fn = getattr(target, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        try:
            self.cleanup_agy_sessions()
        except Exception:
            pass

    def agy_authorized(self, name: str) -> None:
        self.health.invalidate(agy_cooldown_key(name), confirming=True)
        self._close_agy_profile_process(name, force=False, evict=True)
        self.events.record("profile", f"AGY authorization finished for '{name}', awaiting /usage")

    def _login_completed(self, profile: CodexProfile) -> None:
        self.health.observe_login(codex_cooldown_key(profile.name), True)
        self.events.record("profile", f"Completed official Codex login for '{profile.name}'")

    def start_codex_login(self, name: str, session: str) -> dict:
        # Serialize with both panel and channel-API profile deletion.
        with self._settings_lock:
            profile = self._require_profile_store().get_profile(name)
            return self.codex_login.start(profile, session)

    def _require_profile_store(self) -> CodexProfileStore:
        if self.profile_store is None:
            raise ProviderConfigurationError(
                "Codex profile storage is disabled; configure STATE_DIR or CODEX_PROFILES_DIR.",
                provider="codex",
            )
        return self.profile_store

    def _profile_cache_path(self, profile_name: str):
        if self._state_dir is None:
            return None
        return self._state_dir / f"codex-models-{profile_name}.json"

    def _get_or_create_codex_provider(self, profile: CodexProfile) -> Any:
        cache_key = (str(profile.codex_home), profile.created_at)
        with self._codex_lock:
            cached = self._codex_providers.get(profile.name)
            if cached is not None and cached[0] == cache_key:
                return cached[1]
            if cached is not None:
                # Profile 被其他进程删除后同名重建时，清理旧实例残留的内存冷却状态。
                self.cooldowns.clear(codex_cooldown_key(profile.name))
            self.health.bind(codex_cooldown_key(profile.name), profile.created_at)
            if self._codex_factory is not None:
                instance = self._codex_factory(profile)
            else:
                instance = CodexProvider(
                    cli_path=self.settings.codex_cli_path,
                    codex_home=profile.codex_home,
                    text_timeout_seconds=self.settings.codex_text_timeout_seconds,
                    image_timeout_seconds=self.settings.codex_image_timeout_seconds,
                    fallback_models=self.settings.codex_fallback_models,
                    cache_path=self._profile_cache_path(profile.name),
                )
            self._codex_providers[profile.name] = (cache_key, instance)
            return instance

    def _validate_requested_profile(self, codex_profile: str | None) -> str | None:
        if codex_profile is None or not codex_profile.strip():
            return None
        if self.profile_store is None:
            raise BadRequestError(
                "X-Codex-Profile is unavailable when Codex profiles are disabled.",
                param="X-Codex-Profile",
            )
        normalized = normalize_profile_name(codex_profile, param="X-Codex-Profile")
        profile = self.profile_store.get_profile(normalized, param="X-Codex-Profile")
        if not profile.codex_home.is_dir():
            raise NotFoundError(
                f"Codex profile '{normalized}' directory is missing on disk; recreate it first.",
                param="X-Codex-Profile",
                code="codex_profile_not_found",
            )
        return normalized

    def _resolve_codex_target(self, requested_profile: str | None) -> tuple[str | None, Any, str]:
        if self._static_codex is not None:
            return None, self._static_codex, "codex"
        store = self._require_profile_store()
        if requested_profile is not None:
            profile = store.get_profile(requested_profile, param="X-Codex-Profile")
            if not profile.codex_home.is_dir():
                raise NotFoundError(
                    f"Codex profile '{requested_profile}' directory is missing on disk; recreate it first.",
                    param="X-Codex-Profile",
                    code="codex_profile_not_found",
                )
        else:
            profile = store.get_active_profile()
            if profile is None:
                raise ProviderConfigurationError(
                    "No active Codex profile is selected. Create and activate one manually via "
                    "`codex-agy-api profiles` or `POST /codex/v1/profiles` first.",
                    provider="codex",
                )
        return profile.name, self._get_or_create_codex_provider(profile), codex_cooldown_key(profile.name)

    def _require_agy_profile_store(self) -> AgyProfileStore:
        if not self.agy_profiles_supported:
            raise BadRequestError(windows_isolation_unsupported_message(), code="agy_profiles_unsupported")
        if self.agy_profile_store is None:
            raise ProviderConfigurationError(
                "AGY profile storage is disabled; configure STATE_DIR or AGY_PROFILES_DIR.",
                provider="agy",
            )
        return self.agy_profile_store

    def _get_agy_tracker(self, profile: AgyProfile) -> AgySessionTracker:
        with self._agy_lock:
            existing = self._agy_trackers.get(profile.name)
            if existing is not None:
                return existing
            tracker = AgySessionTracker(
                app_data_dir=profile.app_data_dir,
                state_file=(self._state_dir / f"agy-sessions-{profile.name}.json") if self._state_dir else None,
                retention_hours=self.settings.agy_conversation_retention_hours,
                clock=self._clock,
            )
            self._agy_trackers[profile.name] = tracker
            return tracker

    def _close_provider_if_idle(self, instance: Any, *, force: bool = False) -> None:
        active_fn = getattr(instance, "active_acp_sessions", None)
        if not force and callable(active_fn) and int(active_fn()) > 0:
            return
        close_fn = getattr(instance, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    def _evict_idle_agy_providers_locked(self, *, keep_name: str, reserve_for_keep: bool = True) -> None:
        limit = self._acp_limit()
        running: list[tuple[float, str, Any]] = []
        keep_is_running = False
        for name, (_key, inst, last_used) in self._agy_providers.items():
            is_run = getattr(inst, "is_acp_running", None)
            if callable(is_run) and bool(is_run()):
                if name == keep_name:
                    keep_is_running = True
                running.append((last_used, name, inst))
        effective_count = len(running) + (1 if reserve_for_keep and not keep_is_running else 0)
        if effective_count <= limit:
            return
        running.sort(key=lambda item: item[0])
        to_drop = effective_count - limit
        for _ts, name, inst in running:
            if to_drop <= 0:
                break
            if name == keep_name:
                continue
            active_fn = getattr(inst, "active_acp_sessions", None)
            if callable(active_fn) and int(active_fn()) > 0:
                continue
            self._close_provider_if_idle(inst, force=False)
            to_drop -= 1

    def _get_or_create_agy_provider(self, profile: AgyProfile, *, evict_others: bool = True) -> Any:
        cache_key = (str(profile.home_dir), profile.created_at, profile.proxy_url)
        tracker = self._get_agy_tracker(profile)
        now_mono = time.monotonic()
        with self._agy_lock:
            cached = self._agy_providers.get(profile.name)
            if cached is not None and cached[0] == cache_key:
                self._agy_providers[profile.name] = (cached[0], cached[1], now_mono if evict_others else cached[2])
                if evict_others:
                    self._evict_idle_agy_providers_locked(keep_name=profile.name)
                return cached[1]
            if cached is not None:
                old_key, old_inst, _ = cached
                self._close_provider_if_idle(old_inst, force=True)
                if old_key[:2] != cache_key[:2]:
                    self.cooldowns.clear_account(agy_cooldown_key(profile.name))
            self.health.bind(agy_cooldown_key(profile.name), profile.created_at)
            if self._agy_factory is not None:
                instance = self._agy_factory(profile)
            else:
                instance = self._build_agy_provider(profile=profile, tracker=tracker)
            self._agy_providers[profile.name] = (cache_key, instance, now_mono)
            if evict_others:
                self._evict_idle_agy_providers_locked(keep_name=profile.name)
            return instance

    def _validate_requested_agy_profile(self, agy_profile: str | None) -> str | None:
        if agy_profile is None or not agy_profile.strip():
            return None
        if not self.agy_profiles_supported:
            raise BadRequestError(
                windows_isolation_unsupported_message(),
                param="X-Agy-Profile",
                code="agy_profiles_unsupported",
            )
        if self.agy_profile_store is None:
            raise BadRequestError(
                "X-Agy-Profile is unavailable when AGY profiles are disabled.",
                param="X-Agy-Profile",
            )
        normalized = normalize_agy_profile_name(agy_profile, param="X-Agy-Profile")
        profile = self.agy_profile_store.get_profile(normalized, param="X-Agy-Profile")
        if not profile.home_dir.is_dir():
            raise NotFoundError(
                f"AGY profile '{normalized}' directory is missing on disk; recreate it first.",
                param="X-Agy-Profile",
                code="agy_profile_not_found",
            )
        return normalized

    def _resolve_agy_target(
        self, requested_profile: str | None, *, evict_others: bool = True
    ) -> tuple[str | None, Any, str]:
        if self._static_agy is not None:
            return None, self._static_agy, "agy"
        store = self._require_agy_profile_store()
        if requested_profile is not None:
            profile = store.get_profile(requested_profile, param="X-Agy-Profile")
            if not profile.home_dir.is_dir():
                raise NotFoundError(
                    f"AGY profile '{requested_profile}' directory is missing on disk; recreate it first.",
                    param="X-Agy-Profile",
                    code="agy_profile_not_found",
                )
        else:
            profile = self._preview_profile("agy", store)
            if profile is None:
                raise ProviderConfigurationError(
                    "No active AGY profile is selected. Create and activate one manually via "
                    "`codex-agy-api agy-profiles` or `POST /agy/v1/profiles` first.",
                    provider="agy",
                )
        return (
            profile.name,
            self._get_or_create_agy_provider(profile, evict_others=evict_others),
            agy_cooldown_key(profile.name),
        )

    def _run_login_probe(self, provider: str, profile: CodexProfile | AgyProfile, revision: int) -> None:
        key = f"{provider}:{profile.name}"
        result: bool | None = None
        timed_out = False
        try:
            if isinstance(profile, CodexProfile):
                with self._probe_slots:
                    target = self._get_or_create_codex_provider(profile)
                    if isinstance(target, CodexProvider):
                        result = bool(self._codex_status(profile))
                    else:
                        result = bool(target.is_available())
            else:
                target = self._get_or_create_agy_provider(profile, evict_others=False)
                usage = target.get_usage(force_refresh=True)
                self.health.observe_usage(key, usage, revision=revision)
        except TimeoutError:
            timed_out = True
        except Exception:
            # 探测失败（例如瞬时网络异常）不作为掉登录证据。
            pass
        finally:
            self.health.end_login_check(key, revision, result, timed_out=timed_out)

    def _check_login(self, provider: str, profile: CodexProfile | AgyProfile, *, paused_only: bool = False) -> bool:
        key = f"{provider}:{profile.name}"
        self.health.bind(key, profile.created_at)
        if self.account_state(key) == "logging_in" or (provider == "agy" and not self.health.has_history(key)):
            return False
        revision = self.health.begin_login_check(key, paused_only=paused_only)
        if revision is None:
            return False
        self._run_login_probe(provider, profile, revision)
        return True

    def _schedule_login_check(self, provider: str, profile: CodexProfile | AgyProfile) -> bool:
        """在后台异步复检掉登录账号，避免在并发槽位内阻塞健康请求。"""
        key = f"{provider}:{profile.name}"
        self.health.bind(key, profile.created_at)
        if self.account_state(key) == "logging_in" or (provider == "agy" and not self.health.has_history(key)):
            return False
        revision = self.health.begin_login_check(key, paused_only=True)
        if revision is None:
            return False
        worker = Thread(
            target=self._run_login_probe,
            args=(provider, profile, revision),
            daemon=True,
            name=f"login-recheck-{provider}-{profile.name}",
        )
        try:
            worker.start()
        except RuntimeError:
            self.health.end_login_check(key, revision, None)
            return False
        return True

    def _recheck_login_profiles(self, provider: str, profiles: Sequence[CodexProfile | AgyProfile]) -> bool:
        if not profiles:
            return False
        if len(profiles) == 1:
            return self._check_login(provider, profiles[0], paused_only=True)
        with ThreadPoolExecutor(max_workers=min(3, len(profiles))) as pool:
            # 必须先收集全部并发结果，避免 any() 短路导致 pool.map 取消其余账号的复检任务。
            return any(list(pool.map(lambda item: self._check_login(provider, item, paused_only=True), profiles)))

    def _targets(
        self, provider: str, pinned: str | None, attempts: list[dict[str, Any]], model: str, *, image: bool = False,
    ) -> Iterator[tuple[str | None, Any, str]]:
        """Reserve one turn at a time. No CLI or network work runs while holding the cursor lock."""
        is_codex = provider == "codex"
        store = self.profile_store if is_codex else self.agy_profile_store
        group = self._quota_group(provider, model)

        def cooling(name: str | None, key: str) -> bool:
            remaining = self.cooldowns.remaining_for(key, group)
            if remaining <= 0:
                return False
            attempts.append(self._build_attempt(provider, name, status="cooldown_skipped", retry_after=round(remaining, 1)))
            return True

        with self._settings_lock:
            rotation = self._rotations[provider]
        if pinned or store is None or not rotation.enabled:
            if is_codex:
                name, target, key = self._resolve_codex_target(pinned)
            else:
                name, target, key = self._resolve_agy_target(pinned, evict_others=not image)
            if not cooling(name, key):
                yield name, target, key
            return

        seen: set[str] = set()
        synced_recheck_done = False
        while True:
            profiles = store.list_profiles()
            picked_profile: CodexProfile | AgyProfile | None = None
            picked_key = ""
            deferred_login: list[CodexProfile | AgyProfile] = []
            skipped_this_pass: list[tuple[str, str, float | None]] = []
            with self._settings_lock:
                members = rotation.ordered(profiles)
                if not members:
                    if attempts:
                        break
                    raise ProviderConfigurationError(
                        f"No selected {provider} profiles remain. Update rotation in the panel.", provider=provider
                    )
                for profile in members:
                    name = profile.name
                    if name in seen:
                        continue
                    key = f"{provider}:{name}"
                    reason = self.health.reason(key)
                    if reason:
                        if reason == "login":
                            deferred_login.append(profile)
                        skipped_this_pass.append((name, reason, None))
                        continue
                    remaining = self.cooldowns.remaining_for(key, group)
                    if remaining > 0:
                        skipped_this_pass.append((name, "cooldown_skipped", round(remaining, 1)))
                        continue
                    picked_profile = profile
                    picked_key = key
                    rotation.last = name
                    break
                if picked_profile is not None:
                    for skip_name, skip_status, skip_retry in skipped_this_pass:
                        seen.add(skip_name)
                        attempts.append(self._build_attempt(provider, skip_name, status=skip_status, retry_after=skip_retry))
                    seen.add(picked_profile.name)

            if picked_profile is not None:
                # 存在健康账号时仅在后台异步触发掉登录复检，绝不阻塞当前用户请求。
                for item in deferred_login:
                    self._schedule_login_check(provider, item)
                if is_codex:
                    target = self._get_or_create_codex_provider(picked_profile)  # type: ignore[arg-type]
                else:
                    target = self._get_or_create_agy_provider(picked_profile, evict_others=not image)  # type: ignore[arg-type]
                yield picked_profile.name, target, picked_key
                continue

            # 仅当全池无任何可用账号时，才同步并行复检一次到期的掉登录账号，尽量恢复可用性。
            if not synced_recheck_done and deferred_login:
                synced_recheck_done = True
                if self._recheck_login_profiles(provider, deferred_login):
                    continue

            for skip_name, skip_status, skip_retry in skipped_this_pass:
                seen.add(skip_name)
                attempts.append(self._build_attempt(provider, skip_name, status=skip_status, retry_after=skip_retry))
            break

    def _account_failure(
        self, provider: str, profile: str | None, key: str, exc: Exception,
        attempts: list[dict[str, Any]] | None = None, *, pinned: str | None = None,
    ) -> bool:
        """Record account-specific failures. Never replay a timeout or a partially delivered stream."""
        rotating = bool(profile and self._rotations[provider].enabled)
        if isinstance(exc, ProviderVerificationRequiredError):
            reason = "verification"
        elif isinstance(exc, ProviderAuthenticationError):
            reason = "login"
        elif rotating and isinstance(exc, (ProviderTransientError, ProviderTimeoutError)):
            reason = "temporary"
        else:
            return False
        self.health.pause(key, reason)
        if not rotating:
            return False
        self.events.record("profile", f"Paused '{key}' in rotation ({reason})", level="warning")
        if attempts is None or pinned or isinstance(exc, ProviderTimeoutError):
            return False
        attempts.append(self._build_attempt(provider, profile, status=reason))
        return True

    def _mark_quota(
        self, provider: str, model: str, profile: str | None, target: Any, key: str,
        exc: ProviderQuotaExceededError, attempts: list[dict[str, Any]] | None,
    ) -> None:
        self.resources.quota(key)
        retry_after = self._resolve_quota_retry_after(provider, target, model, exc.retry_after_seconds, key)
        quota_key = self.cooldowns.quota_key(key, self._quota_group(provider, model))
        seconds = self.cooldowns.mark_exhausted(quota_key, retry_after)
        self.events.record("failover", f"'{quota_key}' quota exhausted, cooldown {seconds:.1f}s", level="warning")
        if attempts is not None:
            self.stats.record(key, success=False)
            attempts.append(self._build_attempt(provider, profile, status="quota_exhausted", retry_after=round(seconds, 1)))

    def _exhausted(self, attempts: list[dict[str, Any]], provider: str, model: str) -> Exception:
        limited = [a for a in attempts if a["status"] in ("quota_exhausted", "cooldown_skipped")]
        if limited:
            group = self._quota_group(provider, model)
            keys = [f"{provider}:{a['profile']}" if a.get("profile") else provider for a in limited]
            tried = ", ".join(_format_attempt_label(item) for item in attempts)
            return ProviderQuotaExceededError(
                f"All eligible accounts exhausted quota ({tried}).", provider=provider,
                retry_after_seconds=min(self.cooldowns.remaining_for(key, group) for key in keys),
            )
        reasons = {a["status"] for a in attempts}
        if "temporary" in reasons:
            return ProviderTransientError(f"No healthy {provider} accounts. Retry shortly.", provider=provider)
        if "verification" in reasons:
            return ProviderVerificationRequiredError("Account verification required. Check the panel.", provider=provider)
        return ProviderAuthenticationError(f"No authenticated {provider} accounts. Check the panel.", provider=provider)

    def _codex_status(self, profile: CodexProfile) -> str | None:
        return check_codex_login_status(
            codex_home=profile.codex_home, cli_path=self.settings.codex_cli_path, raise_probe_errors=True,
        )

    def _probe_profile_status(self, profile: CodexProfile, *, check_login: bool) -> CodexProfileStatus:
        logged_in: bool | None = None
        login_status: str | None = None
        if check_login and profile.name not in self.active_logins("codex"):
            key = codex_cooldown_key(profile.name)
            self.health.bind(key, profile.created_at)
            revision = self.health.revision(key)
            try:
                with self._probe_slots:
                    login_status = self._codex_status(profile) if profile.codex_home.is_dir() else None
                logged_in = bool(login_status)
            except OSError as exc:
                self.health.observe_login(key, None, revision=revision, timed_out=isinstance(exc, TimeoutError))
            else:
                self.health.observe_login(key, logged_in, revision=revision)
        remaining = round(self.cooldowns.remaining(codex_cooldown_key(profile.name)), 1)
        return CodexProfileStatus(
            profile=profile,
            logged_in=logged_in,
            login_status=login_status,
            cooldown_seconds=remaining,
        )

    def list_codex_profiles(self, *, check_login: bool = False, refresh_stale: bool = False) -> tuple[str | None, list[CodexProfileStatus]]:
        store = self._require_profile_store()
        profiles = store.list_profiles()
        active = store.get_active_profile()

        def inspect_profile(item: CodexProfile) -> CodexProfileStatus:
            if refresh_stale and not check_login:
                self._check_login("codex", item)
            return self._probe_profile_status(item, check_login=check_login)

        if (check_login or refresh_stale) and len(profiles) > 1:
            with ThreadPoolExecutor(max_workers=3, thread_name_prefix="profile-status") as pool:
                statuses = list(pool.map(inspect_profile, profiles))
        else:
            statuses = [inspect_profile(item) for item in profiles]
        return active.name if active else None, statuses

    def create_codex_profile(self, name: str, *, activate: bool = False) -> CodexProfileStatus:
        store = self._require_profile_store()
        profile = store.create_profile(name, activate=activate)
        self.health.bind(codex_cooldown_key(profile.name), profile.created_at)
        self.events.record("profile", f"Created Codex profile '{profile.name}'" + (" (activated)" if activate else ""))
        return self._probe_profile_status(profile, check_login=False)

    def activate_codex_profile(self, name: str) -> CodexProfileStatus:
        store = self._require_profile_store()
        profile = store.activate_profile(name)
        self.events.record("profile", f"Activated Codex profile '{profile.name}'")
        return self._probe_profile_status(profile, check_login=False)

    def deactivate_codex_profile(self) -> None:
        store = self._require_profile_store()
        store.deactivate_profile()
        self.events.record("profile", "Deactivated active Codex profile")

    def activate_next_codex_profile(self) -> tuple[CodexProfileStatus, str | None]:
        """仅由用户手动触发：切换到下一个不在配额冷却中的 Codex Profile（Codex 无 `/usage` 百分比）。"""
        store = self._require_profile_store()
        profiles = store.list_profiles()
        active = store.get_active_profile()
        prev_name = active.name if active is not None else None
        candidates = [item for item in profiles if item.name != prev_name]
        if not candidates:
            raise ConflictError("No other Codex profile is available to switch to.", code="no_available_profile")
        if prev_name is not None:
            names = [item.name for item in profiles]
            pivot = names.index(prev_name) if prev_name in names else -1
            if pivot >= 0:
                candidates = [*profiles[pivot + 1 :], *profiles[:pivot]]
        for item in candidates:
            if not item.codex_home.is_dir():
                continue
            if self.cooldowns.remaining(codex_cooldown_key(item.name)) > 0:
                continue
            activated = self.activate_codex_profile(item.name)
            return activated, prev_name
        raise ConflictError(
            "All other Codex profiles are currently in quota cooldown or missing on disk.",
            code="no_available_profile",
        )

    def _guard_delete_locked(self, provider: str, name: str, profiles: Sequence[_ProfileT], force: bool) -> None:
        rotation = self._rotations[provider]
        selected = {p.name: p.created_at for p in rotation.ordered(profiles)}
        if not rotation.enabled or name not in selected:
            return
        if len(selected) == 1:
            raise ConflictError("请先停用轮询或添加其他成员，再删除最后一个轮询账号。", code="last_rotation_member")
        if not force:
            raise ConflictError("该账号正在轮询，请先移出轮询或确认强制删除。", code="profile_in_rotation")
        # Save the opt-out before removing a directory. On write failure the profile stays intact.
        selected.pop(name)
        self._update_overrides_locked(**{f"{provider}_rotation": {"enabled": True, "members": selected}})
        self._rotations[provider] = _ProfileRotation(True, selected, rotation.last)

    def delete_codex_profile(self, name: str, *, force: bool = False) -> CodexProfile:
        store = self._require_profile_store()
        with self._settings_lock:
            normalized = normalize_profile_name(name)
            self.codex_login.before_delete(normalized)
            self._guard_delete_locked("codex", normalized, store.list_profiles(), force)
            removed = store.delete_profile(name, force=force)
        self.health.forget(codex_cooldown_key(removed.name))
        with self._codex_lock:
            self._codex_providers.pop(removed.name, None)
        cache_path = self._profile_cache_path(removed.name)
        if cache_path is not None:
            cache_path.unlink(missing_ok=True)
        self.cooldowns.clear(codex_cooldown_key(removed.name))
        self.events.record("profile", f"Deleted Codex profile '{removed.name}'")
        return removed

    def _probe_agy_profile_status(
        self,
        profile: AgyProfile,
        *,
        include_usage: bool = False,
        force_usage: bool = False,
    ) -> AgyProfileStatus:
        with self._agy_lock:
            cached = self._agy_providers.get(profile.name)
            inst = cached[1] if cached is not None else None
        acp_running = bool(getattr(inst, "is_acp_running", lambda: False)()) if inst is not None else False
        usage: dict[str, Any] | None = None
        if include_usage:
            # 读取 `/usage` 走短命 CLI 进程，不启动 ACP，因此不应驱逐其他活跃 Profile 的长驻进程。
            target = self._get_or_create_agy_provider(profile, evict_others=False)
            usage = self._read_agy_usage(agy_cooldown_key(profile.name), target, force_refresh=force_usage)
        elif inst is not None:
            cached_usage = getattr(inst, "_usage_cache", None)
            if isinstance(cached_usage, dict):
                usage = {**cached_usage, "cached": True}
        remaining = round(self.cooldowns.remaining_for(agy_cooldown_key(profile.name)), 1)
        return AgyProfileStatus(
            profile=profile,
            cooldown_seconds=remaining,
            cooldown_groups=self.cooldowns.group_timers(agy_cooldown_key(profile.name)),
            acp_running=acp_running,
            usage=usage,
        )

    def list_agy_profiles(
        self,
        *,
        include_usage: bool = False,
        force_usage: bool = False,
    ) -> tuple[str | None, list[AgyProfileStatus]]:
        store = self._require_agy_profile_store()
        profiles = store.list_profiles()
        active = store.get_active_profile()
        return (
            active.name if active else None,
            [self._probe_agy_profile_status(item, include_usage=include_usage, force_usage=force_usage) for item in profiles],
        )

    def create_agy_profile(self, name: str, *, activate: bool = False, proxy_url: str = "") -> AgyProfileStatus:
        store = self._require_agy_profile_store()
        prev_active = store.get_active_profile() if activate else None
        profile = store.create_profile(name, activate=activate, proxy_url=proxy_url)
        self.health.bind(agy_cooldown_key(profile.name), profile.created_at)
        if prev_active is not None and prev_active.name != profile.name:
            self._close_agy_profile_process(prev_active.name, force=False)
        self.events.record("profile", f"Created AGY profile '{profile.name}'" + (" (activated)" if activate else ""))
        return self._probe_agy_profile_status(profile)

    def _close_agy_profile_process(self, name: str, *, force: bool, evict: bool = False) -> None:
        with self._agy_lock:
            cached = self._agy_providers.pop(name, None) if evict else self._agy_providers.get(name)
        if cached is not None:
            self._close_provider_if_idle(cached[1], force=force)

    def activate_agy_profile(self, name: str) -> AgyProfileStatus:
        store = self._require_agy_profile_store()
        prev = store.get_active_profile()
        profile = store.activate_profile(name)
        if prev is not None and prev.name != profile.name:
            self._close_agy_profile_process(prev.name, force=False)
        self.events.record("profile", f"Activated AGY profile '{profile.name}'")
        return self._probe_agy_profile_status(profile)

    def _pick_best_agy_candidate(
        self,
        candidates: list[AgyProfile],
        *,
        group: str,
        query_usage: bool,
        force_usage: bool,
    ) -> tuple[AgyProfileStatus, AgyUsageScore] | None:
        if query_usage and len(candidates) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(candidates)), thread_name_prefix="agy-usage") as pool:
                statuses = list(
                    pool.map(
                        lambda item: self._probe_agy_profile_status(
                            item, include_usage=True, force_usage=force_usage
                        ),
                        candidates,
                    )
                )
        else:
            statuses = [
                self._probe_agy_profile_status(item, include_usage=query_usage, force_usage=force_usage)
                for item in candidates
            ]
        best: tuple[AgyProfileStatus, AgyUsageScore] | None = None
        for status in statuses:
            key = agy_cooldown_key(status.profile.name)
            choices = ("gemini", "claude") if group == "all" else (group,)
            score = max(
                (candidate for part in choices
                 if not self.cooldowns.remaining_for(key, "claude_gpt" if part == "claude" else part)
                 and (candidate := score_agy_usage(status.usage, group=part)) is not None),
                key=lambda candidate: candidate.sort_key, default=None,
            )
            if score is None:
                continue
            if best is None:
                best = (status, score)
                continue
            # 优先剩余比例更高；分数完全相同时按名称字典序稳定选取。
            if score.sort_key > best[1].sort_key or (
                score.sort_key == best[1].sort_key and status.profile.name < best[0].profile.name
            ):
                best = (status, score)
        return best

    def activate_best_agy_profile(
        self,
        *,
        group: str = "all",
        force_refresh: bool = False,
    ) -> tuple[AgyProfileStatus, str | None, AgyUsageScore, bool]:
        """仅由用户手动触发：优先基于缓存（无可用时自动刷新 `/usage`）切到目标分组余量最高的 AGY Profile。"""
        store = self._require_agy_profile_store()
        group_filter = normalize_agy_usage_group(group)
        profiles = store.list_profiles()
        active = store.get_active_profile()
        prev_name = active.name if active is not None else None
        others = [item for item in profiles if item.name != prev_name and item.home_dir.is_dir()]
        if not others:
            raise ConflictError("No other AGY profile is available to switch to.", code="no_available_profile")
        scope = {"all": "", "gemini": "gemini", "claude": "claude_gpt"}[group_filter]
        candidates = [item for item in others if not self.cooldowns.remaining_for(agy_cooldown_key(item.name), scope)]
        if not candidates:
            raise ConflictError("All other AGY profiles are currently in quota cooldown.", code="no_available_profile")

        refreshed = False
        chosen: tuple[AgyProfileStatus, AgyUsageScore] | None = None
        if not force_refresh:
            chosen = self._pick_best_agy_candidate(candidates, group=group_filter, query_usage=False, force_usage=False)
        if chosen is None:
            refreshed = True
            chosen = self._pick_best_agy_candidate(candidates, group=group_filter, query_usage=True, force_usage=True)
        if chosen is None:
            raise ConflictError(
                f"No other AGY profile has remaining quota for group '{group_filter}'.",
                code="no_available_profile",
            )
        target_status, best_score = chosen
        activated = self.activate_agy_profile(target_status.profile.name)
        return activated, prev_name, best_score, refreshed

    def deactivate_agy_profile(self) -> None:
        store = self._require_agy_profile_store()
        prev = store.get_active_profile()
        store.deactivate_profile()
        if prev is not None:
            self._close_agy_profile_process(prev.name, force=False)
        self.events.record("profile", "Deactivated active AGY profile")

    def resume_verified_agy(self, name: str) -> dict[str, str]:
        profile = self._require_agy_profile_store().get_profile(name)
        key = agy_cooldown_key(profile.name)
        if self.health.reason(key) != "verification":
            raise ConflictError("该账号没有待处理的验证。", code="verification_not_pending")
        self._close_agy_profile_process(profile.name, force=False)
        self.health.forget(key, clear_history=False)
        self.events.record("profile", f"Operator confirmed verification for '{key}'")
        return {"resumed": profile.name}

    def set_agy_profile_proxy(self, name: str, proxy_url: str) -> AgyProfileStatus:
        store = self._require_agy_profile_store()
        profile = store.set_proxy(name, proxy_url)
        self.health.invalidate(agy_cooldown_key(profile.name))
        self._close_agy_profile_process(profile.name, force=True, evict=True)
        self.events.record(
            "profile",
            f"Updated proxy for AGY profile '{profile.name}' ({profile.masked_proxy or 'direct'})",
        )
        return self._probe_agy_profile_status(profile)

    def test_agy_profile_proxy(self, name: str) -> dict[str, Any]:
        store = self._require_agy_profile_store()
        profile = store.get_profile(name)
        return test_proxy_connectivity(profile.proxy_url)

    def delete_agy_profile(self, name: str, *, force: bool = False) -> AgyProfile:
        store = self._require_agy_profile_store()
        with self._settings_lock:
            target = store.get_profile(name)
            self._guard_delete_locked("agy", target.name, store.list_profiles(), force)
            if target.active and not force:
                raise ConflictError("Switch or deactivate this AGY profile first.", code="agy_profile_active")
            self._close_agy_profile_process(target.name, force=True, evict=True)
            removed = store.delete_profile(name, force=force)
        self.health.forget(agy_cooldown_key(removed.name))
        with self._agy_lock:
            self._agy_trackers.pop(removed.name, None)
        if self._state_dir is not None:
            (self._state_dir / f"agy-sessions-{removed.name}.json").unlink(missing_ok=True)
        self.cooldowns.clear_account(agy_cooldown_key(removed.name))
        self.events.record("profile", f"Deleted AGY profile '{removed.name}'")
        return removed

    def skip_agy_usage(self, key: str) -> bool:
        return not self.health.has_history(key) or self.account_state(key) in ("logging_in", "verification")

    def get_agy_usage(self, *, agy_profile: str | None = None, force_refresh: bool = False,
                      automatic: bool = False) -> dict[str, Any]:
        requested = self._validate_requested_agy_profile(agy_profile)
        profile_name, target, _ = self._resolve_agy_target(requested, evict_others=False)
        key = agy_cooldown_key(profile_name)
        if automatic and self.skip_agy_usage(key):
            return {"profile": profile_name, "ok": False, "groups": [], "skipped": True,
                    "state": self.account_state(key)}
        result = self._read_agy_usage(key, target, force_refresh=force_refresh)
        return {**result, "profile": profile_name, "state": self.account_state(key)}

    def _read_agy_usage(self, key: str, target: Any, *, force_refresh: bool) -> dict[str, Any]:
        revision = self.health.revision(key)
        get_usage = getattr(target, "get_usage", None)
        try:
            if callable(get_usage):
                result = get_usage(force_refresh=force_refresh)
            else:
                result = {"ok": False, "error": "AGY usage probe is unavailable", "groups": []}
        except TimeoutError:
            result = {"ok": False, "timed_out": True, "error": "AGY usage timed out", "groups": []}
        except Exception:
            self.health.observe_login(key, None, revision=revision)
            raise
        self.health.observe_usage(key, result, revision=revision)
        return result

    def _resolve_quota_retry_after(
        self,
        provider_name: str,
        target: Any,
        chosen_model: str,
        raw_retry_after: float | None,
        key: str,
    ) -> float | None:
        if raw_retry_after is not None:
            return raw_retry_after
        # This is a response to a real upstream quota rejection. The reset
        # deadline is needed even when the CLI login predates gateway history.
        if provider_name == "agy":
            get_usage_fn = getattr(target, "get_usage", None)
            if callable(get_usage_fn):
                try:
                    usage = self._read_agy_usage(key, target, force_refresh=True)
                    return AgyProvider.extract_exhausted_reset_seconds(
                        usage, model=normalize_agy_model_name(chosen_model, self.settings.agy_model_aliases)
                    )
                except Exception:
                    return None
        return None

    def _default_model(self, provider: str, capability: Capability) -> str:
        if provider == "codex":
            return (
                self.settings.codex_default_text_model
                if capability == "text"
                else self.settings.codex_default_image_model
            )
        return (
            self.settings.agy_default_text_model
            if capability == "text"
            else self.settings.agy_default_image_model
        )

    def resolve_model(self, provider: str, capability: Capability, model: str | None) -> str:
        """The caller chooses one channel. Model IDs can never select another one."""
        if provider not in VALID_PROVIDERS:
            raise BadRequestError("Unknown API channel.", param="provider")
        raw = (model or "").strip()
        if raw and not _MODEL_NAME_PATTERN.fullmatch(raw):
            raise BadRequestError("model contains invalid characters", param="model")
        if "/" in raw:
            prefix, raw = raw.split("/", 1)
            if prefix.lower() != provider or not raw or "/" in raw:
                raise BadRequestError(f"Expected a model for the {provider} channel.", param="model")
        aliases = _TEXT_ALIAS_MODELS if capability == "text" else _IMAGE_ALIAS_MODELS
        return self._default_model(provider, capability) if not raw or raw.lower() in aliases else raw

    def _selected_profile(self, provider: str, codex_profile: str | None, agy_profile: str | None) -> str | None:
        if provider == "codex":
            if agy_profile:
                raise BadRequestError("X-Agy-Profile is only valid on the AGY channel.", param="X-Agy-Profile")
            return self._validate_requested_profile(codex_profile)
        if codex_profile:
            raise BadRequestError("X-Codex-Profile is only valid on the Codex channel.", param="X-Codex-Profile")
        return self._validate_requested_agy_profile(agy_profile)

    @staticmethod
    def _pool_ready(rotation: dict[str, Any], active: str | None) -> bool:
        if rotation["enabled"]:
            return bool(rotation["available"])
        return rotation["states"].get(active) == "verified"

    def readiness(self, *, include_rotation: bool = False) -> dict[str, Any]:
        rotations: dict[str, Any] = {}
        active_profile_name = agy_active_profile = None
        profiles_count = agy_profiles_count = None
        codex_ready = agy_ready = False
        if self._static_codex is not None:
            codex_ready = bool(self._static_codex.is_available()) and not self.cooldowns.remaining_for("codex")
        elif self.profile_store is not None:
            profiles = self.profile_store.list_profiles()
            profiles_count = len(profiles)
            active = self.profile_store.get_active_profile()
            active_profile_name = active.name if active else None
            rotation = self._rotations["codex"]
            members = rotation.ordered(profiles) if rotation.enabled else ([active] if active else [])
            if members:
                with ThreadPoolExecutor(max_workers=min(3, len(members))) as pool:
                    list(pool.map(lambda profile: self._check_login("codex", profile), members))
            rotations["codex"] = self.rotation_status("codex", profiles)
            codex_ready = self._pool_ready(rotations["codex"], active_profile_name)

        if self._static_agy is not None:
            agy_ready = (self.health.state("agy") == "verified" and bool(self._static_agy.is_available())
                         and not self.cooldowns.remaining_for("agy"))
            acp_count = int(bool(getattr(self._static_agy, "is_acp_running", lambda: False)()))
        else:
            with self._agy_lock:
                acp_count = sum(bool(getattr(instance, "is_acp_running", lambda: False)())
                                for _, instance, _ in self._agy_providers.values())
        if self.agy_profile_store is not None:
            agy_profiles = self.agy_profile_store.list_profiles()
            agy_profiles_count = len(agy_profiles)
            agy_active = self.agy_profile_store.get_active_profile()
            agy_active_profile = agy_active.name if agy_active else None
            rotations["agy"] = self.rotation_status("agy", agy_profiles)
            agy_ready = self._pool_ready(rotations["agy"], agy_active_profile)
        checks = {
            "codex": codex_ready,
            "agy": agy_ready,
            "auth_config": not self.settings.is_auth_misconfigured,
        }
        ready = checks["auth_config"] and any(
            checks[name] and self.settings.api_key_for(name) for name in VALID_PROVIDERS
        )
        payload: dict[str, Any] = {
            "status": "ready" if ready else "not_ready",
            "checks": checks,
            "cooldowns_seconds": self.cooldowns.snapshot(),
            "queues": {name: self.queue_stats(name) for name in self.gates},
        }
        if self.profile_store is not None:
            payload["codex"] = {
                "active_profile": active_profile_name,
                "profiles_count": profiles_count or 0,
            }
        agy_meta: dict[str, Any] = {
            "transport": self.settings.agy_transport,
            "profiles_supported": self.agy_profiles_supported,
            "profiles_enabled": self.agy_profile_store is not None,
            "acp_running": acp_count > 0,
            "acp_running_count": acp_count,
            "acp_configured_limit": self._acp_configured,
            "acp_limit": self._acp_limit(),
        }
        if self.agy_profile_store is not None:
            agy_meta["active_profile"] = agy_active_profile
            agy_meta["profiles_count"] = agy_profiles_count or 0
        payload["agy"] = agy_meta
        if include_rotation:
            payload["rotation"] = rotations
        return payload

    def list_models(
        self,
        *,
        provider: str | None = None,
        force_refresh: bool = False,
        codex_profile: str | None = None,
        agy_profile: str | None = None,
    ) -> tuple[list[ModelEntry], dict[str, dict[str, Any]]]:
        requested_profile = self._validate_requested_profile(codex_profile)
        requested_agy_profile = self._validate_requested_agy_profile(agy_profile)
        selected = list(VALID_PROVIDERS)
        selected.sort(key=lambda name: 0 if name == "codex" else 1)
        if provider:
            lowered = provider.strip().lower()
            if lowered not in VALID_PROVIDERS:
                raise BadRequestError("provider must be 'codex' or 'agy'", param="provider")
            selected = [lowered]

        entries: list[ModelEntry] = []
        meta: dict[str, dict[str, Any]] = {}
        for name in selected:
            if name == "codex" and self._static_codex is None:
                if requested_profile is not None:
                    profile_name, target, _ = self._resolve_codex_target(requested_profile)
                else:
                    active = self._preview_profile("codex", self.profile_store) if self.profile_store is not None else None
                    if active is None:
                        entries.extend(
                            ModelEntry(model_id=slug, display_name=slug, provider="codex")
                            for slug in self.settings.codex_fallback_models
                        )
                        meta["codex"] = {
                            "source": "fallback",
                            "stale": True,
                            "error": "No active Codex profile is selected",
                            "profile": None,
                        }
                        continue
                    profile_name = active.name
                    target = self._get_or_create_codex_provider(active)
                result: CatalogResult = target.list_models(force_refresh=force_refresh)
                entries.extend(result.models)
                meta["codex"] = {
                    "source": result.source,
                    "stale": result.stale,
                    "error": result.error,
                    "profile": profile_name,
                }
                continue
            if name == "agy" and self._static_agy is None:
                if requested_agy_profile is not None:
                    agy_pname, agy_target, _ = self._resolve_agy_target(requested_agy_profile, evict_others=False)
                else:
                    agy_active = self._preview_profile("agy", self.agy_profile_store) if self.agy_profile_store is not None else None
                    if agy_active is None:
                        entries.extend(
                            ModelEntry(model_id=slug, display_name=slug, provider="agy")
                            for slug in self.settings.agy_fallback_models
                        )
                        meta["agy"] = {
                            "source": "fallback",
                            "stale": True,
                            "error": "No active AGY profile is selected",
                            "profile": None,
                        }
                        continue
                    agy_pname = agy_active.name
                    agy_target = self._get_or_create_agy_provider(agy_active, evict_others=False)
                result = agy_target.list_models(force_refresh=force_refresh)
                entries.extend(result.models)
                meta["agy"] = {
                    "source": result.source,
                    "stale": result.stale,
                    "error": result.error,
                    "profile": agy_pname,
                }
                continue
            result = self.providers[name].list_models(force_refresh=force_refresh)
            entries.extend(result.models)
            meta[name] = {"source": result.source, "stale": result.stale, "error": result.error}
        return entries, meta

    @staticmethod
    def _build_attempt(provider_name: str, profile_name: str | None, **extra: Any) -> dict[str, Any]:
        entry: dict[str, Any] = {"provider": provider_name, **extra}
        if profile_name is not None:
            entry["profile"] = profile_name
        return entry

    def chat(
        self,
        *,
        messages: tuple[ChatMessage, ...],
        model: str | None = None,
        response_mode: ResponseMode = "text",
        json_schema: dict[str, Any] | None = None,
        tools: tuple[ToolDefinition, ...] = (),
        tool_choice: Any = "auto",
        parallel_tool_calls: bool = True,
        reasoning_effort: str | None = None,
        provider: str,
        codex_profile: str | None = None,
        agy_profile: str | None = None,
    ) -> ChatResult:
        chosen_model = self.resolve_model(provider, "text", model)
        requested_profile = self._selected_profile(provider, codex_profile, agy_profile)
        gate = self.gates[provider]["text"]
        attempts: list[dict[str, Any]] = []
        active_tools = tools_are_active(tools, tool_choice)
        custom_names = frozenset(tool.name for tool in tools if tool.kind == "custom")
        with gate.slot(attempts):
            for profile_name, target, cooldown_key in self._targets(provider, requested_profile, attempts, chosen_model):
                try:
                    gate.upstream_call()
                    result: ChatResult = target.chat(
                        ChatRequest(
                            messages=messages,
                            model=chosen_model,
                            response_mode=response_mode,
                            json_schema=json_schema,
                            tools=tools,
                            tool_choice=tool_choice,
                            parallel_tool_calls=parallel_tool_calls,
                            reasoning_effort=reasoning_effort,
                        )
                    )
                    content = result.content
                    parsed_calls = result.tool_calls
                    finish_reason: FinishReason = result.finish_reason
                    if active_tools and not parsed_calls:
                        content, parsed_calls = parse_tool_calls(content, custom_tool_names=custom_names)
                        finish_reason = "tool_calls" if parsed_calls else "stop"
                    attempts.append(self._build_attempt(provider, profile_name, status="success", model=chosen_model))
                    self.stats.record(
                        cooldown_key,
                        success=True,
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                    )
                    return ChatResult(
                        content=content,
                        provider=result.provider,
                        model=result.model,
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                        attempts=attempts,
                        profile=profile_name,
                        tool_calls=parsed_calls,
                        finish_reason=finish_reason,
                        reasoning=result.reasoning,
                    )
                except ProviderQuotaExceededError as exc:
                    gate.upstream_error(exc)
                    self._mark_quota(provider, chosen_model, profile_name, target, cooldown_key, exc, attempts)
                except Exception as exc:
                    gate.upstream_error(exc)
                    self.stats.record(cooldown_key, success=False)
                    if self._account_failure(provider, profile_name, cooldown_key, exc, attempts, pinned=requested_profile):
                        continue
                    self.events.record("error", f"Chat failed on '{cooldown_key}': {str(exc)[:180]}", level="error")
                    raise
            raise self._exhausted(attempts, provider, chosen_model)

    def stream_chat(
        self,
        *,
        messages: tuple[ChatMessage, ...],
        model: str | None = None,
        response_mode: ResponseMode = "text",
        json_schema: dict[str, Any] | None = None,
        tools: tuple[ToolDefinition, ...] = (),
        tool_choice: Any = "auto",
        parallel_tool_calls: bool = True,
        reasoning_effort: str | None = None,
        include_thoughts: bool = False,
        provider: str,
        codex_profile: str | None = None,
        agy_profile: str | None = None,
    ) -> StreamHandle:
        """仅在首块前允许尝试同渠道的其他可用账号。"""
        chosen_model = self.resolve_model(provider, "text", model)
        requested_profile = self._selected_profile(provider, codex_profile, agy_profile)
        gate = self.gates[provider]["text"]
        attempts: list[dict[str, Any]] = []
        ticket = gate.acquire()
        handed_off = False
        try:
            for profile_name, target, cooldown_key in self._targets(provider, requested_profile, attempts, chosen_model):
                request = ChatRequest(
                    messages=messages,
                    model=chosen_model,
                    response_mode=response_mode,
                    json_schema=json_schema,
                    tools=tools,
                    tool_choice=tool_choice,
                    parallel_tool_calls=parallel_tool_calls,
                    reasoning_effort=reasoning_effort,
                )
                usage_box: AcpUsage | None = (
                    AcpUsage() if isinstance(target, (AgyProvider, CodexProvider)) else None
                )
                try:
                    gate.upstream_call()
                    if isinstance(target, AgyProvider):
                        raw_stream = target.stream_chat(request, usage_out=usage_box, include_thoughts=include_thoughts)
                    elif isinstance(target, CodexProvider):
                        raw_stream = target.stream_chat(request, usage_out=usage_box)
                    else:
                        raw_stream = target.stream_chat(request)
                    iterator = iter(raw_stream)
                    first_raw = next(iterator)
                except StopIteration:
                    first_raw = StreamDelta("text", "") if include_thoughts else ""
                except ProviderQuotaExceededError as exc:
                    gate.upstream_error(exc)
                    self._mark_quota(provider, chosen_model, profile_name, target, cooldown_key, exc, attempts)
                    continue
                except Exception as exc:
                    gate.upstream_error(exc)
                    self.stats.record(cooldown_key, success=False)
                    if self._account_failure(provider, profile_name, cooldown_key, exc, attempts, pinned=requested_profile):
                        continue
                    self.events.record("error", f"Stream failed on '{cooldown_key}': {str(exc)[:180]}", level="error")
                    raise

                def _normalize_chunk(item: Any) -> Any:
                    if not include_thoughts:
                        return item.text if isinstance(item, StreamDelta) else item
                    if isinstance(item, StreamDelta):
                        return item
                    return StreamDelta("text", str(item or ""))

                first_chunk = _normalize_chunk(first_raw)
                attempts.append(self._build_attempt(provider, profile_name, status="streaming", model=chosen_model))
                get_usage: Callable[[], tuple[int, int]] | None = (
                    (lambda box=usage_box: (box.prompt_tokens, box.completion_tokens))
                    if usage_box is not None
                    else None
                )

                def _chained(
                    first: Any = first_chunk,
                    rest: Iterator[Any] = iterator,
                    stats_key: str = cooldown_key,
                    usage_fn: Callable[[], tuple[int, int]] | None = get_usage,
                ) -> Iterator[Any]:
                    succeeded = False
                    try:
                        # Prime the cleanup block before handing the stream to the HTTP response.
                        # A disconnect can close it before the first client-visible iteration.
                        yield None
                        if isinstance(first, StreamDelta):
                            if first.text:
                                yield first
                        elif first:
                            yield first
                        for item in rest:
                            normalized = _normalize_chunk(item)
                            if isinstance(normalized, StreamDelta):
                                if normalized.text:
                                    yield normalized
                            elif normalized:
                                yield normalized
                        succeeded = True
                    except ProviderQuotaExceededError as exc:
                        gate.upstream_error(exc)
                        # The client has already received this stream. Cool down future requests without replay.
                        self._mark_quota(provider, chosen_model, profile_name, target, stats_key, exc, None)
                        raise
                    except Exception as exc:
                        gate.upstream_error(exc)
                        self._account_failure(provider, profile_name, stats_key, exc)
                        raise
                    finally:
                        try:
                            close = getattr(rest, "close", None)
                            if callable(close):
                                close()
                            pt, ct = usage_fn() if usage_fn is not None else (0, 0)
                            self.stats.record(stats_key, success=succeeded, prompt_tokens=pt, completion_tokens=ct)
                        finally:
                            gate.release(ticket, success=succeeded, attempts=attempts)

                chunks = _chained()
                next(chunks)
                handed_off = True
                return StreamHandle(
                    provider=provider,
                    model=chosen_model or "default",
                    attempts=attempts,
                    chunks=chunks,
                    profile=profile_name,
                    get_usage=get_usage,
                )

            raise self._exhausted(attempts, provider, chosen_model)
        finally:
            if not handed_off:
                gate.release(ticket, success=False, attempts=attempts)

    def generate_image(
        self,
        *,
        prompt: str,
        model: str | None = None,
        source_paths: tuple[Any, ...] = (),
        expected_size: tuple[int, int] | None = None,
        resize_mode: str = "none",
        background: str = "auto",
        provider: str,
        codex_profile: str | None = None,
        agy_profile: str | None = None,
    ) -> ImageResult:
        chosen_model = self.resolve_model(provider, "image", model)
        requested_profile = self._selected_profile(provider, codex_profile, agy_profile)
        gate = self.gates[provider]["image"]
        attempts: list[dict[str, Any]] = []
        with gate.slot(attempts):
            for profile_name, target, cooldown_key in self._targets(provider, requested_profile, attempts, chosen_model, image=True):
                try:
                    gate.upstream_call()
                    result: ImageResult = target.generate_image(
                        ImageRequest(
                            prompt=prompt,
                            model=chosen_model,
                            source_paths=source_paths,
                            expected_size=expected_size,
                            resize_mode=resize_mode,  # type: ignore[arg-type]
                            background=background,  # type: ignore[arg-type]
                        )
                    )
                    attempts.append(self._build_attempt(provider, profile_name, status="success", model=chosen_model))
                    self.stats.record(cooldown_key, success=True)
                    return ImageResult(
                        png_bytes=result.png_bytes,
                        provider=result.provider,
                        model=result.model,
                        size=result.size,
                        raw_size=result.raw_size,
                        attempts=attempts,
                        profile=profile_name,
                    )
                except ProviderQuotaExceededError as exc:
                    gate.upstream_error(exc)
                    self._mark_quota(provider, chosen_model, profile_name, target, cooldown_key, exc, attempts)
                except Exception as exc:
                    gate.upstream_error(exc)
                    self.stats.record(cooldown_key, success=False)
                    if self._account_failure(provider, profile_name, cooldown_key, exc, attempts, pinned=requested_profile):
                        continue
                    self.events.record("error", f"Image failed on '{cooldown_key}': {str(exc)[:180]}", level="error")
                    raise
            raise self._exhausted(attempts, provider, chosen_model)
