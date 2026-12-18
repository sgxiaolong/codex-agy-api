"""Provider routing, quota-only failover, cooldown tracking, and bounded concurrency queues."""
from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition
from typing import Any, Callable, Iterator, Literal

from codex_agy_api.config import VALID_PROVIDERS, Settings
from codex_agy_api.cooldown import CooldownStore
from codex_agy_api.errors import (
    BadRequestError,
    ProviderQuotaExceededError,
    QueueTimeoutError,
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
from codex_agy_api.providers.base import ResponseMode

logger = logging.getLogger(__name__)
Capability = Literal["text", "image"]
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

    def acquire(self) -> None:
        with self._cond:
            if self._active >= self.limit:
                self._waiting += 1
                try:
                    ok = self._cond.wait_for(lambda: self._active < self.limit, timeout=self.timeout_seconds)
                finally:
                    self._waiting -= 1
                if not ok:
                    raise QueueTimeoutError(
                        f"{self.label} queue is busy; no model was called. Please retry shortly."
                    )
            self._active += 1

    def release(self) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._cond.notify()

    @contextmanager
    def slot(self) -> Iterator[None]:
        self.acquire()
        try:
            yield
        finally:
            self.release()

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {"limit": self.limit, "active": self._active, "waiting": self._waiting}


@dataclass(frozen=True)
class StreamHandle:
    provider: str
    model: str
    attempts: list[dict[str, Any]]
    chunks: Iterator[str]


def parse_provider_priority(raw: str | None) -> tuple[str, ...] | None:
    if raw is None or not raw.strip():
        return None
    items = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not items:
        return None
    if any(item not in VALID_PROVIDERS for item in items):
        raise BadRequestError(
            f"provider priority may only contain: {', '.join(sorted(VALID_PROVIDERS))}",
            param="X-Provider-Priority",
        )
    if len(set(items)) != len(items):
        raise BadRequestError("provider priority must not contain duplicates", param="X-Provider-Priority")
    return tuple(items)


def _guess_provider_for_model(model_id: str) -> str | None:
    lowered = model_id.lower()
    if lowered.startswith(("gemini-", "claude-")):
        return "agy"
    if lowered.startswith(("gpt-", "o1", "o3", "o4", "codex-")):
        return "codex"
    return None


class ProviderRouter:
    """Orchestrates Codex and AGY providers with explicit quota-only failover."""

    def __init__(
        self,
        settings: Settings,
        *,
        codex: Any | None = None,
        agy: Any | None = None,
        cooldowns: CooldownStore | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings
        state_dir = settings.state_dir
        self.providers: dict[str, Any] = {
            "codex": codex
            or CodexProvider(
                cli_path=settings.codex_cli_path,
                codex_home=settings.codex_home,
                text_timeout_seconds=settings.codex_text_timeout_seconds,
                image_timeout_seconds=settings.codex_image_timeout_seconds,
                fallback_models=settings.codex_fallback_models,
                cache_path=(state_dir / "codex-models.json") if state_dir else None,
            ),
            "agy": agy
            or AgyProvider(
                cli_path=settings.agy_cli_path,
                timeout_seconds=settings.agy_timeout_seconds,
                fallback_models=settings.agy_fallback_models,
            ),
        }
        self.cooldowns = cooldowns or CooldownStore(
            state_file=(state_dir / "cooldowns.json") if state_dir else None,
            default_cooldown_seconds=settings.provider_cooldown_seconds,
            clock=clock,
        )
        self.text_gate = _ConcurrencyGate(settings.text_concurrency, settings.queue_timeout_seconds, "text")
        self.image_gate = _ConcurrencyGate(settings.image_concurrency, settings.queue_timeout_seconds, "image")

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

    def resolve_plan(
        self,
        capability: Capability,
        *,
        model: str | None = None,
        priority_override: tuple[str, ...] | None = None,
    ) -> list[tuple[str, str]]:
        """解析按尝试顺序排列的 `(provider, model)` 列表。"""
        base_priority = priority_override or (
            self.settings.default_text_priority if capability == "text" else self.settings.default_image_priority
        )
        raw_model = (model or "").strip()
        aliases = _TEXT_ALIAS_MODELS if capability == "text" else _IMAGE_ALIAS_MODELS
        if not raw_model or raw_model.lower() in aliases:
            return [(name, self._default_model(name, capability)) for name in base_priority]

        if not _MODEL_NAME_PATTERN.fullmatch(raw_model):
            raise BadRequestError("model contains invalid characters", param="model")

        explicit_provider: str | None = None
        bare_model = raw_model
        if "/" in raw_model:
            prefix, rest = raw_model.split("/", 1)
            lowered_prefix = prefix.strip().lower()
            if lowered_prefix not in VALID_PROVIDERS or not rest.strip():
                raise BadRequestError(
                    f"unknown model provider prefix '{prefix}'; expected one of: {', '.join(sorted(VALID_PROVIDERS))}",
                    param="model",
                )
            explicit_provider = lowered_prefix
            bare_model = rest.strip()

        if explicit_provider is not None:
            if priority_override and priority_override[0] != explicit_provider:
                raise BadRequestError(
                    "explicit model provider prefix must match the first entry in X-Provider-Priority",
                    param="model",
                )
            ordered = [explicit_provider]
            if priority_override:
                ordered.extend(name for name in priority_override if name != explicit_provider)
            return [
                (name, bare_model if name == explicit_provider else self._default_model(name, capability))
                for name in ordered
            ]

        guessed = _guess_provider_for_model(bare_model)
        if guessed and guessed in base_priority:
            ordered = [guessed, *(name for name in base_priority if name != guessed)]
        elif guessed and priority_override is None:
            ordered = [guessed, *base_priority]
        else:
            ordered = list(base_priority)
        primary = ordered[0]
        return [
            (name, bare_model if name == primary else self._default_model(name, capability))
            for name in ordered
        ]

    def readiness(self) -> dict[str, Any]:
        codex_ready = bool(self.providers["codex"].is_available())
        agy_ready = bool(self.providers["agy"].is_available())
        checks = {
            "codex": codex_ready,
            "agy": agy_ready,
            "auth_config": not self.settings.is_auth_misconfigured,
        }
        ready = (codex_ready or agy_ready) and checks["auth_config"]
        return {
            "status": "ready" if ready else "not_ready",
            "checks": checks,
            "cooldowns_seconds": self.cooldowns.snapshot(),
            "queues": {
                "text": self.text_gate.stats(),
                "image": self.image_gate.stats(),
            },
            "defaults": {
                "text_priority": list(self.settings.default_text_priority),
                "image_priority": list(self.settings.default_image_priority),
            },
        }

    def list_models(
        self,
        *,
        provider: str | None = None,
        force_refresh: bool = False,
    ) -> tuple[list[ModelEntry], dict[str, dict[str, Any]]]:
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
            result: CatalogResult = self.providers[name].list_models(force_refresh=force_refresh)
            entries.extend(result.models)
            meta[name] = {"source": result.source, "stale": result.stale, "error": result.error}
        return entries, meta

    def chat(
        self,
        *,
        messages: tuple[ChatMessage, ...],
        model: str | None = None,
        response_mode: ResponseMode = "text",
        json_schema: dict[str, Any] | None = None,
        priority_override: tuple[str, ...] | None = None,
    ) -> ChatResult:
        plan = self.resolve_plan("text", model=model, priority_override=priority_override)
        attempts: list[dict[str, Any]] = []
        min_retry_after: float | None = None
        with self.text_gate.slot():
            for provider_name, chosen_model in plan:
                remaining = self.cooldowns.remaining(provider_name)
                if remaining > 0:
                    attempts.append({"provider": provider_name, "status": "cooldown_skipped", "retry_after": round(remaining, 1)})
                    min_retry_after = remaining if min_retry_after is None else min(min_retry_after, remaining)
                    continue
                try:
                    result: ChatResult = self.providers[provider_name].chat(
                        ChatRequest(
                            messages=messages,
                            model=chosen_model,
                            response_mode=response_mode,
                            json_schema=json_schema,
                        )
                    )
                    attempts.append({"provider": provider_name, "status": "success", "model": chosen_model})
                    return ChatResult(
                        content=result.content,
                        provider=result.provider,
                        model=result.model,
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                        attempts=attempts,
                    )
                except ProviderQuotaExceededError as exc:
                    cooldown = self.cooldowns.mark_exhausted(provider_name, exc.retry_after_seconds)
                    attempts.append({"provider": provider_name, "status": "quota_exhausted", "retry_after": round(cooldown, 1)})
                    min_retry_after = cooldown if min_retry_after is None else min(min_retry_after, cooldown)
        tried = ", ".join(item["provider"] for item in attempts)
        raise ProviderQuotaExceededError(
            f"All candidate providers exhausted quota ({tried}).",
            retry_after_seconds=min_retry_after,
        )

    def stream_chat(
        self,
        *,
        messages: tuple[ChatMessage, ...],
        model: str | None = None,
        response_mode: ResponseMode = "text",
        json_schema: dict[str, Any] | None = None,
        priority_override: tuple[str, ...] | None = None,
    ) -> StreamHandle:
        """在拉取首个文本块前允许因额度耗尽自动回退；首块发出后交由 SSE 响应持续消费。"""
        plan = self.resolve_plan("text", model=model, priority_override=priority_override)
        attempts: list[dict[str, Any]] = []
        min_retry_after: float | None = None
        self.text_gate.acquire()
        handed_off = False
        try:
            for provider_name, chosen_model in plan:
                remaining = self.cooldowns.remaining(provider_name)
                if remaining > 0:
                    attempts.append({"provider": provider_name, "status": "cooldown_skipped", "retry_after": round(remaining, 1)})
                    min_retry_after = remaining if min_retry_after is None else min(min_retry_after, remaining)
                    continue
                iterator = iter(
                    self.providers[provider_name].stream_chat(
                        ChatRequest(
                            messages=messages,
                            model=chosen_model,
                            response_mode=response_mode,
                            json_schema=json_schema,
                        )
                    )
                )
                try:
                    first_chunk = next(iterator)
                except StopIteration:
                    first_chunk = ""
                except ProviderQuotaExceededError as exc:
                    cooldown = self.cooldowns.mark_exhausted(provider_name, exc.retry_after_seconds)
                    attempts.append({"provider": provider_name, "status": "quota_exhausted", "retry_after": round(cooldown, 1)})
                    min_retry_after = cooldown if min_retry_after is None else min(min_retry_after, cooldown)
                    continue

                attempts.append({"provider": provider_name, "status": "streaming", "model": chosen_model})

                def _chained(first: str = first_chunk, rest: Iterator[str] = iterator) -> Iterator[str]:
                    try:
                        if first:
                            yield first
                        yield from rest
                    finally:
                        close = getattr(rest, "close", None)
                        if callable(close):
                            close()
                        self.text_gate.release()

                handed_off = True
                return StreamHandle(
                    provider=provider_name,
                    model=chosen_model or "default",
                    attempts=attempts,
                    chunks=_chained(),
                )

            tried = ", ".join(item["provider"] for item in attempts)
            raise ProviderQuotaExceededError(
                f"All candidate providers exhausted quota ({tried}).",
                retry_after_seconds=min_retry_after,
            )
        finally:
            if not handed_off:
                self.text_gate.release()

    def generate_image(
        self,
        *,
        prompt: str,
        model: str | None = None,
        source_paths: tuple[Any, ...] = (),
        expected_size: tuple[int, int] | None = None,
        resize_mode: str = "none",
        background: str = "auto",
        priority_override: tuple[str, ...] | None = None,
    ) -> ImageResult:
        plan = self.resolve_plan("image", model=model, priority_override=priority_override)
        attempts: list[dict[str, Any]] = []
        min_retry_after: float | None = None
        with self.image_gate.slot():
            for provider_name, chosen_model in plan:
                remaining = self.cooldowns.remaining(provider_name)
                if remaining > 0:
                    attempts.append({"provider": provider_name, "status": "cooldown_skipped", "retry_after": round(remaining, 1)})
                    min_retry_after = remaining if min_retry_after is None else min(min_retry_after, remaining)
                    continue
                try:
                    result: ImageResult = self.providers[provider_name].generate_image(
                        ImageRequest(
                            prompt=prompt,
                            model=chosen_model,
                            source_paths=source_paths,
                            expected_size=expected_size,
                            resize_mode=resize_mode,  # type: ignore[arg-type]
                            background=background,  # type: ignore[arg-type]
                        )
                    )
                    attempts.append({"provider": provider_name, "status": "success", "model": chosen_model})
                    return ImageResult(
                        png_bytes=result.png_bytes,
                        provider=result.provider,
                        model=result.model,
                        size=result.size,
                        raw_size=result.raw_size,
                        attempts=attempts,
                    )
                except ProviderQuotaExceededError as exc:
                    cooldown = self.cooldowns.mark_exhausted(provider_name, exc.retry_after_seconds)
                    attempts.append({"provider": provider_name, "status": "quota_exhausted", "retry_after": round(cooldown, 1)})
                    min_retry_after = cooldown if min_retry_after is None else min(min_retry_after, cooldown)
        tried = ", ".join(item["provider"] for item in attempts)
        raise ProviderQuotaExceededError(
            f"All candidate image providers exhausted quota ({tried}).",
            retry_after_seconds=min_retry_after,
        )
