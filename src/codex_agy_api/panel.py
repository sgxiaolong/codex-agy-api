"""Built-in Web management panel authentication (separate from API_KEY) and `/panel/api/*` routes."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from codex_agy_api import __version__
from codex_agy_api.agy_profiles import (
    AgyLoginManager,
    AgyProfileStatus,
    build_agy_login_command_hint,
    windows_isolation_unsupported_message,
)
from codex_agy_api.config import Settings
from codex_agy_api.errors import BadRequestError
from codex_agy_api.patrol import AccountPatrolManager
from codex_agy_api.profiles import CodexProfileStatus, build_login_command_hint
from codex_agy_api.router import ProviderRouter
from codex_agy_api.updater import UpdateManager

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "codex_agy_panel_session"
CSRF_HEADER_NAME = "x-panel-csrf"
_PBKDF2_ITERATIONS = 200_000
_SESSION_TTL_SECONDS = 7 * 86400.0
_RATE_LIMIT_WINDOW_SECONDS = 600.0
_RATE_LIMIT_MAX_FAILURES = 10
_MIN_PASSWORD_LENGTH = 8
_PANEL_HTML_PATH = Path(__file__).resolve().parent / "static" / "panel.html"


def _hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    actual_salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), actual_salt, _PBKDF2_ITERATIONS)
    return base64.b64encode(actual_salt).decode("ascii"), base64.b64encode(digest).decode("ascii")


def _verify_password(password: str, salt_b64: str, digest_b64: str) -> bool:
    try:
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return secrets.compare_digest(actual, expected)


def _chmod_owner_only(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class PanelAuthManager:
    """管理 Web 面板独立密码（PBKDF2 哈希）、随机初始密码文件、会话令牌与 IP 失败限流。"""

    def __init__(
        self,
        *,
        configured_password: str = "",
        state_dir: Path | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._env_password = configured_password.strip()
        self._state_dir = state_dir
        self._auth_file = (state_dir / "panel-auth.json") if state_dir is not None else None
        self.initial_password_file = (state_dir / "panel-initial-password.txt") if state_dir is not None else None
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._salt_b64 = ""
        self._digest_b64 = ""
        self._using_initial_password = False
        self._sessions: dict[str, float] = {}
        self._failures: dict[str, deque[float]] = {}
        self._ephemeral_initial_password: str | None = None
        self._initialize_password()

    @property
    def password_managed_by_env(self) -> bool:
        return bool(self._env_password)

    @property
    def using_initial_password(self) -> bool:
        with self._lock:
            return self._using_initial_password

    @property
    def initial_password_hint(self) -> str | None:
        if self._env_password:
            return None
        if self.initial_password_file is not None and self.initial_password_file.is_file():
            return str(self.initial_password_file)
        return None

    def _initialize_password(self) -> None:
        if self._env_password:
            self._salt_b64, self._digest_b64 = _hash_password(self._env_password)
            self._using_initial_password = False
            if self.initial_password_file is not None:
                self.initial_password_file.unlink(missing_ok=True)
            return

        if self._auth_file is not None and self._auth_file.is_file():
            try:
                data = json.loads(self._auth_file.read_text(encoding="utf-8"))
                salt = str(data.get("salt") or "")
                digest = str(data.get("digest") or "")
                if salt and digest:
                    self._salt_b64 = salt
                    self._digest_b64 = digest
                    self._using_initial_password = bool(
                        self.initial_password_file is not None and self.initial_password_file.is_file()
                    )
                    return
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                logger.warning("Ignoring unreadable panel auth file: %s", exc)

        generated = secrets.token_urlsafe(15)
        self._salt_b64, self._digest_b64 = _hash_password(generated)
        self._using_initial_password = True
        self._persist_hash_locked()
        if self.initial_password_file is not None:
            try:
                self.initial_password_file.parent.mkdir(parents=True, exist_ok=True)
                self.initial_password_file.write_text(f"{generated}\n", encoding="utf-8")
                _chmod_owner_only(self.initial_password_file)
                logger.info("Generated initial Web panel password at %s", self.initial_password_file)
            except OSError as exc:
                logger.warning("Could not write initial panel password file: %s", exc)
        else:
            self._ephemeral_initial_password = generated

    def _persist_hash_locked(self) -> None:
        if self._auth_file is None:
            return
        tmp = self._auth_file.with_name(f".{self._auth_file.name}.{uuid4().hex}.tmp")
        try:
            self._auth_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "algorithm": "pbkdf2_sha256",
                        "iterations": _PBKDF2_ITERATIONS,
                        "salt": self._salt_b64,
                        "digest": self._digest_b64,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp.replace(self._auth_file)
            _chmod_owner_only(self._auth_file)
        except OSError as exc:
            logger.warning("Could not persist panel auth file: %s", exc)
        finally:
            tmp.unlink(missing_ok=True)

    def retry_after_for_ip(self, client_ip: str) -> float:
        now = self._clock()
        cutoff = now - _RATE_LIMIT_WINDOW_SECONDS
        with self._lock:
            bucket = self._failures.get(client_ip)
            if not bucket:
                return 0.0
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) < _RATE_LIMIT_MAX_FAILURES:
                return 0.0
            return max(1.0, bucket[0] + _RATE_LIMIT_WINDOW_SECONDS - now)

    def login(self, password: str, *, client_ip: str) -> tuple[str | None, float]:
        wait = self.retry_after_for_ip(client_ip)
        if wait > 0:
            return None, wait
        with self._lock:
            ok = _verify_password(password or "", self._salt_b64, self._digest_b64)
            now = self._clock()
            if not ok:
                bucket = self._failures.setdefault(client_ip, deque())
                bucket.append(now)
                cutoff = now - _RATE_LIMIT_WINDOW_SECONDS
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                remaining = max(1.0, bucket[0] + _RATE_LIMIT_WINDOW_SECONDS - now) if len(bucket) >= _RATE_LIMIT_MAX_FAILURES else 0.0
                return None, remaining
            self._failures.pop(client_ip, None)
            token = secrets.token_urlsafe(32)
            self._sessions[token] = now + _SESSION_TTL_SECONDS
            return token, 0.0

    def is_authenticated(self, token: str | None) -> bool:
        if not token:
            return False
        now = self._clock()
        with self._lock:
            expires = self._sessions.get(token)
            if expires is None:
                return False
            if expires <= now:
                self._sessions.pop(token, None)
                return False
            return True

    def logout(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            self._sessions.pop(token, None)

    def change_password(self, current_password: str, new_password: str, *, keep_token: str | None) -> list[str]:
        if self._env_password:
            raise BadRequestError("Panel password is set via PANEL_PASSWORD env var; change it in .env instead.")
        if len(new_password or "") < _MIN_PASSWORD_LENGTH:
            raise BadRequestError(f"New password must be at least {_MIN_PASSWORD_LENGTH} characters long.", param="new_password")
        with self._lock:
            if not _verify_password(current_password or "", self._salt_b64, self._digest_b64):
                raise BadRequestError("Current password is incorrect.", param="current_password")
            self._salt_b64, self._digest_b64 = _hash_password(new_password)
            self._using_initial_password = False
            self._persist_hash_locked()
            # 改密后吊销除当前会话外的全部旧会话。
            revoked = [token for token in self._sessions if token != keep_token]
            if keep_token and keep_token in self._sessions:
                expiry = self._sessions[keep_token]
                self._sessions = {keep_token: expiry}
            else:
                self._sessions.clear()
        if self.initial_password_file is not None:
            self.initial_password_file.unlink(missing_ok=True)
        return revoked


class _LoginBody(BaseModel):
    model_config = ConfigDict(extra="ignore")
    password: str = Field(min_length=1)


class _ChangePasswordBody(BaseModel):
    model_config = ConfigDict(extra="ignore")
    current_password: str = Field(min_length=1)
    new_password: str = Field(min_length=_MIN_PASSWORD_LENGTH, max_length=256)


class _ConcurrencyBody(BaseModel):
    provider: Literal["codex", "agy"]
    model_config = ConfigDict(extra="ignore")
    text_concurrency: int | None = Field(default=None, ge=1, le=32)
    image_concurrency: int | None = Field(default=None, ge=1, le=16)


class _AcpLimitBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    limit: int = Field(ge=0)


class _RotationBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    provider: Literal["codex", "agy"]
    enabled: bool
    profiles: list[str]


class _ProfileCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    activate: bool = False


class _AgyProfileCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=64)
    activate: bool = False
    proxy_url: str = Field(default="", max_length=512)


class _AgyProfileProxyBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proxy_url: str = Field(default="", max_length=512)


class _AgyLoginFinishBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=4096)


class _AgyActivateBestBody(BaseModel):
    model_config = ConfigDict(extra="ignore")
    group: str = Field(default="all", max_length=16)
    force_refresh: bool = False


class _PlaygroundChatBody(BaseModel):
    provider: Literal["codex", "agy"]
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    prompt: str = Field(min_length=1, max_length=100_000)
    system: str | None = None
    reasoning_effort: str | None = None
    codex_profile: str | None = None
    agy_profile: str | None = None


class _PlaygroundImageBody(BaseModel):
    provider: Literal["codex", "agy"]
    model_config = ConfigDict(extra="ignore")
    model: str | None = "gpt-image-2"
    prompt: str = Field(min_length=1, max_length=20_000)
    size: str = "1024x1024"
    codex_profile: str | None = None
    agy_profile: str | None = None


def load_panel_html() -> str:
    return _PANEL_HTML_PATH.read_text(encoding="utf-8")


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",", 1)[0].strip() or "unknown"
    return request.client.host if request.client and request.client.host else "unknown"


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").strip().lower()
    return request.url.scheme == "https" or proto == "https"


def _mask_api_key(raw: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}…{cleaned[-4:]}"


def _serialize_profile(item: CodexProfileStatus) -> dict[str, Any]:
    return {
        "name": item.profile.name,
        "active": item.profile.active,
        "created_at": item.profile.created_at,
        "codex_home": str(item.profile.codex_home),
        "login_command": build_login_command_hint(item.profile.name),
        "logged_in": item.logged_in,
        "login_status": item.login_status,
        "cooldown_seconds": item.cooldown_seconds,
    }


def _serialize_agy_profile(item: AgyProfileStatus) -> dict[str, Any]:
    return {
        "name": item.profile.name,
        "active": item.profile.active,
        "created_at": item.profile.created_at,
        "home_dir": str(item.profile.home_dir),
        "proxy": item.profile.masked_proxy,
        "has_proxy": bool(item.profile.proxy_url),
        "login_command": build_agy_login_command_hint(item.profile.name),
        "cooldown_seconds": item.cooldown_seconds,
        "cooldown_groups": item.cooldown_groups,
        "acp_running": item.acp_running,
        "usage": item.usage,
    }


def build_panel_router(
    *,
    settings: Settings,
    router: ProviderRouter,
    auth: PanelAuthManager,
    updater: UpdateManager,
    login_manager: AgyLoginManager | None = None,
    patrol: AccountPatrolManager | None = None,
) -> APIRouter:
    """构建 `/panel` 页面与 `/panel/api/*` 管理接口路由。"""
    panel = APIRouter(include_in_schema=False)

    def _check_csrf(request: Request) -> JSONResponse | None:
        if request.method in {"GET", "HEAD", "OPTIONS"}:
            return None
        if request.headers.get(CSRF_HEADER_NAME) != "1":
            return JSONResponse(status_code=403, content={"error": "Missing X-Panel-CSRF: 1 header"})
        return None

    def _require_auth(request: Request) -> JSONResponse | None:
        csrf_err = _check_csrf(request)
        if csrf_err is not None:
            return csrf_err
        token = request.cookies.get(SESSION_COOKIE_NAME)
        if not auth.is_authenticated(token):
            return JSONResponse(status_code=401, content={"error": "Not authenticated"})
        return None

    @panel.get("/panel", response_class=HTMLResponse)
    def panel_page() -> HTMLResponse:
        return HTMLResponse(content=load_panel_html(), headers={"Cache-Control": "no-store"})

    @panel.get("/panel/api/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        token = request.cookies.get(SESSION_COOKIE_NAME)
        return {
            "authenticated": auth.is_authenticated(token),
            "version": __version__,
            "password_managed_by_env": auth.password_managed_by_env,
            "using_initial_password": auth.using_initial_password,
            "initial_password_file": auth.initial_password_hint,
        }

    @panel.post("/panel/api/auth/login")
    def auth_login(request: Request, body: _LoginBody) -> JSONResponse:
        csrf_err = _check_csrf(request)
        if csrf_err is not None:
            return csrf_err
        token, wait = auth.login(body.password, client_ip=_client_ip(request))
        if not token:
            if wait > 0:
                return JSONResponse(
                    status_code=429,
                    content={"error": f"Too many failed attempts. Retry in {int(wait)}s."},
                    headers={"Retry-After": str(int(wait))},
                )
            return JSONResponse(status_code=401, content={"error": "Invalid password"})
        resp = JSONResponse(
            content={
                "authenticated": True,
                "using_initial_password": auth.using_initial_password,
                "password_managed_by_env": auth.password_managed_by_env,
            }
        )
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=int(_SESSION_TTL_SECONDS),
            httponly=True,
            samesite="strict",
            secure=_is_https(request),
            path="/",
        )
        return resp

    @panel.post("/panel/api/auth/logout")
    def auth_logout(request: Request) -> JSONResponse:
        csrf_err = _check_csrf(request)
        if csrf_err is not None:
            return csrf_err
        session = request.cookies.get(SESSION_COOKIE_NAME)
        auth.logout(session)
        if session:
            router.codex_login.close(session)
        resp = JSONResponse(content={"authenticated": False})
        resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return resp

    @panel.post("/panel/api/auth/password")
    def auth_change_password(request: Request, body: _ChangePasswordBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        revoked = auth.change_password(
            body.current_password,
            body.new_password,
            keep_token=request.cookies.get(SESSION_COOKIE_NAME),
        )
        for session in revoked:
            router.codex_login.close(session)
        router.events.record("system", "Web panel password updated")
        return {"ok": True, "using_initial_password": False}

    @panel.get("/panel/api/overview")
    async def overview(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        readiness = await run_in_threadpool(router.readiness, include_rotation=True)
        stats = router.usage_stats()
        update_info = await run_in_threadpool(updater.status)
        return {
            "version": __version__,
            "readiness": readiness,
            "stats": stats,
            "resources": router.resources.snapshot(),
            "performance": {
                name: {kind: gate.performance() for kind, gate in gates.items()}
                for name, gates in router.gates.items()
            },
            "update": update_info,
            "patrol": patrol.status() if patrol is not None else None,
            "config": {
                "host": settings.host,
                "port": settings.port,
                "channels": {
                    name: {
                        "base_path": f"/{name}/v1",
                        "api_key_configured": bool(settings.api_key_for(name)),
                        "api_key_masked": _mask_api_key(settings.api_key_for(name)),
                        "enabled": bool(settings.api_key_for(name)) and not settings.duplicate_api_keys,
                    }
                    for name in ("codex", "agy")
                },
                "enable_docs": settings.enable_docs,
                "agy_transport": settings.agy_transport,
                "agy_acp_toolless_agent": settings.agy_acp_toolless_agent,
                "agy_max_prompt_chars": settings.agy_max_prompt_chars,
                "agy_max_images": settings.agy_max_images,
                "agy_max_continue": settings.agy_max_continue,
                "agy_conversation_retention_hours": settings.agy_conversation_retention_hours,
                "sse_heartbeat_seconds": settings.sse_heartbeat_seconds,
                "patrol_interval_hours": settings.patrol_interval_hours,
            },
            "auth": {
                "password_managed_by_env": auth.password_managed_by_env,
                "using_initial_password": auth.using_initial_password,
                "initial_password_file": auth.initial_password_hint,
            },
        }

    @panel.post("/panel/api/client-key/reveal")
    def panel_reveal_client_key(request: Request, provider: Literal["codex", "agy"]):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        raw = settings.api_key_for(provider)
        # 仅在已登录面板且带 CSRF 头的主动请求下返回完整 API_KEY，并禁止任何浏览器/代理缓存。
        return JSONResponse(
            content={
                "provider": provider,
                "configured": bool(raw),
                "masked": _mask_api_key(raw),
                "api_key": raw,
            },
            headers={"Cache-Control": "no-store"},
        )

    @panel.get("/panel/api/models")
    async def panel_models(request: Request, force_refresh: bool = False):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        entries, meta = await run_in_threadpool(router.list_models, force_refresh=force_refresh)
        return {
            "models": [
                {
                    "id": item.model_id,
                    "display_name": item.display_name,
                    "provider": item.provider,
                    "qualified_id": f"{item.provider}/{item.model_id}",
                }
                for item in entries
            ],
            "providers": meta,
        }

    @panel.get("/panel/api/events")
    def panel_events(request: Request, limit: int = Query(default=100, ge=1, le=200), category: str | None = None):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        return {"events": router.events.recent(limit=limit, category=category)}

    @panel.post("/panel/api/settings/concurrency")
    def update_concurrency(request: Request, body: _ConcurrencyBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        if body.text_concurrency is None and body.image_concurrency is None:
            raise BadRequestError("Provide text_concurrency or image_concurrency.")
        queues = router.set_concurrency(
            body.provider,
            text_concurrency=body.text_concurrency,
            image_concurrency=body.image_concurrency,
        )
        return {"ok": True, "queues": queues}

    @panel.post("/panel/api/settings/acp")
    def update_acp_limit(request: Request, body: _AcpLimitBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        return router.set_acp_limit(body.limit)

    @panel.post("/panel/api/agy/profiles/{name}/verified")
    def resume_verified_profile(request: Request, name: str):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        return router.resume_verified_agy(name)

    @panel.post("/panel/api/settings/rotation")
    def update_rotation(request: Request, body: _RotationBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        return router.set_rotation(body.provider, enabled=body.enabled, profiles=body.profiles)

    @panel.post("/panel/api/cooldowns/reset")
    def reset_all_cooldowns(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        cleared = router.reset_all_cooldowns()
        return {"cleared": cleared, "cooldowns_seconds": router.cooldowns.snapshot()}

    @panel.post("/panel/api/cooldowns/{key}/reset")
    def reset_one_cooldown(request: Request, key: str):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        cleared = router.reset_cooldown(key)
        return {"key": key.strip().lower(), "cleared": cleared, "cooldowns_seconds": router.cooldowns.snapshot()}

    @panel.post("/panel/api/agy/prewarm")
    async def prewarm_agy(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        await run_in_threadpool(router.prewarm)
        router.events.record("system", "Triggered AGY ACP prewarm")
        return {"ok": True, "readiness": await run_in_threadpool(router.readiness)}

    @panel.post("/panel/api/agy/cleanup")
    async def cleanup_agy(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        removed = await run_in_threadpool(router.cleanup_agy_sessions)
        return {"removed": removed}

    @panel.get("/panel/api/profiles")
    async def panel_list_profiles(request: Request, check_login: bool = False, refresh_stale: bool = False):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        if router.profile_store is None:
            return {"enabled": False, "active_profile": None, "profiles_dir": None, "profiles": []}
        active, items = await run_in_threadpool(
            router.list_codex_profiles, check_login=check_login, refresh_stale=refresh_stale
        )
        return {
            "enabled": True,
            "active_profile": active,
            "profiles_dir": str(router.profile_store.profiles_dir),
            "login_in_progress": router.codex_login.active_profiles(),
            "rotation": router.rotation_status("codex", [item.profile for item in items]),
            "profiles": [_serialize_profile(item) for item in items],
        }

    @panel.post("/panel/api/profiles")
    async def panel_create_profile(request: Request, body: _ProfileCreateBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        created = await run_in_threadpool(router.create_codex_profile, body.name, activate=body.activate)
        return _serialize_profile(created)

    @panel.post("/panel/api/profiles/deactivate")
    async def panel_deactivate_profile(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        await run_in_threadpool(router.deactivate_codex_profile)
        return {"active_profile": None}

    @panel.post("/panel/api/profiles/activate-next")
    async def panel_activate_next_profile(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        activated, prev_name = await run_in_threadpool(router.activate_next_codex_profile)
        return {"previous_profile": prev_name, "profile": _serialize_profile(activated)}

    def _codex_login(request: Request, name: str, action: str) -> JSONResponse:
        denied = _require_auth(request)
        if denied is not None:
            return denied
        session = request.cookies[SESSION_COOKIE_NAME]
        if action == "start":
            result = router.start_codex_login(name, session)
            if not auth.is_authenticated(session):
                router.codex_login.close(session)
                return JSONResponse(status_code=401, content={"error": "Session ended"})
        elif action == "force-cancel":
            result = router.codex_login.force_cancel(name)
            if result["state"] == "cancelled":
                router.events.record("profile", f"Administrator cancelled Codex login for '{result['profile']}'")
        else:
            result = router.codex_login.status(name, session, cancel=action == "cancel")
        return JSONResponse(result, headers={"Cache-Control": "private, no-store", "Vary": "Cookie"})

    @panel.post("/panel/api/profiles/{name}/login/start")
    def start_codex_login(request: Request, name: str):
        return _codex_login(request, name, "start")

    @panel.get("/panel/api/profiles/{name}/login/status")
    def codex_login_status(request: Request, name: str):
        return _codex_login(request, name, "status")

    @panel.post("/panel/api/profiles/{name}/login/cancel")
    def cancel_codex_login(request: Request, name: str):
        return _codex_login(request, name, "cancel")

    @panel.post("/panel/api/profiles/{name}/login/force-cancel")
    def force_cancel_codex_login(request: Request, name: str):
        return _codex_login(request, name, "force-cancel")

    @panel.post("/panel/api/profiles/{name}/activate")
    async def panel_activate_profile(request: Request, name: str):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        activated = await run_in_threadpool(router.activate_codex_profile, name)
        return _serialize_profile(activated)

    @panel.delete("/panel/api/profiles/{name}")
    async def panel_delete_profile(request: Request, name: str, force: bool = False):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        removed = await run_in_threadpool(router.delete_codex_profile, name, force=force)
        return {"deleted": removed.name}

    @panel.get("/panel/api/agy/usage")
    async def panel_agy_usage(request: Request, profile: str | None = None, force_refresh: bool = False):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        return await run_in_threadpool(
            router.get_agy_usage,
            automatic=not force_refresh,
            agy_profile=profile or None,
            force_refresh=force_refresh,
        )

    @panel.get("/panel/api/agy/profiles")
    async def panel_list_agy_profiles(
        request: Request,
        include_usage: bool = False,
        force_usage: bool = False,
    ):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        if not router.agy_profiles_supported:
            return {
                "supported": False,
                "enabled": False,
                "reason": windows_isolation_unsupported_message(),
                "active_profile": None,
                "profiles_dir": None,
                "profiles": [],
            }
        if router.agy_profile_store is None:
            return {
                "supported": True,
                "enabled": False,
                "reason": "AGY profile storage is disabled (STATE_DIR and AGY_PROFILES_DIR are both empty).",
                "active_profile": None,
                "profiles_dir": None,
                "profiles": [],
            }
        active, items = await run_in_threadpool(
            router.list_agy_profiles,
            include_usage=include_usage,
            force_usage=force_usage,
        )
        return {
            "supported": True,
            "enabled": True,
            "reason": None,
            "active_profile": active,
            "profiles_dir": str(router.agy_profile_store.profiles_dir),
            "rotation": router.rotation_status("agy", [item.profile for item in items]),
            "profiles": [_serialize_agy_profile(item) for item in items],
        }

    @panel.post("/panel/api/agy/profiles")
    async def panel_create_agy_profile(request: Request, body: _AgyProfileCreateBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        created = await run_in_threadpool(
            router.create_agy_profile,
            body.name,
            activate=body.activate,
            proxy_url=body.proxy_url,
        )
        return _serialize_agy_profile(created)

    @panel.post("/panel/api/agy/profiles/deactivate")
    async def panel_deactivate_agy_profile(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        await run_in_threadpool(router.deactivate_agy_profile)
        return {"active_profile": None}

    @panel.post("/panel/api/agy/profiles/activate-best")
    async def panel_activate_best_agy_profile(request: Request, body: _AgyActivateBestBody | None = None):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        opts = body or _AgyActivateBestBody()
        activated, prev_name, score, refreshed = await run_in_threadpool(
            router.activate_best_agy_profile,
            group=opts.group,
            force_refresh=opts.force_refresh,
        )
        return {
            "previous_profile": prev_name,
            "profile": _serialize_agy_profile(activated),
            "group": score.group_name,
            "remaining_percent": score.remaining_percent,
            "summary": score.summary,
            "refreshed": refreshed,
        }

    @panel.post("/panel/api/agy/profiles/{name}/activate")
    async def panel_activate_agy_profile(request: Request, name: str):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        activated = await run_in_threadpool(router.activate_agy_profile, name)
        return _serialize_agy_profile(activated)

    @panel.post("/panel/api/agy/profiles/{name}/proxy")
    async def panel_set_agy_profile_proxy(request: Request, name: str, body: _AgyProfileProxyBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        updated = await run_in_threadpool(router.set_agy_profile_proxy, name, body.proxy_url)
        return _serialize_agy_profile(updated)

    @panel.post("/panel/api/agy/profiles/{name}/proxy/test")
    async def panel_test_agy_profile_proxy(request: Request, name: str):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        return await run_in_threadpool(router.test_agy_profile_proxy, name)

    @panel.delete("/panel/api/agy/profiles/{name}")
    async def panel_delete_agy_profile(request: Request, name: str, force: bool = False):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        removed = await run_in_threadpool(router.delete_agy_profile, name, force=force)
        if login_manager is not None:
            await run_in_threadpool(login_manager.cancel, removed.name)
        return {"deleted": removed.name}

    @panel.post("/panel/api/agy/profiles/{name}/login/start")
    async def panel_agy_login_start(request: Request, name: str):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        if login_manager is None:
            return JSONResponse(status_code=503, content={"error": "AGY login manager is unavailable"})
        store = router._require_agy_profile_store()
        profile = await run_in_threadpool(store.get_profile, name)
        # 登录前若该 Profile 存在空闲 ACP 进程先关闭，确保登录完成后新会话加载最新官方鉴权状态。
        await run_in_threadpool(router._close_agy_profile_process, profile.name, force=False)
        router.events.record("profile", f"Started official AGY login wizard for '{profile.name}'")
        return await run_in_threadpool(login_manager.start, profile)

    @panel.get("/panel/api/agy/profiles/{name}/login/status")
    async def panel_agy_login_status(request: Request, name: str):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        if login_manager is None:
            return JSONResponse(status_code=503, content={"error": "AGY login manager is unavailable"})
        return await run_in_threadpool(login_manager.status, name.strip().lower())

    @panel.post("/panel/api/agy/profiles/{name}/login/finish")
    async def panel_agy_login_finish(request: Request, name: str, body: _AgyLoginFinishBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        if login_manager is None:
            return JSONResponse(status_code=503, content={"error": "AGY login manager is unavailable"})
        normalized = name.strip().lower()
        return await run_in_threadpool(login_manager.finish, normalized, body.code)

    @panel.post("/panel/api/agy/profiles/{name}/login/cancel")
    async def panel_agy_login_cancel(request: Request, name: str):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        if login_manager is None:
            return JSONResponse(status_code=503, content={"error": "AGY login manager is unavailable"})
        cancelled = await run_in_threadpool(login_manager.cancel, name.strip().lower())
        return {"cancelled": cancelled}

    @panel.post("/panel/api/playground/chat")
    async def playground_chat(request: Request, body: _PlaygroundChatBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        from codex_agy_api.providers.base import ChatMessage

        messages: list[ChatMessage] = []
        if body.system and body.system.strip():
            messages.append(ChatMessage(role="system", content=body.system.strip()))
        messages.append(ChatMessage(role="user", content=body.prompt))
        started = time.perf_counter()
        result = await run_in_threadpool(
            router.chat,
            messages=tuple(messages),
            provider=body.provider,
            model=body.model,
            reasoning_effort=body.reasoning_effort or None,
            codex_profile=body.codex_profile or None,
            agy_profile=body.agy_profile or None,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        return {
            "provider": result.provider,
            "model": result.model,
            "profile": result.profile,
            "content": result.content,
            "reasoning": result.reasoning,
            "elapsed_ms": elapsed_ms,
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
            },
            "attempts": result.attempts,
        }

    @panel.post("/panel/api/playground/image")
    async def playground_image(request: Request, body: _PlaygroundImageBody):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        from codex_agy_api.imaging import parse_size

        expected_size = parse_size(body.size)
        started = time.perf_counter()
        result = await run_in_threadpool(
            router.generate_image,
            prompt=body.prompt.strip(),
            provider=body.provider,
            model=body.model,
            expected_size=expected_size,
            codex_profile=body.codex_profile or None,
            agy_profile=body.agy_profile or None,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        return {
            "provider": result.provider,
            "model": result.model,
            "profile": result.profile,
            "size": f"{result.size[0]}x{result.size[1]}",
            "elapsed_ms": elapsed_ms,
            "data_url": f"data:image/png;base64,{base64.b64encode(result.png_bytes).decode('ascii')}",
            "attempts": result.attempts,
        }

    @panel.get("/panel/api/patrol/status")
    def panel_patrol_status(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        if patrol is None:
            return JSONResponse(status_code=503, content={"error": "Account patrol manager is unavailable"})
        return patrol.status()

    @panel.post("/panel/api/patrol/run")
    async def panel_patrol_run(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        if patrol is None:
            return JSONResponse(status_code=503, content={"error": "Account patrol manager is unavailable"})
        return await run_in_threadpool(patrol.run_now, trigger="manual")

    @panel.get("/panel/api/update/status")
    async def update_status(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        return await run_in_threadpool(updater.status)

    @panel.post("/panel/api/update/check")
    async def update_check(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        return await run_in_threadpool(updater.check_now)

    @panel.post("/panel/api/update/apply")
    async def update_apply(request: Request):
        denied = _require_auth(request)
        if denied is not None:
            return denied
        try:
            return await run_in_threadpool(updater.trigger_self_update)
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"error": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=409, content={"error": str(exc)})

    return panel
