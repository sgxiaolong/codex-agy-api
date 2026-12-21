"""Application configuration loaded from environment variables and optional `.env`."""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

VALID_PROVIDERS: frozenset[str] = frozenset({"codex", "agy"})
VALID_AGY_TRANSPORTS: frozenset[str] = frozenset({"acp", "headless"})
AgyTransport = Literal["acp", "headless"]
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def get_project_root() -> Path:
    """返回项目根目录路径（基于包源码位置推导，避免硬编码绝对路径）。"""
    return Path(__file__).resolve().parents[2]


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    return items or default


def cli_environment() -> dict[str, str]:
    """Gateway credentials must not be used by the upstream CLI or inherited by its tools."""
    env = os.environ.copy()
    for key in ("CODEX_API_KEY", "AGY_API_KEY", "API_KEY", "PANEL_PASSWORD", "OPENAI_API_KEY", "IMAGE_URL_PROXY"):
        env.pop(key, None)
    return env


def is_loopback_host(host: str) -> bool:
    """判断监听地址是否仅限本机回环访问，用于决定是否强制要求 API_KEY。"""
    normalized = host.strip().lower().strip("[]")
    if normalized in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _parse_agy_transport(value: str | None, default: AgyTransport = "acp") -> AgyTransport:
    if value is None or not value.strip():
        return default
    lowered = value.strip().lower()
    if lowered not in VALID_AGY_TRANSPORTS:
        raise ValueError(
            f"Unsupported AGY_TRANSPORT '{value}'; expected one of: {', '.join(sorted(VALID_AGY_TRANSPORTS))}"
        )
    return lowered  # type: ignore[return-value]


def _parse_aliases(value: str | None) -> dict[str, str]:
    """解析 `alias=target,alias2=target2` 形式的模型别名映射。"""
    if not value or not value.strip():
        return {}
    aliases: dict[str, str] = {}
    for pair in value.split(","):
        if "=" not in pair:
            continue
        src, dst = pair.split("=", 1)
        src_clean = src.strip()
        dst_clean = dst.strip()
        if src_clean and dst_clean:
            aliases[src_clean.lower()] = dst_clean
    return aliases


def _default_agy_cli_path() -> str:
    if os.name == "nt":
        candidate = Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.exe"
        if candidate.is_file():
            return str(candidate)
    return "agy"


def _resolve_project_path(raw: str | Path) -> Path:
    parsed = Path(raw).expanduser()
    return parsed if parsed.is_absolute() else (get_project_root() / parsed)


@dataclass
class Settings:
    """Immutable-style runtime settings for `codex-agy-api`."""

    host: str = "127.0.0.1"
    port: int = 8080
    enable_docs: bool = True
    codex_api_key: str = field(default="", repr=False)
    agy_api_key: str = field(default="", repr=False)

    provider_cooldown_seconds: float = 3600.0

    codex_cli_path: str = "codex"
    # 不设内置 default，也不回退到 `~/.codex`；留空时默认落到 `STATE_DIR/codex-profiles`。
    codex_profiles_dir: Path | None = None
    # 留空表示不传 --model，由官方 CLI 自行使用当前账号的默认模型，避免模型退役导致报错。
    codex_default_text_model: str = ""
    codex_default_image_model: str = ""
    codex_text_timeout_seconds: float = 120.0
    codex_image_timeout_seconds: float = 300.0
    codex_fallback_models: tuple[str, ...] = ("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-sol")

    agy_cli_path: str = field(default_factory=_default_agy_cli_path)
    # 仅在 Linux / WSL2 / Docker 生效（Windows 下 agy.exe 走系统 keyring）；留空默认落到 `STATE_DIR/agy-profiles`。
    agy_profiles_dir: Path | None = None
    agy_max_active_acp_profiles: int = 0  # 0 = adapt to the rotation size, positive = fixed limit
    # 聊天默认走 `agy acp` 长驻 stdio 协议以消除冷启动并支持真流式；生图仍走 headless。
    agy_transport: AgyTransport = "acp"
    agy_acp_recycle_sessions: int = 100
    agy_acp_prewarm: bool = False
    # 在临时工作目录 `.agents/agents/` 写入 `tools: []` 的隔离 Agent，零侵入 ~/.gemini 且可大幅降低每轮固定 Token 开销。
    agy_acp_toolless_agent: bool = True
    agy_max_prompt_chars: int = 150_000
    agy_history_tool_result_chars: int = 4_000
    agy_max_images: int = 200
    agy_max_continue: int = 3
    agy_conversation_retention_hours: float = 6.0
    agy_model_aliases: dict[str, str] = field(default_factory=dict)
    agy_default_text_model: str = ""
    agy_default_image_model: str = ""
    agy_timeout_seconds: float = 300.0
    agy_fallback_models: tuple[str, ...] = (
        "gemini-4-carbon-medium",
        "gemini-4-neon-high",
        "claude-sonnet-5-5-medium",
    )

    codex_text_concurrency: int = 2
    codex_image_concurrency: int = 2
    agy_text_concurrency: int = 2
    agy_image_concurrency: int = 2
    queue_timeout_seconds: float = 30.0
    sse_heartbeat_seconds: float = 15.0
    image_upload_max_bytes: int = 20 * 1024 * 1024
    allow_private_image_urls: bool = False
    panel_enabled: bool = True
    panel_password: str = ""
    panel_update_repo: str = "sgxiaolong/codex-agy-api"
    panel_update_check_hours: float = 6.0
    panel_enable_self_update: bool = False
    # 定时零额度账号巡检间隔（AGY `/usage` + Codex `login status`，设 0 关闭）。
    patrol_interval_hours: float = 6.0
    state_dir: Path | None = field(default_factory=lambda: Path(".runtime"))

    def api_key_for(self, provider: str) -> str:
        return {"codex": self.codex_api_key, "agy": self.agy_api_key}[provider].strip()

    @property
    def duplicate_api_keys(self) -> bool:
        return bool(self.codex_api_key.strip()) and self.codex_api_key.strip() == self.agy_api_key.strip()

    @property
    def is_auth_misconfigured(self) -> bool:
        return self.duplicate_api_keys or not (self.codex_api_key.strip() or self.agy_api_key.strip())

    @property
    def resolved_state_dir(self) -> Path | None:
        return _resolve_project_path(self.state_dir) if self.state_dir is not None else None

    @property
    def resolved_codex_profiles_dir(self) -> Path | None:
        if self.codex_profiles_dir is not None:
            return _resolve_project_path(self.codex_profiles_dir)
        state = self.resolved_state_dir
        return (state / "codex-profiles") if state is not None else None

    @property
    def resolved_codex_profiles_state_file(self) -> Path | None:
        profiles_dir = self.resolved_codex_profiles_dir
        if profiles_dir is None:
            return None
        state = self.resolved_state_dir
        return (state / "codex-profiles.json") if state is not None else (profiles_dir / ".profiles.json")

    @property
    def resolved_agy_profiles_dir(self) -> Path | None:
        if self.agy_profiles_dir is not None:
            return _resolve_project_path(self.agy_profiles_dir)
        state = self.resolved_state_dir
        return (state / "agy-profiles") if state is not None else None

    @property
    def resolved_agy_profiles_state_file(self) -> Path | None:
        profiles_dir = self.resolved_agy_profiles_dir
        if profiles_dir is None:
            return None
        state = self.resolved_state_dir
        return (state / "agy-profiles.json") if state is not None else (profiles_dir / ".profiles.json")

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> "Settings":
        """从环境变量与当前目录/项目根目录 `.env` 加载配置。"""
        if load_dotenv_file and os.getenv("PYTHON_DOTENV_DISABLED") != "1":
            for candidate in (Path.cwd() / ".env", get_project_root() / ".env"):
                if candidate.is_file():
                    load_dotenv(dotenv_path=candidate, override=False)
                    break

        codex_profiles_dir_raw = os.getenv("CODEX_PROFILES_DIR", "").strip()
        codex_profiles_dir = _resolve_project_path(codex_profiles_dir_raw) if codex_profiles_dir_raw else None
        agy_profiles_dir_raw = os.getenv("AGY_PROFILES_DIR", "").strip()
        agy_profiles_dir = _resolve_project_path(agy_profiles_dir_raw) if agy_profiles_dir_raw else None
        state_dir_raw = os.getenv("STATE_DIR", ".runtime").strip()
        state_dir = _resolve_project_path(state_dir_raw) if state_dir_raw else None

        return cls(
            host=os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=max(1, min(65535, int(os.getenv("PORT", "8080")))),
            enable_docs=_parse_bool(os.getenv("ENABLE_DOCS"), True),
            codex_api_key=os.getenv("CODEX_API_KEY", "").strip(),
            agy_api_key=os.getenv("AGY_API_KEY", "").strip(),
            provider_cooldown_seconds=max(1.0, float(os.getenv("PROVIDER_COOLDOWN_SECONDS", "3600"))),
            codex_cli_path=os.getenv("CODEX_CLI_PATH", "codex").strip() or "codex",
            codex_profiles_dir=codex_profiles_dir,
            codex_default_text_model=os.getenv("CODEX_DEFAULT_TEXT_MODEL", "").strip(),
            codex_default_image_model=os.getenv("CODEX_DEFAULT_IMAGE_MODEL", "").strip(),
            codex_text_timeout_seconds=max(1.0, float(os.getenv("CODEX_TEXT_TIMEOUT_SECONDS", "120"))),
            codex_image_timeout_seconds=max(1.0, float(os.getenv("CODEX_IMAGE_TIMEOUT_SECONDS", "300"))),
            codex_fallback_models=_parse_csv(os.getenv("CODEX_FALLBACK_MODELS"), ("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-sol")),
            agy_cli_path=os.getenv("AGY_CLI_PATH", "").strip() or _default_agy_cli_path(),
            agy_profiles_dir=agy_profiles_dir,
            agy_max_active_acp_profiles=max(0, int(os.getenv("AGY_MAX_ACTIVE_ACP_PROFILES", "0"))),
            agy_transport=_parse_agy_transport(os.getenv("AGY_TRANSPORT"), "acp"),
            agy_acp_recycle_sessions=max(0, int(os.getenv("AGY_ACP_RECYCLE_SESSIONS", "100"))),
            agy_acp_prewarm=_parse_bool(os.getenv("AGY_ACP_PREWARM"), False),
            agy_acp_toolless_agent=_parse_bool(os.getenv("AGY_ACP_TOOLLESS_AGENT"), True),
            agy_max_prompt_chars=max(0, int(os.getenv("AGY_MAX_PROMPT_CHARS", "150000"))),
            agy_history_tool_result_chars=max(200, int(os.getenv("AGY_HISTORY_TOOL_RESULT_CHARS", "4000"))),
            agy_max_images=max(0, int(os.getenv("AGY_MAX_IMAGES", "200"))),
            agy_max_continue=max(0, int(os.getenv("AGY_MAX_CONTINUE", "3"))),
            agy_conversation_retention_hours=max(0.0, float(os.getenv("AGY_CONVERSATION_RETENTION_HOURS", "6"))),
            agy_model_aliases=_parse_aliases(os.getenv("AGY_MODEL_ALIASES")),
            agy_default_text_model=os.getenv("AGY_DEFAULT_TEXT_MODEL", "").strip(),
            agy_default_image_model=os.getenv("AGY_DEFAULT_IMAGE_MODEL", "").strip(),
            agy_timeout_seconds=max(1.0, float(os.getenv("AGY_TIMEOUT_SECONDS", "300"))),
            agy_fallback_models=_parse_csv(
                os.getenv("AGY_FALLBACK_MODELS"),
                ("gemini-4-carbon-medium", "gemini-4-neon-high", "claude-sonnet-5-5-medium"),
            ),
            codex_text_concurrency=max(1, min(32, int(os.getenv("CODEX_TEXT_CONCURRENCY", "2")))),
            codex_image_concurrency=max(1, min(16, int(os.getenv("CODEX_IMAGE_CONCURRENCY", "2")))),
            agy_text_concurrency=max(1, min(32, int(os.getenv("AGY_TEXT_CONCURRENCY", "2")))),
            agy_image_concurrency=max(1, min(16, int(os.getenv("AGY_IMAGE_CONCURRENCY", "2")))),
            queue_timeout_seconds=max(0.1, float(os.getenv("QUEUE_TIMEOUT_SECONDS", "30"))),
            sse_heartbeat_seconds=max(0.0, float(os.getenv("SSE_HEARTBEAT_SECONDS", "15"))),
            image_upload_max_bytes=max(1024, int(os.getenv("IMAGE_UPLOAD_MAX_BYTES", str(20 * 1024 * 1024)))),
            allow_private_image_urls=_parse_bool(os.getenv("ALLOW_PRIVATE_IMAGE_URLS"), False),
            panel_enabled=_parse_bool(os.getenv("PANEL_ENABLED"), True),
            panel_password=os.getenv("PANEL_PASSWORD", "").strip(),
            panel_update_repo=os.getenv("PANEL_UPDATE_REPO", "sgxiaolong/codex-agy-api").strip() or "sgxiaolong/codex-agy-api",
            panel_update_check_hours=max(0.0, float(os.getenv("PANEL_UPDATE_CHECK_HOURS", "6"))),
            panel_enable_self_update=_parse_bool(os.getenv("PANEL_ENABLE_SELF_UPDATE"), False),
            patrol_interval_hours=max(0.0, float(os.getenv("PATROL_INTERVAL_HOURS", "6"))),
            state_dir=state_dir,
        )
