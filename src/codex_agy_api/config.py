"""Application configuration loaded from environment variables and optional `.env`."""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

VALID_PROVIDERS: frozenset[str] = frozenset({"codex", "agy"})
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


def _parse_priority(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _parse_csv(value, default)
    normalized: list[str] = []
    for name in raw:
        lowered = name.lower()
        if lowered not in VALID_PROVIDERS:
            raise ValueError(f"Unsupported provider '{name}'; expected one of: {', '.join(sorted(VALID_PROVIDERS))}")
        if lowered not in normalized:
            normalized.append(lowered)
    return tuple(normalized) or default


def is_loopback_host(host: str) -> bool:
    """判断监听地址是否仅限本机回环访问，用于决定是否强制要求 API_KEY。"""
    normalized = host.strip().lower().strip("[]")
    if normalized in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _default_agy_cli_path() -> str:
    if os.name == "nt":
        candidate = Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.exe"
        if candidate.is_file():
            return str(candidate)
    return "agy"


@dataclass
class Settings:
    """Immutable-style runtime settings for `codex-agy-api`."""

    host: str = "127.0.0.1"
    port: int = 8080
    enable_docs: bool = True
    api_key: str = ""

    default_text_priority: tuple[str, ...] = ("codex", "agy")
    default_image_priority: tuple[str, ...] = ("codex", "agy")
    provider_cooldown_seconds: float = 3600.0

    codex_cli_path: str = "codex"
    codex_home: Path = field(default_factory=lambda: Path.home() / ".codex")
    # 留空表示不传 --model，由官方 CLI 自行使用当前账号的默认模型，避免模型退役导致报错。
    codex_default_text_model: str = ""
    codex_default_image_model: str = ""
    codex_text_timeout_seconds: float = 120.0
    codex_image_timeout_seconds: float = 300.0
    codex_fallback_models: tuple[str, ...] = ("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-sol")

    agy_cli_path: str = field(default_factory=_default_agy_cli_path)
    agy_default_text_model: str = ""
    agy_default_image_model: str = ""
    agy_timeout_seconds: float = 300.0
    agy_fallback_models: tuple[str, ...] = (
        "gemini-4-carbon-medium",
        "gemini-4-neon-high",
        "claude-sonnet-5-5-medium",
    )

    text_concurrency: int = 2
    image_concurrency: int = 2
    queue_timeout_seconds: float = 30.0
    image_upload_max_bytes: int = 20 * 1024 * 1024
    state_dir: Path | None = field(default_factory=lambda: Path(".runtime"))

    @property
    def requires_api_key(self) -> bool:
        return bool(self.api_key.strip()) or not is_loopback_host(self.host)

    @property
    def is_auth_misconfigured(self) -> bool:
        return not is_loopback_host(self.host) and not self.api_key.strip()

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> "Settings":
        """从环境变量与当前目录/项目根目录 `.env` 加载配置。"""
        if load_dotenv_file and os.getenv("PYTHON_DOTENV_DISABLED") != "1":
            for candidate in (Path.cwd() / ".env", get_project_root() / ".env"):
                if candidate.is_file():
                    load_dotenv(dotenv_path=candidate, override=False)
                    break

        codex_home_raw = os.getenv("CODEX_HOME", "").strip()
        state_dir_raw = os.getenv("STATE_DIR", ".runtime").strip()
        state_dir: Path | None = None
        if state_dir_raw:
            parsed = Path(state_dir_raw).expanduser()
            state_dir = parsed if parsed.is_absolute() else (get_project_root() / parsed)

        return cls(
            host=os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=max(1, min(65535, int(os.getenv("PORT", "8080")))),
            enable_docs=_parse_bool(os.getenv("ENABLE_DOCS"), True),
            api_key=os.getenv("API_KEY", "").strip(),
            default_text_priority=_parse_priority(os.getenv("DEFAULT_TEXT_PRIORITY"), ("codex", "agy")),
            default_image_priority=_parse_priority(os.getenv("DEFAULT_IMAGE_PRIORITY"), ("codex", "agy")),
            provider_cooldown_seconds=max(1.0, float(os.getenv("PROVIDER_COOLDOWN_SECONDS", "3600"))),
            codex_cli_path=os.getenv("CODEX_CLI_PATH", "codex").strip() or "codex",
            codex_home=Path(codex_home_raw).expanduser() if codex_home_raw else (Path.home() / ".codex"),
            codex_default_text_model=os.getenv("CODEX_DEFAULT_TEXT_MODEL", "").strip(),
            codex_default_image_model=os.getenv("CODEX_DEFAULT_IMAGE_MODEL", "").strip(),
            codex_text_timeout_seconds=max(1.0, float(os.getenv("CODEX_TEXT_TIMEOUT_SECONDS", "120"))),
            codex_image_timeout_seconds=max(1.0, float(os.getenv("CODEX_IMAGE_TIMEOUT_SECONDS", "300"))),
            codex_fallback_models=_parse_csv(os.getenv("CODEX_FALLBACK_MODELS"), ("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-sol")),
            agy_cli_path=os.getenv("AGY_CLI_PATH", "").strip() or _default_agy_cli_path(),
            agy_default_text_model=os.getenv("AGY_DEFAULT_TEXT_MODEL", "").strip(),
            agy_default_image_model=os.getenv("AGY_DEFAULT_IMAGE_MODEL", "").strip(),
            agy_timeout_seconds=max(1.0, float(os.getenv("AGY_TIMEOUT_SECONDS", "300"))),
            agy_fallback_models=_parse_csv(
                os.getenv("AGY_FALLBACK_MODELS"),
                ("gemini-4-carbon-medium", "gemini-4-neon-high", "claude-sonnet-5-5-medium"),
            ),
            text_concurrency=max(1, int(os.getenv("TEXT_CONCURRENCY", "2"))),
            image_concurrency=max(1, int(os.getenv("IMAGE_CONCURRENCY", "2"))),
            queue_timeout_seconds=max(0.1, float(os.getenv("QUEUE_TIMEOUT_SECONDS", "30"))),
            image_upload_max_bytes=max(1024, int(os.getenv("IMAGE_UPLOAD_MAX_BYTES", str(20 * 1024 * 1024)))),
            state_dir=state_dir,
        )
