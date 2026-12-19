"""Command-line entrypoint for running `codex-agy-api` and managing Codex profiles."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any

import uvicorn

from codex_agy_api import __version__
from codex_agy_api.agy_profiles import (
    AgyProfileStore,
    build_agy_env,
    build_agy_login_command_hint,
    supports_isolated_agy_profiles,
    windows_isolation_unsupported_message,
)
from codex_agy_api.app import create_app
from codex_agy_api.config import Settings, cli_environment, is_loopback_host
from codex_agy_api.cooldown import CooldownStore
from codex_agy_api.errors import ProviderError
from codex_agy_api.process import check_codex_login_status, find_agy_executable, find_codex_executable
from codex_agy_api.profiles import CodexProfile, CodexProfileStore, build_login_command_hint
from codex_agy_api.providers.agy import AgyProvider
from codex_agy_api.router import ProviderRouter, agy_cooldown_key, codex_cooldown_key, create_agy_profile_store, create_profile_store


def _add_profiles_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    profiles_parser = subparsers.add_parser(
        "profiles",
        aliases=["profile"],
        help="Manually create, list, login, activate, and delete isolated Codex profiles.",
    )
    actions = profiles_parser.add_subparsers(dest="profile_action", required=True)

    list_parser = actions.add_parser("list", help="List managed Codex profiles.")
    list_parser.add_argument("--no-status", action="store_true", help="Skip running `codex login status`.")
    list_parser.add_argument("--json", action="store_true", help="Output machine-readable JSON.")

    create_parser = actions.add_parser("create", help="Create a new isolated CODEX_HOME directory.")
    create_parser.add_argument("name", help="Profile name (e.g. work, personal).")
    create_parser.add_argument("--activate", action="store_true", help="Immediately activate the new profile.")

    use_parser = actions.add_parser("use", help="Manually switch the active Codex profile (no restart required).")
    use_parser.add_argument("name", help="Profile name to activate.")

    actions.add_parser(
        "use-next",
        help="Set the next non-cooling Codex profile as the manual default. Configure rotation in the panel.",
    )

    actions.add_parser("deactivate", help="Clear the active Codex profile selection.")

    status_parser = actions.add_parser("status", help="Check login status of a specific or active profile.")
    status_parser.add_argument("name", nargs="?", default=None, help="Profile name (defaults to active profile).")

    login_parser = actions.add_parser("login", help="Run official `codex login` with the profile's CODEX_HOME.")
    login_parser.add_argument("name", help="Profile name to log in.")
    login_parser.add_argument(
        "codex_args",
        nargs=argparse.REMAINDER,
        help="Optional extra flags passed through to `codex login` (e.g. -- --device-auth).",
    )

    logout_parser = actions.add_parser("logout", help="Run official `codex logout` with the profile's CODEX_HOME.")
    logout_parser.add_argument("name", help="Profile name to log out.")

    delete_parser = actions.add_parser("delete", help="Delete a profile and its CODEX_HOME directory.")
    delete_parser.add_argument("name", help="Profile name to delete.")
    delete_parser.add_argument("--force", action="store_true", help="Allow deleting an active or rotating profile, except the last rotation member.")


def _add_agy_profiles_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    agy_parser = subparsers.add_parser(
        "agy-profiles",
        aliases=["agy-profile"],
        help="Manually manage isolated AGY profiles (Linux/WSL2/Docker) and query official `/usage` quota.",
    )
    actions = agy_parser.add_subparsers(dest="agy_action", required=True)

    list_parser = actions.add_parser("list", help="List managed AGY profiles.")
    list_parser.add_argument("--usage", action="store_true", help="Also query `agy -p /usage` for each profile.")
    list_parser.add_argument("--json", action="store_true", help="Output machine-readable JSON.")

    create_parser = actions.add_parser("create", help="Create a new isolated AGY profile directory.")
    create_parser.add_argument("name", help="Profile name (e.g. team-a, personal).")
    create_parser.add_argument("--activate", action="store_true", help="Immediately activate the new profile.")
    create_parser.add_argument(
        "--proxy",
        default="",
        help="Optional standard proxy URL (http, https, socks5, or socks5h).",
    )

    use_parser = actions.add_parser("use", help="Manually switch the active AGY profile (no restart required).")
    use_parser.add_argument("name", help="Profile name to activate.")

    use_best_parser = actions.add_parser(
        "use-best",
        help="Manually query `/usage` and switch to the AGY profile with the highest remaining quota.",
    )
    use_best_parser.add_argument(
        "--group",
        choices=["all", "gemini", "claude"],
        default="all",
        help="Target quota group to compare (default: all).",
    )
    use_best_parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force-refresh official `/usage` for all non-cooldown candidates.",
    )

    actions.add_parser("deactivate", help="Clear the active AGY profile selection.")

    proxy_parser = actions.add_parser("proxy", help="Set or clear the optional proxy URL for an AGY profile.")
    proxy_parser.add_argument("name", help="Profile name.")
    proxy_parser.add_argument("proxy_url", help="Proxy URL (http/https/socks5/socks5h), or 'clear' to use direct.")

    login_parser = actions.add_parser(
        "login",
        help="Run official interactive `agy acp --login` with the profile's isolated HOME and --gemini-dir.",
    )
    login_parser.add_argument("name", help="Profile name to log in.")

    usage_parser = actions.add_parser(
        "usage",
        help="Query official `agy -p /usage --output-format json` (zero token cost).",
    )
    usage_parser.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Profile name (defaults to active profile on Linux/WSL2/Docker, or host account on Windows).",
    )
    usage_parser.add_argument("--json", action="store_true", help="Output machine-readable JSON.")

    delete_parser = actions.add_parser("delete", help="Delete an AGY profile and its isolated HOME directory.")
    delete_parser.add_argument("name", help="Profile name to delete.")
    delete_parser.add_argument("--force", action="store_true", help="Allow deleting an active or rotating profile, except the last rotation member.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codex-agy-api",
        description="Run a local OpenAI-compatible API server backed by official codex and agy CLIs.",
    )
    parser.add_argument("--host", default=None, help="Bind host (default: HOST env or 127.0.0.1).")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: PORT env or 8080).")
    parser.add_argument("--no-docs", action="store_true", help="Disable /docs, /redoc, and /openapi.json.")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level (default: info).")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command")
    _add_profiles_subparser(subparsers)
    _add_agy_profiles_subparser(subparsers)
    return parser


def _require_store(settings: Settings) -> CodexProfileStore:
    store = create_profile_store(settings)
    if store is None:
        raise ProviderError("Codex profile storage is disabled; configure STATE_DIR or CODEX_PROFILES_DIR.")
    return store


def _open_cooldowns(settings: Settings) -> CooldownStore:
    state_dir = settings.resolved_state_dir
    return CooldownStore(
        state_file=(state_dir / "cooldowns.json") if state_dir is not None else None,
        default_cooldown_seconds=settings.provider_cooldown_seconds,
    )


def _run_codex_auth_command(
    settings: Settings,
    profile: CodexProfile,
    subcommand: str,
    extra_args: list[str] | None = None,
) -> int:
    if not profile.codex_home.is_dir():
        print(f"Error: Codex profile '{profile.name}' directory is missing: {profile.codex_home}", file=sys.stderr)
        return 1
    executable = find_codex_executable(settings.codex_cli_path)
    if not executable:
        print(f"Error: Codex CLI executable not found: {settings.codex_cli_path}", file=sys.stderr)
        return 1
    forwarded = list(extra_args or [])
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    # 仅注入该 Profile 对应的 CODEX_HOME，由官方 codex CLI 直接在前台完成交互式登录/登出。
    env = cli_environment()
    env["CODEX_HOME"] = str(profile.codex_home)
    completed = subprocess.run([executable, subcommand, *forwarded], env=env, shell=False, check=False)
    return int(completed.returncode)


def _handle_profiles_list(args: argparse.Namespace, settings: Settings, store: CodexProfileStore) -> int:
    profiles = store.list_profiles()
    active = store.get_active_profile()
    cooldowns = _open_cooldowns(settings)
    records: list[dict[str, Any]] = []
    for item in profiles:
        login_status: str | None = None
        logged_in: bool | None = None
        if not args.no_status:
            if item.codex_home.is_dir():
                login_status = check_codex_login_status(
                    codex_home=item.codex_home,
                    cli_path=settings.codex_cli_path,
                )
                logged_in = bool(login_status)
            else:
                logged_in = False
        records.append(
            {
                "name": item.name,
                "active": item.active,
                "created_at": item.created_at,
                "codex_home": str(item.codex_home),
                "logged_in": logged_in,
                "login_status": login_status,
                "cooldown_seconds": round(cooldowns.remaining(codex_cooldown_key(item.name)), 1),
            }
        )
    if args.json:
        print(
            json.dumps(
                {
                    "active_profile": active.name if active else None,
                    "profiles_dir": str(store.profiles_dir),
                    "profiles": records,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if not records:
        print(f"No Codex profiles found in {store.profiles_dir}.")
        print("Create one with: codex-agy-api profiles create <name> --activate")
        return 0
    for rec in records:
        marker = "*" if rec["active"] else " "
        if rec["logged_in"] is None:
            auth_label = "unchecked"
        elif rec["logged_in"]:
            auth_label = rec["login_status"] or "logged_in"
        else:
            auth_label = "not_logged_in"
        cooldown_suffix = f" [cooldown {rec['cooldown_seconds']}s]" if rec["cooldown_seconds"] > 0 else ""
        print(f"{marker} {rec['name']}\t{auth_label}{cooldown_suffix}\t{rec['codex_home']}")
    return 0


def _handle_profiles_command(args: argparse.Namespace, settings: Settings) -> int:
    store = _require_store(settings)
    action = args.profile_action
    if action == "list":
        return _handle_profiles_list(args, settings, store)
    if action == "create":
        profile = store.create_profile(args.name, activate=bool(args.activate))
        print(f"Created profile '{profile.name}' at {profile.codex_home}")
        if profile.active:
            print(f"Active profile is now '{profile.name}'.")
        else:
            print(f"Activate it later with: codex-agy-api profiles use {profile.name}")
        print(f"Log in with: {build_login_command_hint(profile.name)}")
        return 0
    if action == "use":
        profile = store.activate_profile(args.name)
        print(f"Active profile switched to '{profile.name}' ({profile.codex_home}).")
        return 0
    if action == "use-next":
        router = ProviderRouter(settings, profile_store=store)
        activated, prev_name = router.activate_next_codex_profile()
        print(
            f"Active Codex profile switched from '{prev_name or 'none'}' to '{activated.profile.name}' "
            f"({activated.profile.codex_home})."
        )
        return 0
    if action == "deactivate":
        store.deactivate_profile()
        print("Cleared active Codex profile.")
        return 0
    if action == "status":
        if args.name:
            profile = store.get_profile(args.name)
        else:
            active = store.get_active_profile()
            if active is None:
                print("No active Codex profile is selected.", file=sys.stderr)
                return 1
            profile = active
        if not profile.codex_home.is_dir():
            print(f"Profile '{profile.name}' directory is missing: {profile.codex_home}", file=sys.stderr)
            return 1
        status = check_codex_login_status(codex_home=profile.codex_home, cli_path=settings.codex_cli_path)
        if not status:
            print(f"{profile.name}: not logged in ({profile.codex_home})")
            return 1
        print(f"{profile.name}: {status} ({profile.codex_home})")
        return 0
    if action == "login":
        profile = store.get_profile(args.name)
        return _run_codex_auth_command(settings, profile, "login", args.codex_args)
    if action == "logout":
        profile = store.get_profile(args.name)
        return _run_codex_auth_command(settings, profile, "logout")
    if action == "delete":
        removed = ProviderRouter(settings, profile_store=store).delete_codex_profile(args.name, force=bool(args.force))
        print(f"Deleted profile '{removed.name}' ({removed.codex_home}).")
        return 0
    return 2


def _require_agy_store(settings: Settings) -> AgyProfileStore:
    store = create_agy_profile_store(settings)
    if store is None:
        raise ProviderError("AGY profile storage is disabled; configure STATE_DIR or AGY_PROFILES_DIR.")
    return store


def _format_usage_summary(usage: dict[str, Any]) -> list[str]:
    if not usage.get("ok"):
        return [f"  error: {usage.get('error') or 'unknown error'}"]
    lines: list[str] = []
    for group in usage.get("groups") or []:
        lines.append(f"  [{group.get('name') or 'Group'}]")
        for bucket in group.get("buckets") or []:
            window = bucket.get("window") or bucket.get("name") or "?"
            if bucket.get("disabled"):
                lines.append(f"    - {window}: disabled")
                continue
            pct = bucket.get("remaining_percent")
            pct_text = f"{pct}%" if pct is not None else "n/a"
            reset = f" (resets {bucket['reset_time']})" if bucket.get("reset_time") else ""
            lines.append(f"    - {window}: {pct_text}{reset}")
    return lines or ["  (no quota buckets reported)"]


def _handle_agy_usage(args: argparse.Namespace, settings: Settings) -> int:
    profile_name: str | None = None
    profile_home = None
    proxy_url = ""
    if args.name:
        if not supports_isolated_agy_profiles():
            print(f"Error: {windows_isolation_unsupported_message()}", file=sys.stderr)
            return 1
        profile = _require_agy_store(settings).get_profile(args.name)
        profile_name = profile.name
        profile_home = profile.home_dir
        proxy_url = profile.proxy_url
    elif supports_isolated_agy_profiles():
        store = create_agy_profile_store(settings)
        if store is not None:
            active = store.get_active_profile()
            if active is None:
                print(
                    "Error: No active AGY profile is selected. Run `codex-agy-api agy-profiles create <name> --activate` first.",
                    file=sys.stderr,
                )
                return 1
            profile_name = active.name
            profile_home = active.home_dir
            proxy_url = active.proxy_url

    provider = AgyProvider(
        cli_path=settings.agy_cli_path,
        profile_home=profile_home,
        proxy_url=proxy_url,
        transport="headless",
    )
    usage = provider.get_usage(force_refresh=True)
    payload = {**usage, "profile": profile_name}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if usage.get("ok") else 1
    label = f"AGY profile '{profile_name}'" if profile_name else "AGY (host account)"
    print(f"{label} quota (via official `agy -p /usage`):")
    for line in _format_usage_summary(usage):
        print(line)
    return 0 if usage.get("ok") else 1


def _handle_agy_profiles_list(args: argparse.Namespace, settings: Settings, store: AgyProfileStore) -> int:
    profiles = store.list_profiles()
    active = store.get_active_profile()
    cooldowns = _open_cooldowns(settings)
    records: list[dict[str, Any]] = []
    for item in profiles:
        usage: dict[str, Any] | None = None
        if args.usage:
            provider = AgyProvider(
                cli_path=settings.agy_cli_path,
                profile_home=item.home_dir,
                proxy_url=item.proxy_url,
                transport="headless",
            )
            usage = provider.get_usage(force_refresh=True)
        records.append(
            {
                "name": item.name,
                "active": item.active,
                "created_at": item.created_at,
                "home_dir": str(item.home_dir),
                "proxy": item.masked_proxy,
                "has_proxy": bool(item.proxy_url),
                "cooldown_seconds": round(cooldowns.remaining_for(agy_cooldown_key(item.name)), 1),
                "cooldown_groups": cooldowns.group_timers(agy_cooldown_key(item.name)),
                "usage": usage,
            }
        )
    if args.json:
        print(
            json.dumps(
                {
                    "active_profile": active.name if active else None,
                    "profiles_dir": str(store.profiles_dir),
                    "profiles": records,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if not records:
        print(f"No AGY profiles found in {store.profiles_dir}.")
        print("Create one with: codex-agy-api agy-profiles create <name> --activate")
        return 0
    for rec in records:
        marker = "*" if rec["active"] else " "
        proxy_label = rec["proxy"] or "direct"
        cooldown_suffix = f" [cooldown {rec['cooldown_seconds']}s]" if rec["cooldown_seconds"] > 0 else ""
        for group, seconds in rec["cooldown_groups"].items():
            cooldown_suffix += f" [{group} {seconds}s]"
        print(f"{marker} {rec['name']}\tproxy={proxy_label}{cooldown_suffix}\t{rec['home_dir']}")
        if rec["usage"] is not None:
            for line in _format_usage_summary(rec["usage"]):
                print(line)
    return 0


def _handle_agy_profiles_command(args: argparse.Namespace, settings: Settings) -> int:
    action = args.agy_action
    if action == "usage":
        return _handle_agy_usage(args, settings)
    if not supports_isolated_agy_profiles():
        print(f"Error: {windows_isolation_unsupported_message()}", file=sys.stderr)
        return 1
    store = _require_agy_store(settings)
    if action == "list":
        return _handle_agy_profiles_list(args, settings, store)
    if action == "create":
        profile = store.create_profile(args.name, activate=bool(args.activate), proxy_url=args.proxy or "")
        print(f"Created AGY profile '{profile.name}' at {profile.home_dir}")
        if profile.masked_proxy:
            print(f"Proxy: {profile.masked_proxy}")
        if profile.active:
            print(f"Active AGY profile is now '{profile.name}'.")
        else:
            print(f"Activate it later with: codex-agy-api agy-profiles use {profile.name}")
        print(f"Log in with: {build_agy_login_command_hint(profile.name)}")
        return 0
    if action == "use":
        profile = store.activate_profile(args.name)
        print(f"Active AGY profile switched to '{profile.name}' ({profile.home_dir}).")
        return 0
    if action == "use-best":
        router = ProviderRouter(settings, agy_profile_store=store, agy_profiles_supported=True)
        activated, prev_name, score, _refreshed = router.activate_best_agy_profile(
            group=args.group,
            force_refresh=bool(args.refresh),
        )
        print(
            f"Active AGY profile switched from '{prev_name or 'none'}' to '{activated.profile.name}' "
            f"({score.group_name}: {score.remaining_percent}% — {score.summary})."
        )
        return 0
    if action == "deactivate":
        store.deactivate_profile()
        print("Cleared active AGY profile.")
        return 0
    if action == "proxy":
        raw_proxy = "" if args.proxy_url.strip().lower() in {"clear", "none", "direct", "-"} else args.proxy_url
        profile = store.set_proxy(args.name, raw_proxy)
        print(f"AGY profile '{profile.name}' proxy set to: {profile.masked_proxy or 'direct'}")
        return 0
    if action == "login":
        profile = store.get_profile(args.name)
        if not profile.home_dir.is_dir():
            print(f"Error: AGY profile '{profile.name}' directory is missing: {profile.home_dir}", file=sys.stderr)
            return 1
        executable = find_agy_executable(settings.agy_cli_path)
        if not executable:
            print(f"Error: Antigravity CLI (agy) executable not found: {settings.agy_cli_path}", file=sys.stderr)
            return 1
        profile.gemini_dir.mkdir(parents=True, exist_ok=True)
        # 在前台运行官方 `agy acp --login`，仅注入隔离 HOME、屏蔽 D-Bus keyring 与可选代理，绝不触碰 token 文件。
        env = build_agy_env(profile_home=profile.home_dir, proxy_url=profile.proxy_url)
        completed = subprocess.run(
            [executable, "acp", "--login", "--gemini-dir", str(profile.gemini_dir), "--disable-telemetry"],
            env=env,
            shell=False,
            check=False,
        )
        return int(completed.returncode)
    if action == "delete":
        router = ProviderRouter(settings, agy_profile_store=store, agy_profiles_supported=True)
        removed = router.delete_agy_profile(args.name, force=bool(args.force))
        print(f"Deleted AGY profile '{removed.name}' ({removed.home_dir}).")
        return 0
    return 2


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.command in {"profiles", "profile"}:
        try:
            return _handle_profiles_command(args, settings)
        except ProviderError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    if args.command in {"agy-profiles", "agy-profile"}:
        try:
            return _handle_agy_profiles_command(args, settings)
        except ProviderError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    if args.host:
        settings.host = args.host
    if args.port is not None:
        settings.port = args.port
    if args.no_docs:
        settings.enable_docs = False

    if settings.duplicate_api_keys:
        print("Error: CODEX_API_KEY and AGY_API_KEY must be different.", file=sys.stderr)
        return 2
    if settings.is_auth_misconfigured and not is_loopback_host(settings.host):
        print("Error: set CODEX_API_KEY or AGY_API_KEY before binding to a non-loopback host.", file=sys.stderr)
        return 2

    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
