"""Command-line entrypoint for running `codex-agy-api`."""
from __future__ import annotations

import argparse
import sys

import uvicorn

from codex_agy_api import __version__
from codex_agy_api.app import create_app
from codex_agy_api.config import Settings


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.host:
        settings.host = args.host
    if args.port is not None:
        settings.port = args.port
    if args.no_docs:
        settings.enable_docs = False

    if settings.is_auth_misconfigured:
        print(
            "Error: refusing to bind to a non-loopback host without API_KEY set.\n"
            "Set API_KEY in your environment (or .env), or bind to 127.0.0.1.",
            file=sys.stderr,
        )
        return 2

    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
