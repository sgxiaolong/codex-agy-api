# Changelog

All notable changes to `codex-agy-api` are documented in this file.

## Unreleased

- **Breaking API change**. Replace the shared `/v1` base and `API_KEY` with `/codex/v1` and `CODEX_API_KEY`, or `/agy/v1` and `AGY_API_KEY`. Keys, model catalogs, queues, account rotation and cooldown administration are scoped to each provider. Exhausted channels return 429 without switching providers. The shared management panel has separate connection guides and concurrency controls.

- Added optional per-provider round-robin routing in the Web panel. Selected profiles share chat and image traffic, skip exhausted accounts, and rejoin after cooldown. Manual defaults and explicit request headers remain available.

## [0.1.1] - 2026-12-19

### Added
- **AGY ACP persistent transport**: Chat requests routed to `agy` now default to a persistent `agy acp --stdio` process with true SSE streaming, a workspace-local `tools: []` bridge agent (`AGY_ACP_TOOLLESS_AGENT=true`, written inside the temp ACP working dir without modifying `~/.gemini`), per-session isolation, model/thought-level mapping, `max_tokens` auto-continuation, crash auto-restart, and idle recycling (`AGY_TRANSPORT`, `AGY_ACP_RECYCLE_SESSIONS`, `AGY_ACP_PREWARM`).
- **AGY soft-error interception**: Detects canned prompt-filter blocks, verification-required notices, license/disabled-account messages, and `⚠ API error ...` status lines before releasing the first streaming chunk.
- **OpenAI Responses API & client-side tool calling**: Added `POST /v1/responses` (including `function` and `custom` tools) and `<tool_calls>` text-protocol tool calling with streaming tag filtering across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.
- **Anthropic Messages API**: Added `POST /v1/messages` and `POST /v1/messages/count_tokens` with `thinking`, `tool_use`/`tool_result`, images, and UTF-8 plain-text documents.
- **Multimodal chat, history pruning & SSE heartbeats**: Supports `data:` URI and SSRF-guarded `http(s)` image URLs, UTF-8 plain-text file attachments, smart prompt pruning (`AGY_MAX_PROMPT_CHARS`), thinking stream passthrough, model aliases/date-suffix stripping, nearest `thought_level` fallback, OpenAI `stream_options.include_usage` final SSE usage chunks (for both AGY and Codex streams), Swagger `/docs` `BearerAuth`/`ApiKeyAuth` Authorize support, and periodic SSE keep-alive frames (`SSE_HEARTBEAT_SECONDS`).
- **Selective AGY session cleanup**: Tracks only `sessionId`s created by this gateway and removes expired artifacts after `AGY_CONVERSATION_RETENTION_HOURS` without touching personal user conversations.
- **Manual Codex & AGY profiles, official `/usage` quota & admin endpoints**: Isolated named Codex profiles (strictly manual switching, zero `auth.json` reads); isolated named AGY profiles on Linux/WSL2/Docker (`HOME` + `--gemini-dir`, `DBUS_SESSION_BUS_ADDRESS` unset, optional masked per-profile proxy with basic TCP check, LRU idle ACP cap via `AGY_MAX_ACTIVE_ACP_PROFILES`, strict manual switching / `X-Agy-Profile`, explicit `400 agy_profiles_unsupported` on Windows due to shared `keyring`); official `agy acp --login` CLI & Web panel login wizard (zero token file reads/writes); official `agy -p /usage --output-format json` real-time 5h/weekly quota lookup (10-minute cache, progress bars in the Web panel, and `429` `reset_time` cooldown fallback); manual-only one-click switch helpers (`use-best` / `use-next` in CLI & Web panel, never automatic on `429`); plus `GET /v1/admin/stats` and `POST /v1/admin/cooldowns/{key}/reset`.
- **Built-in Web management panel & zero-quota patrol**: Single-file offline UI with separate PBKDF2 password auth, `HttpOnly`/`SameSite=Strict` sessions, CSRF header & IP rate limit, overview/stats/cooldowns, Codex & AGY profile managers, live concurrency updates, recent event log, chat/image Playground, one-click client snippets, read-only `CHANGELOG.md` update checks, gated systemd self-update, and default-on periodic zero-quota health patrol (`PATROL_INTERVAL_HOURS=6`, checking AGY `/usage` and Codex `login status` with deduplicated warnings and manual "run now" trigger).
- **Deployment helpers**: Added Linux `install.sh` (systemd system or `--user` service) and manual multi-arch (`linux/amd64`, `linux/arm64`) Docker Hub publish GitHub Actions workflow.

## [0.1.0] - 2026-12-18

### Added
- Initial release of `codex-agy-api`: local OpenAI-compatible `/v1/chat/completions`, `/v1/images/generations`, `/v1/images/edits`, `/v1/images/raw`, and `/v1/models` backed by official `codex` and `agy` CLIs.
