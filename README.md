<div align="center">

<img src="assets/banner.svg" alt="codex-agy-api banner" width="100%"/>

<br/><br/>

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-OpenAPI%203.1-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)
[![CI](https://github.com/sgxiaolong/codex-agy-api/actions/workflows/ci.yml/badge.svg)](https://github.com/sgxiaolong/codex-agy-api/actions/workflows/ci.yml)
[![No auth.json scraping](https://img.shields.io/badge/auth.json-Never%20Read-10B981)](#why-codex-agy-api)
[![OS](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-6366F1)](#quickstart)

**English** | [简体中文](README.zh-CN.md)

*Zero token scraping. Zero `auth.json` reads. Zero header spoofing.*
Expose your already-logged-in **OpenAI Codex CLI** (`codex`) and **Google Antigravity CLI** (`agy`) as a clean, isolated, **OpenAI-compatible REST API** — with **Chat Completions & Responses API (true SSE streaming, JSON Schema & client-side tool calling)**, **persistent AGY ACP transport & soft-error interception**, **`gpt-image-2` & Antigravity Image Generation/Editing**, and **independent channel keys, queues and profile rotation**.

</div>

---

## Why `codex-agy-api`?

Most local bridges fall into one of two traps:
1. **OAuth proxies** extract your `access_token` / `refresh_token` from `~/.codex/auth.json` and call undocumented backend endpoints with spoofed headers.
2. **Shell wrapper scripts** invoke `codex exec` in `workspace-write` mode with all tools enabled, scan `generated_images/*/*` by file timestamp (racing under concurrency), skip Windows, and expose no HTTP API.

`codex-agy-api` takes the boring, safe, engineering-first path:

| Capability | OAuth Direct Proxies | Shell Wrapper Scripts | `codex-agy-api` |
| --- | :---: | :---: | :---: |
| Never reads `auth.json` or extracts tokens | ❌ | ✅ | ✅ |
| No spoofed client headers or private URLs | ❌ | ✅ | ✅ |
| **Dual official CLIs** (`codex` + `agy`) | Rarely | Single CLI | ✅ |
| OpenAI-compatible `/{channel}/v1/*` + Swagger `/docs` | ✅ | ❌ | ✅ |
| Chat + SSE streaming + JSON Schema | ✅ | Text only | ✅ |
| Image generation & multi-ref editing (1–4 refs) | Sometimes | Single file | ✅ |
| Isolated `thread_id` artifact pickup + auto cleanup | N/A | ❌ (timestamp scan) | ✅ |
| Read-only sandbox + unused tools disabled | N/A | ❌ | ✅ |
| In-channel rotation + persistent cooldown | Often multi-account pool | ❌ | ✅ |
| Windows process-tree kill (`taskkill /T`) & POSIX `killpg` | N/A | ❌ | ✅ |

---

## Architecture

```mermaid
flowchart LR
    C["OpenAI SDK / curl<br/>Cherry Studio / Dify / n8n"] -->|HTTP + Bearer Key| A["codex-agy-api<br/>FastAPI · OpenAPI 3.1"]
    A -->|/codex/v1| Q1["Codex · text / image"] --> X["codex CLI"]
    A -->|/agy/v1| Q2["AGY · text / image"] --> Y["agy CLI"]
    X -->|"$CODEX_HOME/generated_images/&lt;thread_id&gt;"| P["Pillow Validation<br/>none / fit / contain → PNG"]
    Y -->|"Per-request temp handoff"| P
    P --> C
```

- **Auth stays inside the official CLIs**: Codex auth is checked via `codex login status` and refreshed solely by `codex`; AGY auth is handled solely by `agy`.
- **Independent channels** have separate keys, model catalogs, account rotation and concurrency limits. Quota exhaustion retries accounts within the chosen channel. When every candidate is exhausted, the API returns `429` and `Retry-After`.
- **Migration**. Replace the old `/v1` URL and shared `API_KEY`. Both channels require their own key even on loopback. Missing channel configuration returns `503`. Wrong credentials return `401`. Keys must be distinct.

---

## Prerequisites

Install and sign in to **at least one** of the two official CLIs:

- **OpenAI Codex CLI** (`>= 0.172.0` recommended, with native `image_generation` support):
  ```bash
  npm install -g @openai/codex
  ```
  After installing this server, **explicitly create at least one named profile** (there is no built-in `default` profile and no automatic fallback to `~/.codex`) and authenticate it with the official CLI:
  ```bash
  codex-agy-api profiles create work --activate
  codex-agy-api profiles login work
  codex-agy-api profiles status   # Expected: work: Logged in using ChatGPT (or API key)
  ```
- **Google Antigravity CLI** (`agy`):
  Install from [antigravity.google](https://antigravity.google/) and verify `agy --version`.
  - On **Linux / WSL2 / Docker**, explicitly create and authenticate an isolated AGY profile (no fallback to `~/.gemini`):
    ```bash
    codex-agy-api agy-profiles create main --activate
    codex-agy-api agy-profiles login main
    codex-agy-api agy-profiles usage
    ```
  - On **Windows**, sign in once with `agy` on the host (single host-account mode; see [Known Limitations](#known-limitations) for why isolated AGY profiles are restricted to Linux/WSL2/Docker).

- **Python 3.11+**

---

## Quickstart

```bash
git clone https://github.com/sgxiaolong/codex-agy-api.git
cd codex-agy-api

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -e .
# Before first run set distinct random keys for the desired channels in .env
codex-agy-api
```

| Channel | OpenAI-compatible base URL | Gateway key |
| --- | --- | --- |
| Codex | `http://127.0.0.1:8080/codex/v1` | `CODEX_API_KEY` |
| AGY | `http://127.0.0.1:8080/agy/v1` | `AGY_API_KEY` |

Copy `.env.example` to `.env`. Generate a separate gateway key for each channel with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep upstream credentials separate. Leave an unused channel blank. Restart after editing keys. The installer generates both on first install.

The shared `/panel` provides per-channel connection guides, key reveal and copy, Playground selection, and live text and image limits. Anthropic clients use the base address without the trailing `/v1`.

Open interactive Swagger docs at **http://127.0.0.1:8080/docs** and check readiness:

```bash
curl http://127.0.0.1:8080/readiness
```

### Use with the Official OpenAI Python SDK

```python
import base64
from pathlib import Path
from openai import OpenAI
from dotenv import dotenv_values

keys = dotenv_values(".env")
client = OpenAI(base_url="http://127.0.0.1:8080/codex/v1", api_key=keys["CODEX_API_KEY"])

# 1. Chat (streaming SSE)
stream = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Explain the CAP theorem in 3 bullet points."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)

# 2. Image generation (gpt-image-2 via Codex)
img = client.images.generate(
    model="gpt-image-2",
    prompt="Minimalist isometric clay render of a glowing server rack, soft studio lighting",
    size="1024x1024",
    response_format="b64_json",
)
Path("out.png").write_bytes(base64.b64decode(img.data[0].b64_json))

# 3. Image editing with reference image(s) (1 to 4 files)
with open("out.png", "rb") as ref:
    edited = client.images.edit(
        model="gpt-image-2",
        image=ref,
        prompt="Change the ambient lighting to warm sunset orange, keep geometry identical",
        response_format="b64_json",
    )
Path("edited.png").write_bytes(base64.b64decode(edited.data[0].b64_json))
```

### Quick `curl` for Raw PNG & JSON Schema

```bash
# Raw PNG response (convenient for scripts; supports 0–4 -F "image=@...")
curl -X POST http://127.0.0.1:8080/codex/v1/images/raw \
  -H "Authorization: Bearer $CODEX_API_KEY" \
  -F "prompt=Clean flat vector rocket icon on pure white background" \
  -F "size=800x800" \
  -F "resize_mode=fit" \
  --output rocket.png

# Structured JSON Schema output
curl -X POST http://127.0.0.1:8080/agy/v1/chat/completions \
  -H "Authorization: Bearer $AGY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Extract city and country: Tokyo, Japan"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "location",
        "schema": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"}
          },
          "required": ["city", "country"],
          "additionalProperties": false
        }
      }
    }
  }'
```

---

## Endpoints

Replace `{channel}` with `codex` or `agy`. Send its key via `Authorization: Bearer <key>` or `x-api-key`. Each key also grants profile and cooldown management in its channel.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/panel` | Built-in offline Web management panel (also served at `/` for `Accept: text/html` browsers; separate panel password). |
| `GET` | `/health` | Liveness probe (`{"status": "ok"}`). |
| `GET` | `/readiness` | Checks verified account availability, auth config, queues and cooldowns. Codex uses `codex login status`. AGY requires a successful, authenticated `/usage` check since startup. Unverified, paused and cooling accounts are excluded. After upgrading or signing into AGY via the terminal, explicitly refresh quota once to enable automatic checks. |
| `GET` | `/codex/v1/profiles` | Lists managed Codex profiles (pass `?check_login=true` to probe `codex login status`). |
| `POST` | `/codex/v1/profiles` | Creates a named profile and its isolated `CODEX_HOME` directory (`{"name": "work", "activate": false}`). |
| `POST` | `/codex/v1/profiles/{name}/activate` | Manually switches the active Codex profile (takes effect without restarting). |
| `POST` | `/codex/v1/profiles/deactivate` | Clears the active Codex profile selection. |
| `DELETE` | `/codex/v1/profiles/{name}` | Deletes a profile, its `CODEX_HOME` directory, and cached state (pass `?force=true` to delete the active profile). |
| `GET` | `/agy/v1/usage` | Queries official `agy -p /usage --output-format json` (zero token cost, 10-minute cache; supports `?force_refresh=true` and `X-Agy-Profile`). |
| `GET` | `/agy/v1/profiles` | Lists managed AGY profiles (`supported: false` on Windows; optional `?include_usage=true&force_usage=true`). |
| `POST` | `/agy/v1/profiles` | Creates an isolated AGY profile (Linux/WSL2/Docker only; `{"name": "main", "activate": false, "proxy_url": ""}`). |
| `POST` | `/agy/v1/profiles/{name}/activate` | Manually switches the active AGY profile and closes the previous idle ACP process tree. |
| `POST` | `/agy/v1/profiles/deactivate` | Clears the active AGY profile selection and closes its idle ACP process tree. |
| `PUT` | `/agy/v1/profiles/{name}/proxy` | Sets or clears an optional standard proxy (`http`/`https`/`socks5`/`socks5h`; always masked in responses). |
| `POST` | `/agy/v1/profiles/{name}/proxy/test` | Basic TCP port connectivity test for the profile's configured proxy (no exit-IP lookup). |
| `DELETE` | `/agy/v1/profiles/{name}` | Deletes an AGY profile and its isolated `HOME` directory (pass `?force=true` to delete the active profile). |
| `GET` | `/{channel}/v1/models` | OpenAI-compatible model list (`?force_refresh=true`, optional `X-Codex-Profile` and `X-Agy-Profile`). |
| `POST` | `/{channel}/v1/chat/completions` | Chat completions with `stream` (SSE + heartbeat), images & plain-text files, `response_format`, `tools` / `tool_choice`, `reasoning_effort`, and `reasoning_content`. |
| `POST` | `/{channel}/v1/responses` | OpenAI Responses API (for Codex CLI / agent frameworks) with `stream` (SSE + heartbeat), `instructions`, `text.format`, `reasoning`, images/files, and `function` / `custom` tools. |
| `POST` | `/{channel}/v1/messages` | Anthropic Messages API with `stream` (SSE + heartbeat), `thinking`, `tool_use` / `tool_result`, and image/text documents (Claude Code itself is still rejected upstream by Antigravity). |
| `POST` | `/{channel}/v1/messages/count_tokens` | Anthropic-compatible input token estimate (never downloads remote images or consumes quota). |
| `GET` | `/{channel}/v1/admin/stats` | Today and rolling 7-day per-account success/failure counts, token totals, and active cooldowns. |
| `POST` | `/{channel}/v1/admin/cooldowns/reset` | Clear cooldowns in this channel (or `POST /{channel}/v1/admin/cooldowns/{key}/reset` for a single key such as `agy` or `codex:work`). |
| `POST` | `/{channel}/v1/images/generations` | Text-to-image returning OpenAI `b64_json` (`n=1`). |
| `POST` | `/{channel}/v1/images/edits` | Multipart image-to-image / edit (1–4 images, accepts both `image` and `image[]`). |
| `POST` | `/{channel}/v1/images/raw` | Multipart endpoint (0–4 images) returning raw `image/png` bytes directly. |

### Routing & Resize Controls

- **Fixed routing**. The URL selects the channel. `auto` uses its default model. A conflicting model prefix, profile header, `X-Provider-Priority` header or `provider_priority` field returns `400`. Provider priority environment variables are retired.
- **Optional round-robin routing** is off by default. Sign in to each authorized profile, open **Codex Profiles** or **AGY Profiles** in `/panel`, check **启用自动轮询**, select the accounts, and click **保存轮询设置**. New and recreated profiles require explicit selection. Disabling rotation restores the manual default.
  - Chat, streaming, and images share a name-ordered cursor per provider and server process. A quota error cools down that account and retries the next selected account once per request within that channel. After streaming starts, an error updates the cooldown without replaying the stream.
  - The gateway uses the upstream wait time, then AGY `/usage` reset time when available, then `PROVIDER_COOLDOWN_SECONDS` (default 3600). Expired accounts rejoin on real requests. If all candidates are cooling down, the gateway returns `429` with the earliest `Retry-After`.
  - `X-Codex-Profile` and `X-Agy-Profile` pin the account within that provider without moving its cursor. Settings and cooldowns persist under `STATE_DIR`. On restart each cursor starts with the first eligible profile. AGY rotation requires Linux, WSL2 or Docker.
- **Codex profile management**
  - Each named profile owns an isolated `CODEX_HOME` directory (default `STATE_DIR/codex-profiles/<name>`, overridable via `CODEX_PROFILES_DIR`), with separate model catalog caches and cooldown keys. There is **no built-in `default` profile and no fallback to `~/.codex`**.
  - Set the manual default using the CLI (`codex-agy-api profiles use <name>`) or `/codex/v1/profiles`. Changes take effect immediately.
  - Authenticate or sign out interactively with `codex-agy-api profiles login <name>` (supports pass-through flags such as `-- --device-auth` / `-- --with-api-key`) and `codex-agy-api profiles logout <name>`.
- **AGY profile management & real-time quota**
  - On **Linux / WSL2 / Docker**, each named AGY profile gets an isolated `HOME` and `--gemini-dir <profile>/.gemini` under `AGY_PROFILES_DIR` (default `STATE_DIR/agy-profiles/<name>`), unsets `DBUS_SESSION_BUS_ADDRESS`, and can optionally set a standard proxy (`http`/`https`/`socks5`/`socks5h`, saved with mode `0600` and always masked as `scheme://host[:port]`). Switch manually via CLI (`codex-agy-api agy-profiles`), `/agy/v1/profiles`, the Web panel, or per-request `X-Agy-Profile: <name>` header.
  - Authenticate exclusively through the official `agy acp --login` flow (`codex-agy-api agy-profiles login <name>` or the Web panel login wizard). No `refresh_token` or OAuth token file is ever read or written.
  - Real-time 5h / weekly quota is read via official `agy -p /usage --output-format json` (zero token cost, cached for 10 minutes), shown as progress bars in the Web panel, and used to populate cooldown duration when an AGY `429` omits `retry_after`.
  - Optional **manual-only** one-click switch helpers: "Switch to highest remaining quota" in the Web panel (and `codex-agy-api agy-profiles use-best [--group all|gemini|claude]`) checks cached `/usage` first and refreshes only when needed; for Codex, "Switch to non-cooldown profile" in the Web panel (and `codex-agy-api profiles use-next`) picks the next profile with zero cooldown. Neither ever triggers automatically on `429`.
- **Image `resize_mode`** (applies when `size` is `WxH`):
  - `none` *(default)*: returns the native generated PNG untouched (no surprise cropping).
  - `fit`: aspect-preserving center crop to exact `WxH`.
  - `contain`: aspect-preserving pad to exact `WxH` (transparent when `background=transparent`, else white).

### Connecting to GUI Clients

In **Cherry Studio**, **Open WebUI**, **Dify**, or **n8n**, add an **OpenAI-compatible** provider:
- Create one entry per channel using the addresses and keys above.

---

## Configuration

Copy `.env.example` to `.env` to customize. Key variables:

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8080` | Bind address and port. |
| `CODEX_API_KEY` / `AGY_API_KEY` | empty | Independent client keys. Missing keys disable their channel. |
| `ENABLE_DOCS` | `true` | Toggle `/docs`, `/redoc`, and `/openapi.json`. |
| `PROVIDER_COOLDOWN_SECONDS` | `3600` | Default cooldown after quota exhaustion (overridden when upstream returns reset duration). |
| `CODEX_CLI_PATH` / `CODEX_PROFILES_DIR` | `codex` / `STATE_DIR/codex-profiles` | Official Codex CLI binary and root directory for isolated per-profile `CODEX_HOME` folders. |
| `AGY_CLI_PATH` / `AGY_PROFILES_DIR` / `AGY_MAX_ACTIVE_ACP_PROFILES` | `agy` / `STATE_DIR/agy-profiles` / `0` | Official Antigravity CLI binary, isolated AGY profile root (Linux/WSL2/Docker), and max concurrently running ACP profile processes (`0` auto-sizes to `max(3, rotation members)`, LRU idle eviction). |
| `AGY_TRANSPORT` / `AGY_ACP_RECYCLE_SESSIONS` / `AGY_ACP_PREWARM` / `AGY_ACP_TOOLLESS_AGENT` | `acp` / `100` / `false` / `true` | AGY chat transport (`acp` vs `headless`), idle recycle threshold, startup prewarm, and workspace-local `tools: []` bridge agent (never touches `~/.gemini`). |
| `AGY_MAX_PROMPT_CHARS` / `AGY_MAX_IMAGES` / `AGY_MAX_CONTINUE` | `150000` / `200` / `3` | Smart AGY history pruning budget, max chat images, and max auto-continuations on `max_tokens`. |
| `AGY_CONVERSATION_RETENTION_HOURS` / `AGY_MODEL_ALIASES` | `6` / *(empty)* | Hours to retain gateway-created AGY session artifacts (`0` disables); optional `alias=target` CSV map. |
| `SSE_HEARTBEAT_SECONDS` / `ALLOW_PRIVATE_IMAGE_URLS` | `15` / `false` | SSE keep-alive interval (`0` disables); allow private/loopback image URLs (SSRF guard when `false`). |
| `PANEL_ENABLED` / `PANEL_PASSWORD` | `true` / *(auto)* | Toggle Web panel at `/panel`; leave password empty to auto-generate `<STATE_DIR>/panel-initial-password.txt`. |
| `PANEL_UPDATE_REPO` / `PANEL_UPDATE_CHECK_HOURS` / `PANEL_ENABLE_SELF_UPDATE` | `sgxiaolong/codex-agy-api` / `6` / `false` | Read-only `CHANGELOG.md` check interval (`0` disables) and gated systemd self-update toggle. |
| `PATROL_INTERVAL_HOURS` | `6` | Periodic zero-quota health patrol interval (previously verified AGY `agy -p /usage` + Codex `codex login status`; set `0` to disable; never auto-switches). |
| `CODEX_TEXT_CONCURRENCY` / `CODEX_IMAGE_CONCURRENCY` | 2 / 2 | Independent Codex text and image limits. |
| `AGY_TEXT_CONCURRENCY` / `AGY_IMAGE_CONCURRENCY` | 2 / 2 | Independent AGY text and image limits. Saved panel settings override these defaults. |
| `QUEUE_TIMEOUT_SECONDS` | `30` | Max wait for a slot before returning HTTP `503`. |
| `STATE_DIR` | `.runtime` | Optional directory for catalog cache and cooldown persistence (set empty to disable). |

See [docs/README.md](docs/README.md) for architecture notes and Docker deployment details.

---

## Known Limitations

- **Subprocess overhead**: `codex exec` and AGY image generation still spawn a fresh CLI process per request. AGY chat now defaults to a persistent **`agy acp --stdio`** process with true streaming (set `AGY_TRANSPORT=headless` to revert or `AGY_ACP_PREWARM=true` to prewarm at startup).
- **Native image parameters**: Codex's built-in `image_gen.imagegen` currently fixes `quality=auto` and `size=auto`; `size` is passed as aspect-ratio guidance and optionally post-processed via Pillow (`resize_mode`). Only `n=1` and `response_format=b64_json` are supported.
- **Model catalog discovery**: Codex model listing uses `codex debug models` (gated by `codex login status` so logged-out hosts never expose the bundled catalog). If a future CLI release changes that command's schema, the server gracefully falls back to cached or `CODEX_FALLBACK_MODELS` entries.
- **AGY soft errors & tool calling**: Canned AGY replies returned as plain text (prompt-filter blocks, verification notices, or `⚠ API error ...` lines) are intercepted before emitting the first streaming chunk and mapped to structured OpenAI errors. Client-side `tools` use a `<tool_calls>` text protocol with streaming tag filtering and early `session/cancel` once `</tool_calls>` closes; all `session/request_permission` callbacks are rejected.
- **AGY profiles on Windows**: Because `agy.exe` on Windows falls back to the shared OS Credential Manager (`keyring`) even when `HOME` and `--gemini-dir` are overridden, isolated AGY profiles are restricted to Linux / WSL2 / Docker. Windows keeps single host-account AGY (including `/agy/v1/usage`) and returns `400 agy_profiles_unsupported` if you attempt to create an AGY profile or pass `X-Agy-Profile`.
- **AGY streaming**: True token-level streaming is enabled by default via `acp` (structured JSON output is still buffered and validated before emitting). Single-chunk SSE only applies when `AGY_TRANSPORT=headless`.

---

## Development & Tests

All unit tests run completely offline using lightweight Python subprocess fixtures (zero quota consumed):

```bash
pip install -e ".[dev]"
python -B -X utf8 -m unittest discover -s tests -v
```

---

## Disclaimer & Compliance

This project is an **independent, unofficial** utility and is not affiliated with, endorsed by, or sponsored by OpenAI or Google.

- It invokes only the official `codex` and `agy` CLI binaries installed and authenticated by you. It never extracts tokens from `auth.json` or spoofs private client headers.
- **Intended strictly for personal, single-user local development and automation.** Do **not** resell or share personal plans as a public API. For high-concurrency, multi-tenant, or commercial workloads, use official pay-as-you-go API keys (`OPENAI_API_KEY` / Gemini API) or an authorized API provider.

---

## Sponsors & Contact

If `codex-agy-api` saves you time, consider leaving a ⭐ on GitHub!

For sponsorships, official API provider partnerships, or bug reports, please open a [GitHub Issue](https://github.com/sgxiaolong/codex-agy-api/issues) or reach out via the contact details on [@sgxiaolong](https://github.com/sgxiaolong).

## License

[MIT](LICENSE)

## Performance monitoring

The authenticated panel samples host CPU, RAM, swap and service process RSS every five seconds. Each text or image queue retains up to 512 released requests, including queue time and full stream duration. Successful requests have their own mean and P95. Failed and interrupted requests have a separate mean. Queue timeouts, upstream attempts, quota events and peaks reset on restart. Daily and seven-day usage retain their existing persistence. See [operations](docs/README.md).

## Codex device login in the panel

Open Codex Profiles, choose a named profile and select the login wizard. Enter the one-time code only on the official OpenAI device page. The panel confirms completion via the CLI and keeps the existing rotation selection. If a session is lost, an authenticated administrator can stop its pending attempt from the profile row. See [operations](docs/README.md).
