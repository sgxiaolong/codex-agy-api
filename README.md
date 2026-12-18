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
Expose your already-logged-in **OpenAI Codex CLI** (`codex`) and **Google Antigravity CLI** (`agy`) as a clean, isolated, **OpenAI-compatible REST API** — with **Chat (SSE & JSON Schema)**, **`gpt-image-2` & Antigravity Image Generation/Editing**, and **quota-only automatic failover**.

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
| OpenAI-compatible `/v1/*` + Swagger `/docs` | ✅ | ❌ | ✅ |
| Chat + SSE streaming + JSON Schema | ✅ | Text only | ✅ |
| Image generation & multi-ref editing (1–4 refs) | Sometimes | Single file | ✅ |
| Isolated `thread_id` artifact pickup + auto cleanup | N/A | ❌ (timestamp scan) | ✅ |
| Read-only sandbox + unused tools disabled | N/A | ❌ | ✅ |
| Quota-only failover + persistent cooldown | Often multi-account pool | ❌ | ✅ |
| Windows process-tree kill (`taskkill /T`) & POSIX `killpg` | N/A | ❌ | ✅ |

---

## Architecture

```mermaid
flowchart LR
    C["OpenAI SDK / curl<br/>Cherry Studio / Dify / n8n"] -->|HTTP + Bearer Key| A["codex-agy-api<br/>FastAPI · OpenAPI 3.1"]
    A --> Q["Bounded Concurrency Queues<br/>& Quota Cooldown Store"]
    Q -->|Primary / Explicit| X["codex CLI<br/>exec (read-only) · debug models · login status"]
    Q -->|Quota-only Failover| Y["agy CLI<br/>headless JSON · image-generator handoff"]
    X -->|"$CODEX_HOME/generated_images/&lt;thread_id&gt;"| P["Pillow Validation<br/>none / fit / contain → PNG"]
    Y -->|"Per-request temp handoff"| P
    P --> C
```

- **Auth stays inside the official CLIs**: Codex auth is checked via `codex login status` and refreshed solely by `codex`; AGY auth is handled solely by `agy`.
- **Quota-only failover**: Only explicit rate-limit / quota exhaustion triggers cooldown and moves to the next provider. Timeouts, auth errors, invalid arguments, and CLI crashes fail fast without silently switching models.
- **Safe by default**: Binds to `127.0.0.1` with optional `API_KEY`. Binding to `0.0.0.0` without `API_KEY` is refused at startup (and returns `503` if forced).

---

## Prerequisites

Install and sign in to **at least one** of the two official CLIs (both for automatic failover):

- **OpenAI Codex CLI** (`>= 0.172.0` recommended, with native `image_generation` support):
  ```bash
  npm install -g @openai/codex
  codex login
  codex login status   # Expected: Logged in using ChatGPT (or API key)
  ```
- **Google Antigravity CLI** (`agy`):
  Install from [antigravity.google](https://antigravity.google/) and complete login (`agy --version`).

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
codex-agy-api
```

Open interactive Swagger docs at **http://127.0.0.1:8080/docs** and check readiness:

```bash
curl http://127.0.0.1:8080/readiness
```

### Use with the Official OpenAI Python SDK

```python
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-dev")

# 1. Chat (streaming SSE)
stream = client.chat.completions.create(
    model="codex/gpt-6.1-sol",  # or "agy/gemini-4-carbon-medium" or "auto"
    messages=[{"role": "user", "content": "Explain the CAP theorem in 3 bullet points."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)

# 2. Image generation (gpt-image-2 via Codex, auto-failover to AGY on quota limit)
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
curl -X POST http://127.0.0.1:8080/v1/images/raw \
  -F "prompt=Clean flat vector rocket icon on pure white background" \
  -F "size=800x800" \
  -F "resize_mode=fit" \
  -F "provider_priority=codex,agy" \
  --output rocket.png

# Structured JSON Schema output
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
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

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness probe (`{"status": "ok"}`). |
| `GET` | `/readiness` | Checks `codex` (via `codex login status`), `agy` binary, auth config, queue stats, and active cooldowns. Consumes no quota. |
| `GET` | `/v1/models` | OpenAI-compatible model list (`?provider=codex\|agy&force_refresh=true`). |
| `POST` | `/v1/chat/completions` | Chat completions with `stream` (SSE) and `response_format` (`text` / `json_object` / `json_schema`). |
| `POST` | `/v1/images/generations` | Text-to-image returning OpenAI `b64_json` (`n=1`). |
| `POST` | `/v1/images/edits` | Multipart image-to-image / edit (1–4 images, accepts both `image` and `image[]`). |
| `POST` | `/v1/images/raw` | Multipart endpoint (0–4 images) returning raw `image/png` bytes directly. |

### Routing & Resize Controls

- **Model routing**:
  - `auto` / omitted / `gpt-image-2`: follows `DEFAULT_TEXT_PRIORITY` or `DEFAULT_IMAGE_PRIORITY`.
  - Prefixed (`codex/gpt-6.1-sol`, `agy/gemini-4-carbon-medium`): pins that provider (unless `X-Provider-Priority` appends a fallback).
  - Bare name (`gpt-*`, `o1*`, `o3*`, `o4*` → `codex`; `gemini-*`, `claude-*` → `agy`): routes automatically with the remaining provider as quota-only fallback.
- **Per-request failover header**: `X-Provider-Priority: agy,codex` (or `codex` to disable failover).
- **Image `resize_mode`** (applies when `size` is `WxH`):
  - `none` *(default)*: returns the native generated PNG untouched (no surprise cropping).
  - `fit`: aspect-preserving center crop to exact `WxH`.
  - `contain`: aspect-preserving pad to exact `WxH` (transparent when `background=transparent`, else white).

### Connecting to GUI Clients

In **Cherry Studio**, **Open WebUI**, **Dify**, or **n8n**, add an **OpenAI-compatible** provider:
- **Base URL**: `http://127.0.0.1:8080/v1`
- **API Key**: your `API_KEY` (or any placeholder string if running keyless on `127.0.0.1`)

---

## Configuration

Copy `.env.example` to `.env` to customize. Key variables:

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8080` | Bind address and port. |
| `API_KEY` | *(empty)* | Bearer token for `/v1/*`. **Required** on non-loopback hosts. |
| `ENABLE_DOCS` | `true` | Toggle `/docs`, `/redoc`, and `/openapi.json`. |
| `DEFAULT_TEXT_PRIORITY` | `codex,agy` | Default text provider order. |
| `DEFAULT_IMAGE_PRIORITY` | `codex,agy` | Default image provider order. |
| `PROVIDER_COOLDOWN_SECONDS` | `3600` | Default cooldown after quota exhaustion (overridden when upstream returns reset duration). |
| `CODEX_CLI_PATH` / `CODEX_HOME` | `codex` / `~/.codex` | Official Codex CLI binary and home directory. |
| `AGY_CLI_PATH` | `agy` (auto-detected on Windows) | Official Antigravity CLI binary. |
| `TEXT_CONCURRENCY` / `IMAGE_CONCURRENCY` | `2` / `2` | Max concurrent CLI subprocesses per capability. |
| `QUEUE_TIMEOUT_SECONDS` | `30` | Max wait for a slot before returning HTTP `503`. |
| `STATE_DIR` | `.runtime` | Optional directory for catalog cache and cooldown persistence (set empty to disable). |

See [docs/README.md](docs/README.md) for architecture notes and Docker deployment details.

---

## Known Limitations

- **Subprocess overhead**: Each request spawns an official CLI process (typically a few seconds for text, ~30–40s for images). A persistent `codex app-server` transport is a planned future improvement.
- **Native image parameters**: Codex's built-in `image_gen.imagegen` currently fixes `quality=auto` and `size=auto`; `size` is passed as aspect-ratio guidance and optionally post-processed via Pillow (`resize_mode`). Only `n=1` and `response_format=b64_json` are supported.
- **Model catalog discovery**: Codex model listing uses `codex debug models` (gated by `codex login status` so logged-out hosts never expose the bundled catalog). If a future CLI release changes that command's schema, the server gracefully falls back to cached or `CODEX_FALLBACK_MODELS` entries.
- **AGY streaming**: `agy --output-format json` emits the full JSON envelope on completion, so SSE requests routed to AGY emit the completed text in one chunk followed by `[DONE]`.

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
- **Intended strictly for personal, single-user local development and automation.** Do **not** use this project to build multi-account pools, rotate consumer subscriptions, or resell/share personal plans as a public API. For high-concurrency, multi-tenant, or commercial workloads, use official pay-as-you-go API keys (`OPENAI_API_KEY` / Gemini API) or an authorized API provider.

---

## Sponsors & Contact

If `codex-agy-api` saves you time, consider leaving a ⭐ on GitHub!

For sponsorships, official API provider partnerships, or bug reports, please open a [GitHub Issue](https://github.com/sgxiaolong/codex-agy-api/issues) or reach out via the contact details on [@sgxiaolong](https://github.com/sgxiaolong).

## License

[MIT](LICENSE)
