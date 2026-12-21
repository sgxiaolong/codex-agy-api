<div align="center">

<img src="assets/banner.svg" alt="codex-agy-api banner" width="100%"/>

<br/><br/>

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-OpenAPI%203.1-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)
[![CI](https://github.com/sgxiaolong/codex-agy-api/actions/workflows/ci.yml/badge.svg)](https://github.com/sgxiaolong/codex-agy-api/actions/workflows/ci.yml)
[![不读 auth.json](https://img.shields.io/badge/auth.json-零读取-10B981)](#为什么做-codex-agy-api)
[![支持平台](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-6366F1)](#快速开始)

[English](README.md) | **简体中文**

**不读 `auth.json` · 不抽令牌 · 不伪造请求头**
把本机已登录的官方 **OpenAI Codex CLI（`codex`）** 与 **Google Antigravity CLI（`agy`）** 统一封装为干净、隔离、**OpenAI 兼容的本地 REST API**（自带 OpenAPI 3.1 / Swagger 文档）——支持 **Chat Completions 与 Responses API（含真 SSE 流式、JSON Schema 与客户端 Tool Calling）**、**AGY 长驻 ACP 协议与软错误拦截**、**`gpt-image-2` 与 Antigravity 文生图/图生图**，以及 **渠道内账号轮询与独立冷却**。

</div>

---

## 为什么做 `codex-agy-api`？

市面上同类本机桥接方案大多容易踩两个坑：
1. **OAuth 直连代理**：从 `~/.codex/auth.json` 抽取 `access_token` / `refresh_token`，伪造请求头直连未公开的内部后端接口。
2. **Shell 包装脚本**：用 `workspace-write` 开着所有工具直接跑 `codex exec`，靠文件时间戳扫 `generated_images/*/*`（并发时容易串图），不支持 Windows，也没有 HTTP API。

`codex-agy-api` 走的是稳妥、干净的工程化路线：

| 能力 | OAuth 直连代理 | Shell 包装脚本 | `codex-agy-api` |
| --- | :---: | :---: | :---: |
| 绝不读取 `auth.json` 或抽取令牌 | ❌ | ✅ | ✅ |
| 不伪造请求头、不直连私有接口 | ❌ | ✅ | ✅ |
| **双官方 CLI 统一接入**（`codex` + `agy`） | 较少 | 单 CLI | ✅ |
| OpenAI 兼容 `/{channel}/v1/*` + Swagger `/docs` | ✅ | ❌ | ✅ |
| 对话 + SSE 流式 + JSON Schema | ✅ | 仅文本 | ✅ |
| 文生图 & 多参考图编辑（1～4 张） | 部分支持 | 单文件 | ✅ |
| 按 `thread_id` 精确取图 + 用完自动清理 | 无 | ❌（时间戳扫描） | ✅ |
| `read-only` 沙箱 + 禁用无关工具 | 无 | ❌ | ✅ |
| 渠道内轮询 + 持久化冷却 | 多为多账号池 | ❌ | ✅ |
| Windows 进程树回收（`taskkill /T`）& POSIX `killpg` | 无 | ❌ | ✅ |

---

## 架构概览

```mermaid
flowchart LR
    C["OpenAI SDK / curl<br/>Cherry Studio / Dify / n8n"] -->|HTTP + Bearer Key| A["codex-agy-api<br/>FastAPI · OpenAPI 3.1"]
    A -->|/codex/v1| Q1["Codex · text / image"] --> X["codex CLI"]
    A -->|/agy/v1| Q2["AGY · text / image"] --> Y["agy CLI"]
    X -->|"$CODEX_HOME/generated_images/&lt;thread_id&gt;"| P["Pillow 校验与后处理<br/>none / fit / contain → PNG"]
    Y -->|"每请求独立临时交接文件"| P
    P --> C
```

- **登录态完全交给官方 CLI**：Codex 通过 `codex login status` 检测登录状态并由 `codex` 自行刷新；AGY 登录态完全由 `agy` 管理。
- **渠道隔离**。Codex 与 AGY 各用自己的密钥、账号、模型目录和并发队列。额度耗尽只在当前渠道内轮询，所有候选都耗尽时返回 `429` 和 `Retry-After`。超时、认证失败和参数错误直接返回。
- **升级提示**。旧的 `/v1` 地址和共享 `API_KEY` 已停用。即使本机访问也需要对应密钥。未配置密钥的渠道返回 `503`，错误密钥返回 `401`。两个密钥不可相同。

---

## 前置依赖

安装并登录**至少一个**官方 CLI：

- **OpenAI Codex CLI**（建议 `>= 0.172.0`，需内置 `image_generation` 特性）：
  ```bash
  npm install -g @openai/codex
  ```
  安装本服务后，需先**显式创建至少一个命名 Profile**（不会内置 `default`，也不会自动读取 `~/.codex`），再通过官方 `codex login` 为其完成登录：
  ```bash
  codex-agy-api profiles create work --activate
  codex-agy-api profiles login work
  codex-agy-api profiles status   # 预期输出：work: Logged in using ChatGPT（或 API key）
  ```
- **Google Antigravity CLI（`agy`）**：
  从 [antigravity.google](https://antigravity.google/) 安装并确认 `agy --version` 可用。
  - **Linux / WSL2 / Docker** 下需显式创建并登录隔离的 AGY Profile（不会自动回退读取 `~/.gemini`）：
    ```bash
    codex-agy-api agy-profiles create main --activate
    codex-agy-api agy-profiles login main
    codex-agy-api agy-profiles usage
    ```
  - **Windows** 下直接保持宿主机单账号登录即可（因 `agy.exe` 会回退系统凭据管理器 `keyring`，多 Profile 隔离仅限 Linux / WSL2 / Docker；详见[已知限制](#已知限制)）。

- **Python 3.11+**

---

## 快速开始

```bash
git clone https://github.com/sgxiaolong/codex-agy-api.git
cd codex-agy-api

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -e .
# 首次运行前，在 .env 中为需要的渠道设置独立随机密钥
codex-agy-api
```

| 渠道 | OpenAI 兼容 Base URL | 本地网关密钥 | 文本 / 生图并发 |
| --- | --- | --- | --- |
| Codex | `http://127.0.0.1:8080/codex/v1` | `CODEX_API_KEY` | `CODEX_TEXT_CONCURRENCY` / `CODEX_IMAGE_CONCURRENCY` |
| AGY | `http://127.0.0.1:8080/agy/v1` | `AGY_API_KEY` | `AGY_TEXT_CONCURRENCY` / `AGY_IMAGE_CONCURRENCY` |

可复制 `.env.example` 为 `.env`，用 `python -c "import secrets; print(secrets.token_urlsafe(32))"` 分别生成两把密钥。只使用一个渠道时可留空另一把。更改密钥后重启。首次使用 `install.sh` 安装时会自动生成。请勿使用上游登录凭据作为网关密钥。

共用 `/panel`。在「接入指南」选择渠道查看地址和密钥，在「系统与更新」分别设置文本与生图并发，默认各为 2，保存后实时生效。原来通过面板保存的共享上限会作为两个渠道的初值。按渠道配置客户端时，Anthropic Base URL 使用表中去掉末尾 `/v1` 的地址。

浏览器打开 **http://127.0.0.1:8080/docs** 即可查看交互式 Swagger 文档；检查依赖就绪状态：

```bash
curl http://127.0.0.1:8080/readiness
```

### 使用官方 OpenAI Python SDK

```python
import base64
from pathlib import Path
from openai import OpenAI
from dotenv import dotenv_values

keys = dotenv_values(".env")
client = OpenAI(base_url="http://127.0.0.1:8080/codex/v1", api_key=keys["CODEX_API_KEY"])

# 1. 对话（SSE 流式）
stream = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "用三句话解释 CAP 定理。"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)

# 2. 文生图（默认走 Codex gpt-image-2）
img = client.images.generate(
    model="gpt-image-2",
    prompt="极简等距黏土风格的发光服务器机柜，柔和棚拍光",
    size="1024x1024",
    response_format="b64_json",
)
Path("out.png").write_bytes(base64.b64decode(img.data[0].b64_json))

# 3. 图生图 / 编辑（支持 1～4 张参考图）
with open("out.png", "rb") as ref:
    edited = client.images.edit(
        model="gpt-image-2",
        image=ref,
        prompt="把环境光改成温暖的日落橙色，保持主体结构不变",
        response_format="b64_json",
    )
Path("edited.png").write_bytes(base64.b64decode(edited.data[0].b64_json))
```

### `curl` 快捷调用（直接返回 PNG & 结构化 JSON）

```bash
# 直接返回 PNG 字节（适合脚本；支持 0～4 个 -F "image=@..."）
curl -X POST http://127.0.0.1:8080/codex/v1/images/raw \
  -H "Authorization: Bearer $CODEX_API_KEY" \
  -F "prompt=纯白背景上的极简扁平矢量火箭图标" \
  -F "size=800x800" \
  -F "resize_mode=fit" \
  --output rocket.png

# 结构化 JSON Schema 输出
curl -X POST http://127.0.0.1:8080/agy/v1/chat/completions \
  -H "Authorization: Bearer $AGY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "提取城市和国家：日本东京"}],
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

## 接口一览

将 `{channel}` 换成 `codex` 或 `agy`。使用对应的 `Authorization: Bearer <key>` 或 `x-api-key`。渠道密钥也能管理该渠道的账号和冷却，请妥善保管。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/panel` | 内置离线 Web 管理面板（浏览器打开 `/` 时也会自动返回；独立密码登录，与渠道密钥分离）。 |
| `GET` | `/health` | 存活检查（`{"status": "ok"}`）。 |
| `GET` | `/readiness` | 按登录验证、暂停和冷却判断就绪状态。Codex 使用 `codex login status`，AGY 使用最近一次实时 `/usage` 检测结果。未验证或检测失败均不计为可用。 |
| `GET` | `/codex/v1/profiles` | 列出已创建的 Codex Profile（`?check_login=true` 时探测各目录的 `codex login status`）。 |
| `POST` | `/codex/v1/profiles` | 创建新的命名 Profile 及其独立 `CODEX_HOME` 目录（支持 `{"name": "work", "activate": false}`）。 |
| `POST` | `/codex/v1/profiles/{name}/activate` | 手动切换当前活跃的 Codex Profile（免重启生效）。 |
| `POST` | `/codex/v1/profiles/deactivate` | 清空当前活跃的 Codex Profile。 |
| `DELETE` | `/codex/v1/profiles/{name}` | 删除指定 Profile 及其 `CODEX_HOME` 目录与缓存（删除当前活跃 Profile 需传 `?force=true`）。 |
| `GET` | `/agy/v1/usage` | 调用官方 `agy -p /usage --output-format json` 查询实时分组额度（零额度消耗、缓存 10 分钟；支持 `?force_refresh=true` 与 `X-Agy-Profile`）。 |
| `GET` | `/agy/v1/profiles` | 列出已创建的 AGY Profile（Windows 下返回 `supported: false`；支持 `?include_usage=true&force_usage=true`）。 |
| `POST` | `/agy/v1/profiles` | 创建隔离 AGY Profile（仅 Linux/WSL2/Docker；支持 `{"name": "main", "activate": false, "proxy_url": ""}`）。 |
| `POST` | `/agy/v1/profiles/{name}/activate` | 手动切换当前活跃的 AGY Profile，并关闭原 Profile 的空闲 ACP 进程树。 |
| `POST` | `/agy/v1/profiles/deactivate` | 清空当前活跃的 AGY Profile 并关闭其空闲 ACP 进程树。 |
| `PUT` | `/agy/v1/profiles/{name}/proxy` | 设置或清空可选标准代理（`http`/`https`/`socks5`/`socks5h`；响应一律脱敏）。 |
| `POST` | `/agy/v1/profiles/{name}/proxy/test` | 测试该 Profile 代理端口的基础 TCP 连通性（不查外部出口 IP）。 |
| `DELETE` | `/agy/v1/profiles/{name}` | 删除指定 AGY Profile 及其独立 `HOME` 目录（删除当前活跃 Profile 需传 `?force=true`）。 |
| `GET` | `/{channel}/v1/models` | OpenAI 兼容模型列表（支持 `?force_refresh=true` 与 `X-Codex-Profile` / `X-Agy-Profile`）。 |
| `POST` | `/{channel}/v1/chat/completions` | 对话接口，支持 `stream`（SSE 含心跳）、图片/纯文本文件输入、`response_format`、`tools` / `tool_choice`、`reasoning_effort` 与 `reasoning_content`。 |
| `POST` | `/{channel}/v1/responses` | OpenAI Responses API（适配 Codex CLI / Agent 框架），支持 `stream`（SSE 含心跳）、`instructions`、`text.format`、`reasoning`、图片/文本文件与 `function` / `custom` 工具调用。 |
| `POST` | `/{channel}/v1/messages` | Anthropic Messages API 兼容接口，支持 `stream`（SSE 含心跳）、`thinking`、`tool_use` / `tool_result` 与图片/纯文本文档（注：Claude Code 本体仍会被 Antigravity 上游拒接）。 |
| `POST` | `/{channel}/v1/messages/count_tokens` | Anthropic 风格输入 token 估算（不下载远程图片，不消耗额度）。 |
| `GET` | `/{channel}/v1/admin/stats` | 查看今日与近 7 天按当前渠道账号汇总的成功/失败次数、Token 用量与当前冷却快照。 |
| `POST` | `/{channel}/v1/admin/cooldowns/reset` | 清空当前渠道的配额冷却；传 `/{channel}/v1/admin/cooldowns/{key}/reset` 可清除单个（如 `agy`、`codex:work`）。 |
| `POST` | `/{channel}/v1/images/generations` | 文生图，返回 OpenAI `b64_json`（仅 `n=1`）。 |
| `POST` | `/{channel}/v1/images/edits` | multipart 图生图/编辑（1～4 张，同时兼容 `image` 与 `image[]`）。 |
| `POST` | `/{channel}/v1/images/raw` | multipart 便捷接口（0～4 张参考图），直接返回 `image/png` 字节。 |

### 路由与缩放规则

- **路由固定**。地址决定渠道，`auto` 使用渠道默认模型。模型前缀、账号请求头、`X-Provider-Priority` 或表单 `provider_priority` 与渠道冲突时返回 `400`。旧的提供方优先级环境变量不再生效。
- **多账号自动轮询（默认关闭）**
  1. 先创建账号并分别登录。在 `/panel` 中打开「Codex Profiles」或「AGY Profiles」。Windows 原生只支持 Codex 多账号，AGY 多账号需使用 Linux、WSL2 或 Docker。
  2. 勾选「启用自动轮询」和获准参与的账号，点击「保存轮询设置」即可生效。新建或删除后同名重建的账号需要单独勾选。关闭轮询后恢复手动默认账号。
  3. 同一提供方的聊天、流式聊天和生图共用按名称排序的轮询顺序。遇到限流或额度耗尽，同一请求会依次尝试剩余账号，每个账号最多一次。流式输出开始后只记录冷却并返回错误，避免重复输出。
  4. 优先按上游给出的等待时间冷却，AGY 还会查询 `/usage` 的重置时间。无法确定时使用 `PROVIDER_COOLDOWN_SECONDS`（默认 3600 秒）。到期后随下一轮真实请求重试，若仍无额度就再次冷却。面板仅将已验证登录、未暂停且对应分组未冷却的账号计入可用数和下一账号预览。全部候选都在冷却时返回 `429` 和最早可重试的 `Retry-After`。
  5. 请求头 `X-Codex-Profile` 或 `X-Agy-Profile` 在对应提供方内固定账号，不推进轮询顺序。轮询配置和冷却时间保存在 `STATE_DIR`，服务重启后从首个未冷却账号重新开始。轮询顺序在单个服务进程内共享。
- **Codex Profile 管理**
  - 每个命名 Profile 拥有独立的 `CODEX_HOME`（默认位于 `STATE_DIR/codex-profiles/<name>`，可用 `CODEX_PROFILES_DIR` 覆盖），模型目录缓存与冷却状态彼此隔离。**不设内置 `default`，也不会自动回退读取 `~/.codex`**。手动模式下需激活账号或显式指定 Profile。
  - 手动模式通过 CLI（`codex-agy-api profiles use <name>`、`deactivate`、`list`、`delete`）或 `/codex/v1/profiles` 管理默认账号，免重启生效。
  - 若需为某个 Profile 登录/登出，请在终端执行 `codex-agy-api profiles login <name>`（支持透传 `-- --device-auth` / `-- --with-api-key`）或 `codex-agy-api profiles logout <name>`；服务本身不读取 `auth.json`。
- **AGY Profile 隔离与实时额度（官方 `/usage`）**
  - **Linux / WSL2 / Docker** 下每个命名 AGY Profile 拥有独立 `HOME` 与 `--gemini-dir <profile>/.gemini`（默认位于 `STATE_DIR/agy-profiles/<name>`，可用 `AGY_PROFILES_DIR` 覆盖），同时清空 `DBUS_SESSION_BUS_ADDRESS` 避免误读桌面 keyring；支持可选标准代理（`http`/`https`/`socks5`/`socks5h`，以 `0600` 权限落盘，API/UI 一律脱敏为 `scheme://host[:port]`，仅提供基础 TCP 连通性测试）。支持通过 CLI（`codex-agy-api agy-profiles`）、`/agy/v1/profiles`、Web 面板或单次请求头 `X-Agy-Profile` 手动切换。并发常驻 ACP 进程数受 `AGY_MAX_ACTIVE_ACP_PROFILES`（默认 `0`，自动按 `max(3, 轮询成员数)` 扩容，支持 LRU 空闲回收）限制。
  - 登录仅支持官方交互式 `agy acp --login`（终端运行 `codex-agy-api agy-profiles login <name>` 或在 Web 面板使用官方登录向导），绝不粘贴、读取或写入任何 OAuth token 文件，也不修改 `settings.json`。
  - 通过官方 `agy -p /usage --output-format json` 读取 5 小时/每周实时分组剩余额度（零额度消耗、缓存 10 分钟），Web 面板「总览」与「AGY Profiles」页均提供进度条展示；当 AGY 返回 `429` 且缺少 `retry_after` 时，自动依据 `/usage` 的 `reset_time` 写入精确冷却。
  - 手动模式提供一键切换快捷方式。AGY 支持在 Web 面板点「切至余量最高」或在终端执行 `codex-agy-api agy-profiles use-best [--group all|gemini|claude]`（先看缓存，无可用时再并行刷新 `/usage`）；Codex 因无 `/usage` 百分比，支持在 Web 面板点「切至未冷却账号」或执行 `codex-agy-api profiles use-next`。
  - 提供**定时无额度巡检**（`PATROL_INTERVAL_HOURS`，默认每 `6` 小时自动运行，设 `0` 关闭）：启动 60 秒后首次执行，仅对有过登录成功记录且未在授权或等待人工验证的 AGY Profile（Windows 下为宿主机单账号）跑官方 `agy -p /usage`、对 Codex Profile 跑官方 `codex login status`（零额度消耗、绝不发测试消息、绝不自动切号）；掉登录或代理异常会去重写入 `patrol` 事件日志并在 Web 面板顶部预警，支持在「系统与更新」页点「立即巡检」。
- **图片 `resize_mode`**（当 `size` 为 `WxH` 时生效）：
  - `none` *（默认）*：保留上游原生尺寸（避免意外裁切主体）。
  - `fit`：等比缩放并居中裁剪到精确 `WxH`。
  - `contain`：等比完整缩放到 `WxH` 内并留白（`background=transparent` 时透明填充，否则白底）。

### 接入常见客户端

在 **Cherry Studio**、**Open WebUI**、**Dify** 或 **n8n** 中新增 **OpenAI 兼容** 提供方：
- 分别添加 Codex 和 AGY 的地址与密钥，见上方渠道表。

---

## 配置项

复制 `.env.example` 为 `.env` 即可自定义，详见 [docs/README.md](docs/README.md) 与英文版 [README.md](README.md#configuration)。

---

## 已知限制

- **子进程冷启动**：`codex exec` 与 AGY 生图每次请求仍会拉起官方 CLI 子进程（文本通常数秒，生图约 30～40 秒）。AGY 聊天默认已改为长驻 **`agy acp --stdio`** 进程（支持真流式，并在临时工作目录自动加载 `tools: []` 的隔离 Agent `codex-agy-bridge`，不修改 `~/.gemini`，显著降低固定 Token 开销；可在 `.env` 通过 `AGY_ACP_TOOLLESS_AGENT=false` 关闭、`AGY_TRANSPORT=headless` 回退或开启 `AGY_ACP_PREWARM=true` 预热）。
- **原生生图参数**：Codex 内置 `image_gen.imagegen` 当前固定 `quality=auto` 与 `size=auto`；`size` 会作为宽高比引导写入提示词，并按 `resize_mode` 由 Pillow 后处理。当前仅支持 `n=1` 与 `response_format=b64_json`。
- **模型目录拉取**：Codex 目录通过 `codex debug models` 获取（先用 `codex login status` 门控，未登录时不暴露内置目录）。若未来 CLI 版本变动，会自动回退到缓存或 `CODEX_FALLBACK_MODELS`。
- **AGY 软错误、多模态与长对话裁剪**：当 AGY 把审核拦截、账号验证或 `⚠ API error ...` 当成普通正文返回时，网关会在首块放行前自动识别并转为标准错误码；支持对话图片（上限 `AGY_MAX_IMAGES=200`，默认阻止私网 URL 防 SSRF）与 UTF-8 纯文本文件；超 `AGY_MAX_PROMPT_CHARS` 时先截短旧工具输出再丢弃最早历史；支持思考流透传、`max_tokens` 自动续写、模型日期后缀/别名与档位就近降级；后台仅按 `AGY_CONVERSATION_RETENTION_HOURS` 清理本网关创建过的 AGY 会话文件，绝不误删个人对话。
- **Windows 下的 AGY Profile 隔离**：由于 Windows 版 `agy.exe` 即使覆盖 `HOME` 与 `--gemini-dir` 仍会回退读取系统凭据管理器（`keyring`），为避免“假隔离”，多 Profile 隔离仅限 Linux / WSL2 / Docker；Windows 保持宿主机单账号模式（正常支持 `/agy/v1/usage` 与 Web 面板额度展示），若尝试创建 AGY Profile 或传 `X-Agy-Profile` 会返回 `400 agy_profiles_unsupported`。
- **AGY Headless 流式**：仅当显式设置 `AGY_TRANSPORT=headless` 时，AGY 聊天会回退为 `--output-format json` 单块推送 SSE；默认 `acp` 模式为实时真流式（结构化 JSON 模式除外，需先校验后整段输出）。

---

## 本地开发与离线测试

全部单元测试均使用本地 Python 子进程替身，完全离线、零额度消耗：

```bash
pip install -e ".[dev]"
python -B -X utf8 -m unittest discover -s tests -v
```

---

## 免责与合规声明

本项目为**独立、非官方**开源工具，与 OpenAI 或 Google 无任何关联、背书或赞助关系。

- 本项目仅调用由你本人安装并登录的官方 `codex` 与 `agy` CLI 可执行文件，不抽取 `auth.json` 令牌，也不伪造私有客户端请求头。
- **仅供个人单用户本机开发与自动化使用。** 请勿对外转售/共享 API。高并发、多租户或商业生产场景请直接使用官方按量付费 API Key（`OPENAI_API_KEY` / Gemini API）或正规授权的 API 服务商。

---

## 赞助与联系

如果 `codex-agy-api` 帮到了你，欢迎点个 ⭐！

如有赞助合作、正规 API 服务对接或问题反馈，欢迎提交 [GitHub Issue](https://github.com/sgxiaolong/codex-agy-api/issues) 或通过 [@sgxiaolong](https://github.com/sgxiaolong) 主页联系方式沟通。

## 许可证

[MIT](LICENSE)

## 性能监控与独立部署

管理面板总览每 10 秒刷新一次。服务通过 psutil 每 5 秒采样主机和本服务进程树，按四条队列分别记录成功平均耗时与 P95、失败平均耗时、等待、峰值和超时次数。参见 [运行与管理说明](docs/README.md)。

## 账号登录状态

Codex 和 AGY 共用同一套状态。首次未登录为灰色，授权中显示「登录中」。只有官方 CLI 确认登录后才显示绿色「已登录」。曾登录过的账号明确掉线显示「登录失效」，检查超时显示「检测超时」。暂停、冷却和待复检账号不计入对应的可用数。

网关在状态目录的 `login-history.json` 只记录已验证账号的标识和创建时间，不保存凭据。重启后重新核验，历史记录本身不会使账号就绪。面板总览和巡检跳过从未验证成功的 AGY 账号，不会自动查询其额度。AGY 网页授权结束后由面板立即核验。升级前已登录或通过终端登录的 AGY 账号，首次请在对应账号点击「查额度」，Windows 宿主账号可在总览点击「刷新额度」。

## Codex 网页登录

打开 /panel，选择 Codex Profiles，创建或选择账号后点击「登录向导」。复制设备码，打开 OpenAI 官方授权页面，在浏览器完成确认。返回面板等待「登录成功」。这里使用官方 CLI 设备授权，不用向网关提交回调地址、密码或令牌。账号页先显示已有结果，再并发刷新过期状态。改密会停止失效会话的登录向导。丢失原会话时，可在对应账号行点击「停止登录向导」。AGY 保持原有登录向导。详见 [运行与管理说明](docs/README.md)。
