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
把本机已登录的官方 **OpenAI Codex CLI（`codex`）** 与 **Google Antigravity CLI（`agy`）** 统一封装为干净、隔离、**OpenAI 兼容的本地 REST API**（自带 OpenAPI 3.1 / Swagger 文档）——支持 **对话（含 SSE 流式与 JSON Schema）**、**`gpt-image-2` 与 Antigravity 文生图/图生图**，以及 **仅限额度耗尽触发的自动回退**。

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
| OpenAI 兼容 `/v1/*` + Swagger `/docs` | ✅ | ❌ | ✅ |
| 对话 + SSE 流式 + JSON Schema | ✅ | 仅文本 | ✅ |
| 文生图 & 多参考图编辑（1～4 张） | 部分支持 | 单文件 | ✅ |
| 按 `thread_id` 精确取图 + 用完自动清理 | 无 | ❌（时间戳扫描） | ✅ |
| `read-only` 沙箱 + 禁用无关工具 | 无 | ❌ | ✅ |
| 仅额度耗尽触发自动回退 + 持久化冷却 | 多为多账号池 | ❌ | ✅ |
| Windows 进程树回收（`taskkill /T`）& POSIX `killpg` | 无 | ❌ | ✅ |

---

## 架构概览

```mermaid
flowchart LR
    C["OpenAI SDK / curl<br/>Cherry Studio / Dify / n8n"] -->|HTTP + Bearer Key| A["codex-agy-api<br/>FastAPI · OpenAPI 3.1"]
    A --> Q["有界并发队列<br/>与配额冷却存储"]
    Q -->|主提供方 / 显式指定| X["codex CLI<br/>exec (read-only) · debug models · login status"]
    Q -->|仅额度耗尽回退| Y["agy CLI<br/>headless JSON · image-generator 交接"]
    X -->|"$CODEX_HOME/generated_images/&lt;thread_id&gt;"| P["Pillow 校验与后处理<br/>none / fit / contain → PNG"]
    Y -->|"每请求独立临时交接文件"| P
    P --> C
```

- **登录态完全交给官方 CLI**：Codex 通过 `codex login status` 检测登录状态并由 `codex` 自行刷新；AGY 登录态完全由 `agy` 管理。
- **仅限额度耗尽回退**：只有上游明确返回限流/配额耗尽才会进入冷却并切到下一个提供方；超时、认证失效、参数错误或 CLI 异常直接报错，不会悄悄换模型。
- **默认安全**：默认仅监听 `127.0.0.1`（本机开发可不设 `API_KEY`）；若监听 `0.0.0.0` 等非回环地址但未设置 `API_KEY`，启动会直接拒绝（强制加载时返回 `503`）。

---

## 前置依赖

安装并登录**至少一个**官方 CLI（两个都装即可启用自动回退）：

- **OpenAI Codex CLI**（建议 `>= 0.172.0`，需内置 `image_generation` 特性）：
  ```bash
  npm install -g @openai/codex
  codex login
  codex login status   # 预期输出：Logged in using ChatGPT（或 API key）
  ```
- **Google Antigravity CLI（`agy`）**：
  从 [antigravity.google](https://antigravity.google/) 安装并完成登录（可用 `agy --version` 验证）。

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
codex-agy-api
```

浏览器打开 **http://127.0.0.1:8080/docs** 即可查看交互式 Swagger 文档；检查依赖就绪状态：

```bash
curl http://127.0.0.1:8080/readiness
```

### 使用官方 OpenAI Python SDK

```python
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-dev")

# 1. 对话（SSE 流式）
stream = client.chat.completions.create(
    model="codex/gpt-6.1-sol",  # 也支持 "agy/gemini-4-carbon-medium" 或 "auto"
    messages=[{"role": "user", "content": "用三句话解释 CAP 定理。"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)

# 2. 文生图（默认走 Codex gpt-image-2，额度耗尽自动回退 AGY）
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
curl -X POST http://127.0.0.1:8080/v1/images/raw \
  -F "prompt=纯白背景上的极简扁平矢量火箭图标" \
  -F "size=800x800" \
  -F "resize_mode=fit" \
  -F "provider_priority=codex,agy" \
  --output rocket.png

# 结构化 JSON Schema 输出
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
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

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 存活检查（`{"status": "ok"}`）。 |
| `GET` | `/readiness` | 检查 `codex`（经 `codex login status`）、`agy` 可执行文件、鉴权配置、队列状态与冷却信息，不消耗额度。 |
| `GET` | `/v1/models` | OpenAI 兼容模型列表（支持 `?provider=codex\|agy&force_refresh=true`）。 |
| `POST` | `/v1/chat/completions` | 对话接口，支持 `stream`（SSE）与 `response_format`（`text` / `json_object` / `json_schema`）。 |
| `POST` | `/v1/images/generations` | 文生图，返回 OpenAI `b64_json`（仅 `n=1`）。 |
| `POST` | `/v1/images/edits` | multipart 图生图/编辑（1～4 张，同时兼容 `image` 与 `image[]`）。 |
| `POST` | `/v1/images/raw` | multipart 便捷接口（0～4 张参考图），直接返回 `image/png` 字节。 |

### 路由与缩放规则

- **模型路由**：
  - `auto` / 省略 / `gpt-image-2`：按 `DEFAULT_TEXT_PRIORITY` 或 `DEFAULT_IMAGE_PRIORITY` 顺序执行。
  - 带前缀（`codex/gpt-6.1-sol`、`agy/gemini-4-carbon-medium`）：固定指向该提供方（若同时传 `X-Provider-Priority` 可追加回退项）。
  - 裸模型名（`gpt-*`、`o1*`、`o3*`、`o4*` → `codex`；`gemini-*`、`claude-*` → `agy`）：自动匹配，另一提供方作为额度耗尽时的回退。
- **单次请求优先级头**：`X-Provider-Priority: agy,codex`（传 `codex` 可关闭回退）。
- **图片 `resize_mode`**（当 `size` 为 `WxH` 时生效）：
  - `none` *（默认）*：保留上游原生尺寸（避免意外裁切主体）。
  - `fit`：等比缩放并居中裁剪到精确 `WxH`。
  - `contain`：等比完整缩放到 `WxH` 内并留白（`background=transparent` 时透明填充，否则白底）。

### 接入常见客户端

在 **Cherry Studio**、**Open WebUI**、**Dify** 或 **n8n** 中新增 **OpenAI 兼容** 提供方：
- **Base URL**：`http://127.0.0.1:8080/v1`
- **API Key**：填写你设置的 `API_KEY`（若仅在 `127.0.0.1` 无密钥运行，填任意占位字符串即可）

---

## 配置项

复制 `.env.example` 为 `.env` 即可自定义，详见 [docs/README.md](docs/README.md) 与英文版 [README.md](README.md#configuration)。

---

## 已知限制

- **子进程冷启动**：每次请求都会拉起官方 CLI 子进程（文本通常数秒，生图约 30～40 秒）。后续可考虑演进为官方 `codex app-server` 长驻通道。
- **原生生图参数**：Codex 内置 `image_gen.imagegen` 当前固定 `quality=auto` 与 `size=auto`；`size` 会作为宽高比引导写入提示词，并按 `resize_mode` 由 Pillow 后处理。当前仅支持 `n=1` 与 `response_format=b64_json`。
- **模型目录拉取**：Codex 目录通过 `codex debug models` 获取（先用 `codex login status` 门控，未登录时不暴露内置目录）。若未来 CLI 版本变动，会自动回退到缓存或 `CODEX_FALLBACK_MODELS`。
- **AGY 流式**：`agy --output-format json` 在完成后输出完整 JSON 信封，因此路由到 AGY 的 SSE 请求会在完成后单块推送正文并发送 `[DONE]`。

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
- **仅供个人单用户本机开发与自动化使用。** 请勿用于搭建多账号池、轮询个人订阅或对外转售/共享 API。高并发、多租户或商业生产场景请直接使用官方按量付费 API Key（`OPENAI_API_KEY` / Gemini API）或正规授权的 API 服务商。

---

## 赞助与联系

如果 `codex-agy-api` 帮到了你，欢迎点个 ⭐！

如有赞助合作、正规 API 服务对接或问题反馈，欢迎提交 [GitHub Issue](https://github.com/sgxiaolong/codex-agy-api/issues) 或通过 [@sgxiaolong](https://github.com/sgxiaolong) 主页联系方式沟通。

## 许可证

[MIT](LICENSE)
