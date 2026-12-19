FROM python:3.11-slim

ARG INSTALL_CODEX=true
ARG INSTALL_AGY=true

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8080

WORKDIR /app

# 按需安装官方 Codex CLI（Node.js）与 Antigravity CLI（Linux amd64/arm64 原生二进制）
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && if [ "$INSTALL_CODEX" = "true" ]; then \
         apt-get install -y --no-install-recommends nodejs npm \
         && npm install -g @openai/codex \
         && npm cache clean --force \
         && codex --version; \
       fi \
    && if [ "$INSTALL_AGY" = "true" ]; then \
         curl -fsSL https://antigravity.google/cli/install.sh | bash -s -- --dir /usr/local/bin \
         && rm -rf /root/.cache/antigravity \
         && agy --version; \
       fi \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE CHANGELOG.md ./
COPY src ./src

RUN pip install --no-cache-dir .

EXPOSE 8080

CMD ["codex-agy-api"]
