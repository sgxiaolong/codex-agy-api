#!/usr/bin/env bash
set -euo pipefail

# One-click installer for codex-agy-api on Linux (systemd system or --user service).
SERVICE_NAME="codex-agy-api"
REPO_URL="https://github.com/sgxiaolong/codex-agy-api.git"
USER_MODE=0
NO_SYSTEMD=0
UNINSTALL=0
ENABLE_SELF_UPDATE=0
INSTALL_DIR=""
BIND_HOST="127.0.0.1"
BIND_PORT="8080"
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --user                 Install as a user-level systemd service (no sudo required)
  --dir <path>           Installation directory (default: /opt/codex-agy-api or ~/.local/share/codex-agy-api)
  --host <host>          Bind host written to new .env (default: 127.0.0.1)
  --port <port>          Bind port written to new .env (default: 8080)
  --enable-self-update   Set PANEL_ENABLE_SELF_UPDATE=true in new .env
  --no-systemd           Skip creating/starting the systemd service
  --uninstall            Stop and remove the systemd unit (keeps .env and state files)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --user) USER_MODE=1; shift ;;
    --no-systemd) NO_SYSTEMD=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    --enable-self-update) ENABLE_SELF_UPDATE=1; shift ;;
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --host) BIND_HOST="$2"; shift 2 ;;
    --port) BIND_PORT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "$INSTALL_DIR" ]]; then
  if [[ -f "$SCRIPT_DIR/pyproject.toml" && -d "$SCRIPT_DIR/src/codex_agy_api" ]]; then
    INSTALL_DIR="$SCRIPT_DIR"
  elif [[ "$USER_MODE" -eq 1 ]]; then
    INSTALL_DIR="$HOME/.local/share/$SERVICE_NAME"
  else
    INSTALL_DIR="/opt/$SERVICE_NAME"
  fi
fi

if [[ "$USER_MODE" -eq 1 ]]; then
  UNIT_DIR="$HOME/.config/systemd/user"
  UNIT_FILE="$UNIT_DIR/$SERVICE_NAME.service"
  SYSTEMCTL=(systemctl --user)
else
  UNIT_DIR="/etc/systemd/system"
  UNIT_FILE="$UNIT_DIR/$SERVICE_NAME.service"
  SYSTEMCTL=(systemctl)
fi

if [[ "$UNINSTALL" -eq 1 ]]; then
  if command -v systemctl >/dev/null 2>&1; then
    "${SYSTEMCTL[@]}" disable --now "$SERVICE_NAME.service" 2>/dev/null || true
    rm -f "$UNIT_FILE"
    "${SYSTEMCTL[@]}" daemon-reload 2>/dev/null || true
  fi
  echo "Removed systemd unit $UNIT_FILE (kept directory $INSTALL_DIR)."
  exit 0
fi

if [[ "$USER_MODE" -eq 0 && "$NO_SYSTEMD" -eq 0 && "$(id -u)" -ne 0 ]]; then
  echo "Error: system-wide systemd install requires root (use sudo or pass --user)." >&2
  exit 1
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: Python 3.11+ not found ($PYTHON_BIN)." >&2
  exit 1
fi

"$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' || {
  echo "Error: Python 3.11 or newer is required." >&2
  exit 1
}

if [[ ! -f "$INSTALL_DIR/pyproject.toml" ]]; then
  mkdir -p "$(dirname "$INSTALL_DIR")"
  if [[ -d "$SCRIPT_DIR/src/codex_agy_api" ]]; then
    cp -a "$SCRIPT_DIR" "$INSTALL_DIR"
  else
    command -v git >/dev/null 2>&1 || { echo "Error: git is required to clone $REPO_URL" >&2; exit 1; }
    git clone "$REPO_URL" "$INSTALL_DIR"
  fi
fi

VENV_DIR="$INSTALL_DIR/.venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR" || {
    echo "Error: failed to create venv. On Debian/Ubuntu install python3-venv." >&2
    exit 1
  }
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install -e "$INSTALL_DIR"

ENV_FILE="$INSTALL_DIR/.env"
if [[ ! -f "$ENV_FILE" ]]; then
  cp "$INSTALL_DIR/.env.example" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  "$VENV_DIR/bin/python" - "$ENV_FILE" "$BIND_HOST" "$BIND_PORT" "$ENABLE_SELF_UPDATE" <<'PY'
import secrets
import sys
from pathlib import Path

env_path, host, port, self_update = sys.argv[1:]
lines = Path(env_path).read_text(encoding="utf-8").splitlines()
overrides = {
    "HOST": host,
    "PORT": port,
    "CODEX_API_KEY": "sk-codex-" + secrets.token_urlsafe(32),
    "AGY_API_KEY": "sk-agy-" + secrets.token_urlsafe(32),
    "PANEL_ENABLE_SELF_UPDATE": "true" if self_update == "1" else "false",
}
out = []
seen = set()
for line in lines:
    if "=" in line and not line.lstrip().startswith("#"):
        k = line.split("=", 1)[0].strip()
        if k in overrides:
            out.append(f"{k}={overrides[k]}")
            seen.add(k)
            continue
    out.append(line)
for k, v in overrides.items():
    if k not in seen:
        out.append(f"{k}={v}")
Path(env_path).write_text("\n".join(out) + "\n", encoding="utf-8")
PY
  echo "Created $ENV_FILE with two distinct channel keys (mode 600)."
fi

if [[ "$NO_SYSTEMD" -eq 1 ]]; then
  echo "Installed into $INSTALL_DIR. Start manually with:"
  echo "  $VENV_DIR/bin/$SERVICE_NAME"
  exit 0
fi

command -v systemctl >/dev/null 2>&1 || {
  echo "Error: systemctl not found; re-run with --no-systemd." >&2
  exit 1
}

mkdir -p "$UNIT_DIR"
cat > "$UNIT_FILE" <<EOF
[Unit]
Description=codex-agy-api (local OpenAI/Anthropic gateway for official codex & agy CLIs)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$INSTALL_DIR
EnvironmentFile=$ENV_FILE
ExecStart=$VENV_DIR/bin/$SERVICE_NAME
Restart=always
RestartSec=3
TimeoutStopSec=65

[Install]
WantedBy=$([[ "$USER_MODE" -eq 1 ]] && echo "default.target" || echo "multi-user.target")
EOF

"${SYSTEMCTL[@]}" daemon-reload
"${SYSTEMCTL[@]}" enable --now "$SERVICE_NAME.service"

if [[ "$USER_MODE" -eq 1 ]] && command -v loginctl >/dev/null 2>&1; then
  loginctl enable-linger "$USER" 2>/dev/null || echo "Note: run 'sudo loginctl enable-linger $USER' to keep the user service running after logout."
fi

echo ""
echo "Installation complete!"
echo "  Web panel: http://$BIND_HOST:$BIND_PORT/panel"
echo "  Initial panel password: $INSTALL_DIR/.runtime/panel-initial-password.txt"
echo "  Channel keys & config: $ENV_FILE"
echo "  Service status: ${SYSTEMCTL[*]} status $SERVICE_NAME.service"
