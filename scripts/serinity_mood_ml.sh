#!/usr/bin/env bash
set -Eeuo pipefail

# Serinity Mood ML helper
# Usage:
#   ./scripts/serinity_mood_ml.sh setup
#   ./scripts/serinity_mood_ml.sh run
#   ./scripts/serinity_mood_ml.sh health
#   ./scripts/serinity_mood_ml.sh predict
#   ./scripts/serinity_mood_ml.sh git-push <git-remote-url>
#   ARCHIVE_URL="https://github.com/<user>/<repo>/archive/refs/heads/main.zip" ./scripts/serinity_mood_ml.sh server-curl-launch
#   sudo ./scripts/serinity_mood_ml.sh install-systemd /opt/serinity-mood-ml

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_DIR="$ROOT_DIR/ml-service"
PORT="${PORT:-8005}"
HOST="${HOST:-0.0.0.0}"
API_KEY="${SERINITY_ML_API_KEY:-dev-secret-key}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="$SERVICE_DIR/.venv"
MODEL_ARTIFACT_PATH="${MODEL_ARTIFACT_PATH:-models/serinity_v5.joblib}"
DATASETS_DIR="${DATASETS_DIR:-$ROOT_DIR/datasets/v2}"

log() {
  printf '\033[1;34m[serinity-ml]\033[0m %s\n' "$*"
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Missing required command: $1" >&2
    exit 1
  }
}

setup() {
  need_cmd "$PYTHON_BIN"
  log "Creating virtual environment in $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  python -m pip install --upgrade pip
  pip install -r "$SERVICE_DIR/requirements.txt"

  if [[ ! -f "$SERVICE_DIR/.env" ]]; then
    cp "$SERVICE_DIR/.env.example" "$SERVICE_DIR/.env"
    log "Created $SERVICE_DIR/.env from .env.example"
  fi

  log "Setup complete."
}

run() {
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    setup
  fi

  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"

  export SERINITY_ML_API_KEY="$API_KEY"
  export MODEL_NAME="${MODEL_NAME:-serinity-v5-baseline-with-trend}"
  export MODEL_ARTIFACT_PATH="$MODEL_ARTIFACT_PATH"
  export DATASETS_DIR="$DATASETS_DIR"

  log "Launching FastAPI on http://$HOST:$PORT"
  log "Model artifact: $SERVICE_DIR/$MODEL_ARTIFACT_PATH"
  cd "$SERVICE_DIR"
  exec uvicorn app.main:app --host "$HOST" --port "$PORT"
}

health() {
  need_cmd curl
  curl -sS "http://127.0.0.1:$PORT/health"
  echo
}

predict() {
  need_cmd curl
  curl -sS -X POST "http://127.0.0.1:$PORT/api/v1/mood/prediction/next-week" \
    -H "Content-Type: application/json" \
    -H "X-Internal-Api-Key: $API_KEY" \
    -d '{
      "userId": "demo-user",
      "weekStart": "2026-04-20",
      "weekEnd": "2026-04-26",
      "entries": [
        {
          "entryDate": "2026-04-20T09:30:00",
          "momentType": "MORNING",
          "moodLevel": 3.0,
          "emotions": ["stressed", "tired"],
          "influences": ["school-work", "sleep"]
        },
        {
          "entryDate": "2026-04-21T20:10:00",
          "momentType": "EVENING",
          "moodLevel": 4.0,
          "emotions": ["calm"],
          "influences": ["music", "relaxation"]
        },
        {
          "entryDate": "2026-04-24T19:00:00",
          "momentType": "EVENING",
          "moodLevel": 3.5,
          "emotions": ["motivated"],
          "influences": ["friends", "exercise"]
        }
      ]
    }'
  echo
}

git_push() {
  local remote_url="${1:-}"
  if [[ -z "$remote_url" ]]; then
    echo "Usage: ./scripts/serinity_mood_ml.sh git-push <git-remote-url>" >&2
    exit 1
  fi

  need_cmd git
  cd "$ROOT_DIR"

  git init
  git branch -M main

  if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin "$remote_url"
  else
    git remote add origin "$remote_url"
  fi

  git add .
  git commit -m "Add Serinity mood ML v5 service" || log "Nothing new to commit."
  git push -u origin main
}

server_curl_launch() {
  need_cmd curl
  need_cmd unzip

  local archive_url="${ARCHIVE_URL:-}"
  local install_dir="${INSTALL_DIR:-/opt/serinity-mood-ml}"
  local tmp_zip="/tmp/serinity-mood-ml.zip"

  if [[ -z "$archive_url" ]]; then
    echo "Set ARCHIVE_URL to your GitHub zip URL, for example:" >&2
    echo "ARCHIVE_URL='https://github.com/<user>/<repo>/archive/refs/heads/main.zip' ./scripts/serinity_mood_ml.sh server-curl-launch" >&2
    exit 1
  fi

  log "Downloading archive from GitHub with curl"
  curl -L "$archive_url" -o "$tmp_zip"

  log "Installing to $install_dir"
  sudo rm -rf "$install_dir"
  sudo mkdir -p "$install_dir"
  sudo unzip -q "$tmp_zip" -d "$install_dir.tmp"
  local extracted
  extracted="$(find "$install_dir.tmp" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  sudo cp -a "$extracted/." "$install_dir/"
  sudo rm -rf "$install_dir.tmp"

  sudo chown -R "$USER:$USER" "$install_dir"
  cd "$install_dir"
  ./scripts/serinity_mood_ml.sh setup

  log "Starting service with nohup on port $PORT"
  nohup ./scripts/serinity_mood_ml.sh run > "$install_dir/serinity-mood-ml.log" 2>&1 &
  log "PID: $!"
  log "Health: curl http://127.0.0.1:$PORT/health"
}

install_systemd() {
  local install_dir="${1:-/opt/serinity-mood-ml}"
  local service_file="/etc/systemd/system/serinity-mood-ml.service"

  if [[ $EUID -ne 0 ]]; then
    echo "Run this command with sudo." >&2
    exit 1
  fi

  cat > "$service_file" <<SERVICE
[Unit]
Description=Serinity Mood ML v5 FastAPI Service
After=network.target

[Service]
Type=simple
WorkingDirectory=$install_dir
Environment=PORT=8005
Environment=HOST=0.0.0.0
Environment=SERINITY_ML_API_KEY=$API_KEY
ExecStart=$install_dir/scripts/serinity_mood_ml.sh run
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
SERVICE

  systemctl daemon-reload
  systemctl enable --now serinity-mood-ml
  systemctl status serinity-mood-ml --no-pager
}

case "${1:-}" in
  setup) setup ;;
  run) run ;;
  health) health ;;
  predict) predict ;;
  git-push) shift; git_push "$@" ;;
  server-curl-launch) server_curl_launch ;;
  install-systemd) shift; install_systemd "$@" ;;
  *)
    cat <<USAGE
Usage:
  ./scripts/serinity_mood_ml.sh setup
  ./scripts/serinity_mood_ml.sh run
  ./scripts/serinity_mood_ml.sh health
  ./scripts/serinity_mood_ml.sh predict
  ./scripts/serinity_mood_ml.sh git-push <git-remote-url>
  ARCHIVE_URL="https://github.com/<user>/<repo>/archive/refs/heads/main.zip" ./scripts/serinity_mood_ml.sh server-curl-launch
  sudo ./scripts/serinity_mood_ml.sh install-systemd /opt/serinity-mood-ml

Environment:
  PORT=8005
  HOST=0.0.0.0
  SERINITY_ML_API_KEY=dev-secret-key
  MODEL_ARTIFACT_PATH=models/serinity_v5.joblib
  DATASETS_DIR=$ROOT_DIR/datasets/v2
USAGE
    exit 1
    ;;
esac
