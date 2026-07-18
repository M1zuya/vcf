#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$ROOT_DIR/frontend"
PYTHON_BIN="${PYTHON_BIN:-/home/houkunchi/miniconda3/envs/vh3/bin/python}"
OLLAMA_BIN="${OLLAMA_BIN:-/home/houkunchi/bin/ollama}"

MANAGE_OLLAMA="${MANAGE_OLLAMA:-0}"
OLLAMA_PORT="${OLLAMA_PORT:-11435}"
BACKEND_AUDIO_PORT="${BACKEND_AUDIO_PORT:-14001}"
BACKEND_VIDEO_PORT="${BACKEND_VIDEO_PORT:-14002}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"
WAV2LIP_PORT="${WAV2LIP_PORT:-6596}"
BACKEND_GPU="${BACKEND_GPU:-4}"
WAV2LIP_GPU="${WAV2LIP_GPU:-6}"

OLLAMA_PID="$ROOT_DIR/codex_new_ollama_11435.pid"
BACKEND_PID="$ROOT_DIR/codex_new_backend.pid"
FRONTEND_PID="$ROOT_DIR/codex_new_frontend.pid"
WAV2LIP_PID="$ROOT_DIR/codex_new_wav2lip_6596.pid"

OLLAMA_LOG="$ROOT_DIR/codex_new_ollama_11435.log"
BACKEND_LOG="$ROOT_DIR/codex_new_backend.log"
FRONTEND_LOG="$ROOT_DIR/codex_new_frontend.log"
WAV2LIP_LOG="$ROOT_DIR/codex_new_wav2lip_6596.log"

port_open() {
  local port="$1"
  ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${port}$"
}

pid_alive() {
  local pid_file="$1"
  [ -f "$pid_file" ] && kill -0 "$(cat "$pid_file")" 2>/dev/null
}

wait_port() {
  local port="$1"
  local name="$2"
  local timeout="${3:-120}"
  local waited=0
  while ! port_open "$port"; do
    if [ "$waited" -ge "$timeout" ]; then
      echo "WARN: $name port $port not ready after ${timeout}s"
      return 1
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "OK: $name port $port is listening"
}

start_ollama() {
  if [ "$MANAGE_OLLAMA" != "1" ]; then
    echo "SKIP: local Ollama management disabled (MANAGE_OLLAMA=0)"
    return 0
  fi
  if port_open "$OLLAMA_PORT"; then
    echo "OK: Ollama already listening on 127.0.0.1:$OLLAMA_PORT"
    return 0
  fi
  echo "Starting user Ollama on 127.0.0.1:$OLLAMA_PORT ..."
  nohup env \
    OLLAMA_HOST="127.0.0.1:${OLLAMA_PORT}" \
    OLLAMA_KEEP_ALIVE=60m \
    CUDA_VISIBLE_DEVICES=7 \
    "$OLLAMA_BIN" serve \
    > "$OLLAMA_LOG" 2>&1 < /dev/null &
  echo $! > "$OLLAMA_PID"
  wait_port "$OLLAMA_PORT" "Ollama" 40 || {
    tail -80 "$OLLAMA_LOG" 2>/dev/null || true
    return 1
  }
}

start_wav2lip() {
  if port_open "$WAV2LIP_PORT"; then
    echo "OK: Wav2Lip already listening on $WAV2LIP_PORT"
    return 0
  fi

  echo "Starting Wav2Lip on physical CUDA GPU $WAV2LIP_GPU ..."
  cd "$ROOT_DIR" || exit 1
  nohup env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES="$WAV2LIP_GPU" \
    "$PYTHON_BIN" wav2lip384x384/inference_server_v6.py \
    > "$WAV2LIP_LOG" 2>&1 < /dev/null &
  echo $! > "$WAV2LIP_PID"
  wait_port "$WAV2LIP_PORT" "Wav2Lip" 180 || {
    tail -160 "$WAV2LIP_LOG" 2>/dev/null || true
    return 1
  }
}

start_backend() {
  if port_open "$BACKEND_AUDIO_PORT" && port_open "$BACKEND_VIDEO_PORT"; then
    echo "OK: backend already listening on $BACKEND_AUDIO_PORT/$BACKEND_VIDEO_PORT"
    return 0
  fi
  if port_open "$BACKEND_AUDIO_PORT" && ! port_open "$BACKEND_VIDEO_PORT"; then
    echo "Backend audio port is up; waiting for video port $BACKEND_VIDEO_PORT ..."
    wait_port "$BACKEND_VIDEO_PORT" "backend video" 240
    return $?
  fi

  echo "Starting backend from $ROOT_DIR ..."
  cd "$ROOT_DIR" || exit 1
  nohup env \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CUDA_VISIBLE_DEVICES="$BACKEND_GPU" \
    SKIP_BACKEND_WARMUP="${SKIP_BACKEND_WARMUP:-1}" \
    TTS_DEVICE="${TTS_DEVICE:-cuda:0}" \
    ASR_DEVICE="${ASR_DEVICE:-cuda:0}" \
    IDLE_VIDEO_PATH="${IDLE_VIDEO_PATH:-$ROOT_DIR/wav2lip384x384/reference videos/4.mp4}" \
    "$PYTHON_BIN" test_main.py > "$BACKEND_LOG" 2>&1 < /dev/null &
  echo $! > "$BACKEND_PID"
  wait_port "$BACKEND_AUDIO_PORT" "backend audio" 120 || {
    tail -120 "$BACKEND_LOG" 2>/dev/null || true
    return 1
  }
  wait_port "$BACKEND_VIDEO_PORT" "backend video" 300 || {
    tail -160 "$BACKEND_LOG" 2>/dev/null || true
    return 1
  }
}

start_frontend() {
  if port_open "$FRONTEND_PORT"; then
    echo "OK: frontend already listening on $FRONTEND_PORT"
    return 0
  fi
  echo "Starting frontend on $FRONTEND_PORT ..."
  cd "$FRONTEND_DIR" || exit 1
  if [ ! -f "$FRONTEND_DIR/.next/BUILD_ID" ]; then
    echo "No .next build found; running npm run build first ..."
    npm run build || return 1
  fi
  nohup setsid env PORT="$FRONTEND_PORT" HOSTNAME=0.0.0.0 npm run start > "$FRONTEND_LOG" 2>&1 < /dev/null &
  echo $! > "$FRONTEND_PID"
  wait_port "$FRONTEND_PORT" "frontend" 60 || {
    tail -80 "$FRONTEND_LOG" 2>/dev/null || true
    return 1
  }
}

stop_pid_file() {
  local pid_file="$1"
  local name="$2"
  if pid_alive "$pid_file"; then
    local pid
    pid="$(cat "$pid_file")"
    echo "Stopping $name pid=$pid ..."
    kill "$pid" 2>/dev/null || true
  fi
}

cleanup_stale_project_python() {
  echo "Cleaning stale orphaned project multiprocessing children ..."
  local pid user ppid cwd cmd
  for pid in $(pgrep -u "$(id -u)" -f 'multiprocessing.spawn' 2>/dev/null || true); do
    [ -d "/proc/$pid" ] || continue
    ppid="$(ps -o ppid= -p "$pid" 2>/dev/null | awk '{print $1}')"
    [ "$ppid" = "1" ] || continue
    cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
    [ "$cwd" = "$ROOT_DIR" ] || continue
    cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    case "$cmd" in
      *multiprocessing.spawn*)
        echo "Stopping stale child pid=$pid"
        kill "$pid" 2>/dev/null || true
        ;;
    esac
  done
}

stop_all() {
  stop_pid_file "$FRONTEND_PID" "frontend"
  stop_pid_file "$BACKEND_PID" "backend"
  stop_pid_file "$WAV2LIP_PID" "wav2lip"
  if [ "$MANAGE_OLLAMA" = "1" ]; then
    stop_pid_file "$OLLAMA_PID" "user ollama"
  fi

  # Clean up child processes / stale listeners for this project.
  fuser -k "${FRONTEND_PORT}/tcp" 2>/dev/null || true
  fuser -k "${BACKEND_AUDIO_PORT}/tcp" "${BACKEND_VIDEO_PORT}/tcp" 2>/dev/null || true
  fuser -k "${WAV2LIP_PORT}/tcp" 2>/dev/null || true
  cleanup_stale_project_python
  if [ "$MANAGE_OLLAMA" = "1" ]; then
    fuser -k "${OLLAMA_PORT}/tcp" 2>/dev/null || true
  fi

  sleep 2
  status
}

status() {
  echo "Project: $ROOT_DIR"
  for item in \
    "Wav2Lip:$WAV2LIP_PORT" \
    "Backend audio:$BACKEND_AUDIO_PORT" \
    "Backend video:$BACKEND_VIDEO_PORT" \
    "Frontend:$FRONTEND_PORT"
  do
    local name="${item%%:*}"
    local port="${item##*:}"
    if port_open "$port"; then
      echo "OK: $name port $port listening"
    else
      echo "--: $name port $port not listening"
    fi
  done
  if [ "$MANAGE_OLLAMA" = "1" ]; then
    if port_open "$OLLAMA_PORT"; then
      echo "OK: Local Ollama port $OLLAMA_PORT listening"
    else
      echo "--: Local Ollama port $OLLAMA_PORT not listening"
    fi
  else
    echo "SKIP: local Ollama management disabled"
  fi
}

logs() {
  if [ "$MANAGE_OLLAMA" = "1" ]; then
    echo "===== $OLLAMA_LOG ====="
    tail -80 "$OLLAMA_LOG" 2>/dev/null || true
  fi
  echo "===== $WAV2LIP_LOG ====="
  tail -120 "$WAV2LIP_LOG" 2>/dev/null || true
  echo "===== $BACKEND_LOG ====="
  tail -120 "$BACKEND_LOG" 2>/dev/null || true
  echo "===== $FRONTEND_LOG ====="
  tail -80 "$FRONTEND_LOG" 2>/dev/null || true
}

start_all() {
  start_ollama || exit 1
  start_wav2lip || exit 1
  start_backend || exit 1
  start_frontend || exit 1
  status
  echo
  echo "Ready: http://10.82.1.240:${FRONTEND_PORT}"
}

case "${1:-start}" in
  start)
    start_all
    ;;
  stop)
    stop_all
    ;;
  restart)
    stop_all
    start_all
    ;;
  status)
    status
    ;;
  logs)
    logs
    ;;
  cleanup)
    cleanup_stale_project_python
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs|cleanup}"
    exit 2
    ;;
esac
