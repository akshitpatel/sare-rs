#!/usr/bin/env bash
# run.sh — start/stop SARE-RS services, killing any previous process on the port first
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8081}"
DB_PATH="${DB_PATH:-$ROOT_DIR/data/sare.db}"
BATCH_SIZE="${BATCH_SIZE:-10}"
CYCLES="${CYCLES:-forever}"

kill_port() {
  local port="$1"
  local pids
  pids=$(lsof -ti :"$port" 2>/dev/null || true)
  if [[ -n "$pids" ]]; then
    echo "Killing existing process(es) on port $port: $pids"
    echo "$pids" | xargs kill -9 2>/dev/null || true
    sleep 0.5
  fi
}

cmd="${1:-serve}"

case "$cmd" in
  serve)
    kill_port "$PORT"
    echo "Starting API server on http://127.0.0.1:$PORT"
    cd "$ROOT_DIR"
    cargo run --quiet -p sare-cli -- serve --port "$PORT" --db "$DB_PATH"
    ;;

  daemon)
    echo "Starting learn daemon (batch=$BATCH_SIZE cycles=$CYCLES)"
    cd "$ROOT_DIR"
    daemon_args=(cargo run --quiet -p sare-cli -- daemon --db "$DB_PATH" --batch-size "$BATCH_SIZE")
    if [[ "$CYCLES" == "forever" ]]; then
      daemon_args+=(--forever)
    else
      daemon_args+=(--cycles "$CYCLES")
    fi
    "${daemon_args[@]}"
    ;;

  all)
    kill_port "$PORT"
    echo "Starting API + daemon (port=$PORT db=$DB_PATH batch=$BATCH_SIZE)"
    cd "$ROOT_DIR"

    API_PID=""
    DAEMON_PID=""
    cleanup() {
      [[ -n "$DAEMON_PID" ]] && kill "$DAEMON_PID" 2>/dev/null || true
      [[ -n "$API_PID"    ]] && kill "$API_PID"    2>/dev/null || true
    }
    trap cleanup EXIT INT TERM

    cargo run --quiet -p sare-cli -- serve --port "$PORT" --db "$DB_PATH" &
    API_PID=$!

    # Wait for API to be ready
    for _ in $(seq 1 30); do
      if curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then break; fi
      sleep 1
    done

    daemon_args=(cargo run --quiet -p sare-cli -- daemon --db "$DB_PATH" --batch-size "$BATCH_SIZE")
    if [[ "$CYCLES" == "forever" ]]; then daemon_args+=(--forever); else daemon_args+=(--cycles "$CYCLES"); fi
    "${daemon_args[@]}" &
    DAEMON_PID=$!

    echo "API:    http://127.0.0.1:$PORT"
    echo "Ctrl+C to stop both."
    wait "$DAEMON_PID"
    ;;

  stop)
    kill_port "$PORT"
    echo "Stopped."
    ;;

  status)
    cd "$ROOT_DIR"
    cargo run --quiet -p sare-cli -- status
    ;;

  build)
    cd "$ROOT_DIR"
    cargo build --workspace
    ;;

  test)
    cd "$ROOT_DIR"
    cargo test --workspace
    ;;

  *)
    echo "Usage: $0 {serve|daemon|all|stop|status|build|test}"
    echo "  PORT=$PORT  DB_PATH=$DB_PATH  BATCH_SIZE=$BATCH_SIZE  CYCLES=$CYCLES"
    exit 1
    ;;
esac
