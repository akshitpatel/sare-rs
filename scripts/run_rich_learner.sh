#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DB_PATH="${DB_PATH:-$ROOT_DIR/data/sare.db}"
API_PORT="${API_PORT:-8081}"
BATCH_SIZE="${BATCH_SIZE:-20}"
POLL_INTERVAL="${POLL_INTERVAL:-5}"
CYCLES="${CYCLES:-forever}"
RUN_ID="${RUN_ID:-$(date '+%Y%m%d-%H%M%S')}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs/runs/$RUN_ID}"

mkdir -p "$LOG_DIR"

API_PID=""
DAEMON_PID=""
POLL_PID=""
STARTED_API=0

cleanup() {
  for pid in "$POLL_PID" "$DAEMON_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  if [[ "$STARTED_API" -eq 1 && -n "$API_PID" ]] && kill -0 "$API_PID" 2>/dev/null; then
    kill "$API_PID" 2>/dev/null || true
    wait "$API_PID" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

wait_for_http() {
  local url="$1"
  for _ in $(seq 1 60); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "Timed out waiting for $url" >&2
  return 1
}

snapshot_poller() {
  local base_url="$1"
  while true; do
    capture_snapshot "$base_url"
    sleep "$POLL_INTERVAL"
  done
}

capture_snapshot() {
  local base_url="$1"
  local timestamp
  timestamp="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  local brain
  local dashboard
  local truth
  brain="$(curl -fsS "$base_url/api/brain/snapshot" || true)"
  dashboard="$(curl -fsS "$base_url/api/intelligence/learning-dashboard" || true)"
  truth="$(curl -fsS "$base_url/api/runtime/truth" || true)"

  if [[ -n "$brain" ]]; then
    printf '{"timestamp":"%s","payload":%s}\n' "$timestamp" "$brain" >>"$LOG_DIR/brain_snapshot.jsonl"
  fi
  if [[ -n "$dashboard" ]]; then
    printf '{"timestamp":"%s","payload":%s}\n' "$timestamp" "$dashboard" >>"$LOG_DIR/learning_dashboard.jsonl"
  fi
  if [[ -n "$truth" ]]; then
    printf '{"timestamp":"%s","payload":%s}\n' "$timestamp" "$truth" >>"$LOG_DIR/runtime_truth.jsonl"
  fi

  if [[ -n "$brain" && -n "$dashboard" ]]; then
    printf '{"timestamp":"%s","brain":%s,"dashboard":%s}\n' "$timestamp" "$brain" "$dashboard" | node -e 'const fs=require("fs"); const input=fs.readFileSync(0,"utf8"); const {timestamp, brain, dashboard}=JSON.parse(input); const queue=dashboard.task_queue||{}; const concepts=dashboard.concepts||{}; const world=dashboard.world||{}; const predictive=brain.predictive||{}; const runtime=brain.runtime||{}; const lastCycle=brain.last_cycle?.stats||{}; const line=[timestamp, `status=${runtime.status ?? "unknown"}`, `healthy=${runtime.healthy ?? false}`, `attempted=${lastCycle.attempted ?? 0}`, `solved=${lastCycle.solved ?? 0}`, `failed=${lastCycle.failed ?? 0}`, `queue_pending=${queue.pending ?? 0}`, `queue_done=${queue.done ?? 0}`, `concepts=${concepts.total_count ?? 0}`, `wiki_facts=${world.encyclopedia_fact_count ?? 0}`, `top_surprise=${predictive.top_domain ?? "n/a"}:${(predictive.top_domain_surprise ?? 0).toFixed(2)}`].join(" "); console.log(line);' >>"$LOG_DIR/learning_summary.log"
  fi
}

echo "Run id: $RUN_ID"
echo "Logs:   $LOG_DIR"
echo "DB:     $DB_PATH"

if curl -fsS "http://127.0.0.1:$API_PORT/api/health" >/dev/null 2>&1; then
  printf 'Reusing existing API server on http://127.0.0.1:%s\n' "$API_PORT" | tee "$LOG_DIR/api.log"
else
  (
    cd "$ROOT_DIR"
    cargo run --quiet -- serve --db "$DB_PATH" --port "$API_PORT" 2>&1 | tee "$LOG_DIR/api.log"
  ) &
  API_PID=$!
  STARTED_API=1
  wait_for_http "http://127.0.0.1:$API_PORT/api/health"
fi

daemon_args=(cargo run --quiet -- daemon --db "$DB_PATH" --batch-size "$BATCH_SIZE")
if [[ "$CYCLES" == "forever" ]]; then
  daemon_args+=(--forever)
else
  daemon_args+=(--cycles "$CYCLES")
fi

(
  cd "$ROOT_DIR"
  "${daemon_args[@]}" 2>&1 | tee "$LOG_DIR/daemon.log"
) &
DAEMON_PID=$!

snapshot_poller "http://127.0.0.1:$API_PORT" &
POLL_PID=$!

cat <<EOF

Services
  API:      http://127.0.0.1:$API_PORT
  Daemon:   batch_size=$BATCH_SIZE cycles=$CYCLES

Live logs
  $LOG_DIR/api.log
  $LOG_DIR/daemon.log
  $LOG_DIR/learning_summary.log

Telemetry archives
  $LOG_DIR/brain_snapshot.jsonl
  $LOG_DIR/learning_dashboard.jsonl
  $LOG_DIR/runtime_truth.jsonl

Press Ctrl+C to stop everything.
EOF

wait "$DAEMON_PID"
capture_snapshot "http://127.0.0.1:$API_PORT"
