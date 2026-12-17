#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$ROOT/bench_results/baseline_server_logs"
mkdir -p "$LOG_DIR"

# Stock unpatched vllm-omni mode (point STOCK_VLLM_OMNI_ROOT at an unpatched v0.34.0/06a2882 checkout)
export MOSS_OPT_USE_STOCK_VLLM_OMNI=1
source "$ROOT/env.sh"
if [[ -n "${STOCK_VLLM_OMNI_ROOT:-}" ]]; then
  export PYTHONPATH="$STOCK_VLLM_OMNI_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
ulimit -n 65536 || true

MOSS_PID=""
ALIGN_PID=""

cleanup() {
  echo "=== [$(date -u +%H:%M:%S)] Cleaning up baseline servers ==="
  for pid in "$MOSS_PID" "$ALIGN_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  sleep 5
  for pid in "$MOSS_PID" "$ALIGN_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
  done
  # Catch any detached vllm/uvicorn worker processes from baseline servers only
  pkill -TERM -f "vllm.entrypoints.cli.main serve" 2>/dev/null || true
  pkill -TERM -f "VLLM::" 2>/dev/null || true
  pkill -TERM -f "src.forced_align_service:app" 2>/dev/null || true
  sleep 3
  pkill -KILL -f "vllm.entrypoints.cli.main serve" 2>/dev/null || true
  pkill -KILL -f "VLLM::" 2>/dev/null || true
  pkill -KILL -f "src.forced_align_service:app" 2>/dev/null || true
  echo "=== GPU state after cleanup ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader || true
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [$(date -u +%H:%M:%S)] Pre-flight checks ==="
"$ROOT/scripts/serve_moss_tts" --check
"$ROOT/scripts/serve_forced_align" --check
ROOT="$ROOT" "$ROOT/.venv-moss/bin/python" -c 'import os, vllm_omni; print("Baseline vllm_omni path:", vllm_omni.__file__); assert not vllm_omni.__file__.startswith(os.path.join(os.environ["ROOT"], "vllm-omni"))'

echo "=== [$(date -u +%H:%M:%S)] Starting ForcedAlign (port 8092, 8 GPUs) & MOSS-TTSD (port 8091, 8 GPUs) ==="
setsid "$ROOT/scripts/serve_forced_align" > "$LOG_DIR/align.log" 2>&1 &
ALIGN_PID=$!
setsid "$ROOT/scripts/serve_moss_tts" > "$LOG_DIR/moss.log" 2>&1 &
MOSS_PID=$!
echo "ALIGN_PID=$ALIGN_PID MOSS_PID=$MOSS_PID"

wait_health() {
  local name="$1" url="$2" pid="$3" log="$4" timeout="$5"
  local elapsed=0
  while (( elapsed < timeout )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: $name (pid $pid) died during startup! Last 50 lines of $log:" >&2
      tail -n 50 "$log" >&2 || true
      exit 1
    fi
    if curl -fsS --max-time 3 "$url" >/dev/null 2>&1; then
      echo "=== [$(date -u +%H:%M:%S)] $name READY after ${elapsed}s ==="
      return 0
    fi
    sleep 5
    elapsed=$((elapsed + 5))
    if (( elapsed % 60 == 0 )); then
      echo "  [$(date -u +%H:%M:%S)] still waiting for $name (${elapsed}s)..."
    fi
  done
  echo "ERROR: $name timed out after ${timeout}s" >&2
  tail -n 50 "$log" >&2 || true
  exit 1
}

wait_health "ForcedAlign" "http://127.0.0.1:8092/health" "$ALIGN_PID" "$LOG_DIR/align.log" 600
wait_health "MOSS-TTSD" "http://127.0.0.1:8091/health" "$MOSS_PID" "$LOG_DIR/moss.log" 1800

echo "=== [$(date -u +%H:%M:%S)] GPU state after server startup ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader

echo "=== [$(date -u +%H:%M:%S)] Running golden_8 baseline ==="
"$ROOT/.venv-moss/bin/python" "$ROOT/bench_harness.py" \
  --run-name baseline_stock_golden8 \
  --split golden_8 \
  --concurrency 8 \
  --stock-vllm-omni \
  --overwrite \
  --label "stock_8gpu_baseline_golden8"

echo "=== [$(date -u +%H:%M:%S)] Running prod_512 baseline (concurrency=256) ==="
"$ROOT/.venv-moss/bin/python" "$ROOT/bench_harness.py" \
  --run-name baseline_stock_prod512 \
  --split prod_512 \
  --concurrency 256 \
  --stock-vllm-omni \
  --overwrite \
  --label "stock_8gpu_baseline_prod512"

echo "=== [$(date -u +%H:%M:%S)] Baseline runs complete! ==="
