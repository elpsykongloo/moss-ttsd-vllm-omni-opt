#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_TAG="${1:-peak_8gpu_m5pdl}"
LOG_DIR="$ROOT/bench_results/${RUN_TAG}_server_logs"
TMP_STAGE="/tmp/moss_chunkwise_${RUN_TAG}"
mkdir -p "$LOG_DIR" "$TMP_STAGE"

source "$ROOT/env.sh"
export TMPDIR="/tmp"
ulimit -n 65536 || true

MOSS_PID=""
ALIGN_PID=""

cleanup() {
  echo "=== [$(date -u +%H:%M:%S)] Stopping 8-GPU optimized servers gracefully ==="
  for pid in "$MOSS_PID" "$ALIGN_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  sleep 12
  for pid in "$MOSS_PID" "$ALIGN_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null || true
    fi
  done
  sleep 5
  pkill -TERM -f "vllm.entrypoints.cli.main serve" 2>/dev/null || true
  pkill -TERM -f "VLLM::" 2>/dev/null || true
  pkill -TERM -f "src.forced_align_service:app" 2>/dev/null || true
  sleep 5
  pkill -KILL -f "vllm.entrypoints.cli.main serve" 2>/dev/null || true
  pkill -KILL -f "VLLM::" 2>/dev/null || true
  pkill -KILL -f "src.forced_align_service:app" 2>/dev/null || true
  # Shut down any leftover private MPS daemons if still running
  for d in /tmp/nvidia-mps-* /tmp/vllm-mps-*; do
    if [[ -d "$d" ]]; then
      echo quit | CUDA_MPS_PIPE_DIRECTORY="$d" nvidia-cuda-mps-control 2>/dev/null || true
    fi
  done
  sleep 2
  rm -rf "$TMP_STAGE" "/tmp/moss-ref-8100" 2>/dev/null || true
  echo "=== GPU state after cleanup ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader || true
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [$(date -u +%H:%M:%S)] Pre-flight checks ==="
ROOT="$ROOT" "$ROOT/.venv-moss/bin/python" -c '
import os, vllm, vllm_omni
print("Optimized vllm:", vllm.__version__, "vllm_omni:", vllm_omni.__file__)
expected = os.path.join(os.environ["ROOT"], "vllm-omni")
assert vllm_omni.__file__.startswith(expected), f"Expected {expected}, got {vllm_omni.__file__}"
'
GIT_OPTIONAL_LOCKS=0 git -C "$ROOT/vllm-omni" rev-parse --short HEAD
if [[ -n "${STOCK_ALIGN_PATH:-}" && -f "$STOCK_ALIGN_PATH" ]]; then
  diff -u "$STOCK_ALIGN_PATH" "$ROOT/src/tts_align_chunks.py"
fi

echo "=== [$(date -u +%H:%M:%S)] Checking all 8 GPUs are clean before launch ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

echo "=== [$(date -u +%H:%M:%S)] Starting ForcedAlign (8 GPUs, BS=2, conc=1024, port 8092) ==="
ALIGN_GPUS="0,1,2,3,4,5,6,7" \
ALIGN_BATCH_SIZE=2 \
ALIGN_CONCURRENCY=1024 \
ALIGN_PORT=8092 \
ALIGN_CACHE_CLEANUP_MIB=6144 \
  "$ROOT/scripts/serve_forced_align" > "$LOG_DIR/align.log" 2>&1 &
ALIGN_PID=$!

wait_url() {
  local name="$1" url="$2" timeout="$3"
  local elapsed=0
  while (( elapsed < timeout )); do
    if curl -fsS --max-time 3 "$url" >/dev/null 2>&1; then
      echo "  [$(date -u +%H:%M:%S)] $name READY (${elapsed}s)"
      return 0
    fi
    sleep 5
    elapsed=$((elapsed + 5))
    if (( elapsed % 60 == 0 )); then
      echo "  [$(date -u +%H:%M:%S)] waiting for $name (${elapsed}s)..."
    fi
  done
  echo "ERROR: $name ($url) timed out after ${timeout}s" >&2
  exit 1
}

wait_url "ForcedAlign:8092" "http://127.0.0.1:8092/health" 600

echo "=== [$(date -u +%H:%M:%S)] Starting MOSS-TTSD 8x1-GPU (ports 8100..8107) ==="
MOSS_GPUS="0,1,2,3,4,5,6,7" \
MOSS_BASE_PORT=8100 \
MOSS_CONFIG_TEMPLATE="${MOSS_CONFIG_TEMPLATE:-$ROOT/configs/moss-ttsd-1gpu-opt.yaml}" \
MOSS_LOG_DIR="$LOG_DIR/moss_multi" \
MOSS_REF_SHARED_DIR="/tmp/moss-ref-8100" \
  "$ROOT/scripts/serve_moss_tts_multi" > "$LOG_DIR/moss_multi_launcher.log" 2>&1 &
MOSS_PID=$!
echo "ALIGN_PID=$ALIGN_PID MOSS_PID=$MOSS_PID"

for port in 8100 8101 8102 8103 8104 8105 8106 8107; do
  wait_url "MOSS:$port" "http://127.0.0.1:${port}/health" 900
done

echo "=== [$(date -u +%H:%M:%S)] All 8 MOSS instances + ForcedAlign READY ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw --format=csv,noheader

TTS_URLS="http://127.0.0.1:8100,http://127.0.0.1:8101,http://127.0.0.1:8102,http://127.0.0.1:8103,http://127.0.0.1:8104,http://127.0.0.1:8105,http://127.0.0.1:8106,http://127.0.0.1:8107"
DEPLOY_CFG="${MOSS_CONFIG_TEMPLATE:-$ROOT/configs/moss-ttsd-1gpu-opt.yaml}"

echo "=== [$(date -u +%H:%M:%S)] 1/3 Running golden_8 (warmup + Gate 2 golden check) ==="
"$ROOT/.venv-moss/bin/python" "$ROOT/bench_harness.py" \
  --run-name "${RUN_TAG}_golden8" \
  --split golden_8 \
  --tts-url "$TTS_URLS" \
  --align-url "http://127.0.0.1:8092" \
  --concurrency 8 \
  --flush-every 8 \
  --temporary-root "$TMP_STAGE" \
  --deployment-config "$DEPLOY_CFG" \
  --ref-audio-mode file \
  --num-gpus 8 \
  --gpu-indices "0,1,2,3,4,5,6,7" \
  --overwrite \
  --label "${RUN_TAG}_golden8"

echo "=== [$(date -u +%H:%M:%S)] 2/3 Running prod_512 (apples-to-apples vs baseline + Gate 2/3) ==="
"$ROOT/.venv-moss/bin/python" "$ROOT/bench_harness.py" \
  --run-name "${RUN_TAG}_prod512" \
  --split prod_512 \
  --tts-url "$TTS_URLS" \
  --align-url "http://127.0.0.1:8092" \
  --concurrency 1024 \
  --flush-every 64 \
  --temporary-root "$TMP_STAGE" \
  --deployment-config "$DEPLOY_CFG" \
  --ref-audio-mode file \
  --num-gpus 8 \
  --gpu-indices "0,1,2,3,4,5,6,7" \
  --overwrite \
  --label "${RUN_TAG}_prod512"

echo "=== [$(date -u +%H:%M:%S)] 3/3 Running prod_2048 (full 8xB=128=1024 sustained steady-state peak) ==="
"$ROOT/.venv-moss/bin/python" "$ROOT/bench_harness.py" \
  --run-name "${RUN_TAG}_prod2048" \
  --split prod_2048 \
  --tts-url "$TTS_URLS" \
  --align-url "http://127.0.0.1:8092" \
  --concurrency 1024 \
  --flush-every 64 \
  --temporary-root "$TMP_STAGE" \
  --deployment-config "$DEPLOY_CFG" \
  --ref-audio-mode file \
  --num-gpus 8 \
  --gpu-indices "0,1,2,3,4,5,6,7" \
  --overwrite \
  --label "${RUN_TAG}_prod2048"

echo "=== [$(date -u +%H:%M:%S)] All 8-GPU peak benchmarks complete! ==="
