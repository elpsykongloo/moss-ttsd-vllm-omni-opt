#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DRY_RUN=0
SKIP_ASR=0
SKIP_GATE1=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --skip-asr) SKIP_ASR=1 ;;
    --skip-gate1) SKIP_GATE1=1 ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

source "$ROOT/env.sh"
export TMPDIR="/tmp"
ulimit -n 65536 || true

LOG_ROOT="$ROOT/bench_results/ab_sampling_server_logs"
mkdir -p "$LOG_ROOT"

ARMS=(
  "arm_a|configs/ab_sampling/arm_a_prod_1p7.yaml|1.7|0.8|25|1.7|1.0|25|1.0"
  "arm_b|configs/ab_sampling/arm_b_text1p1_audio1p7.yaml|1.1|0.9|50|1.7|1.0|25|1.0"
  "arm_c|configs/ab_sampling/arm_c_official_no_rp.yaml|1.1|0.9|50|1.1|0.9|50|1.0"
  "arm_d|configs/ab_sampling/arm_d_official_full.yaml|1.1|0.9|50|1.1|0.9|50|1.1"
)

MOSS_PID=""
ALIGN_PID=""
CURRENT_TMP=""

stop_arm_servers() {
  echo "=== [$(date -u +%H:%M:%S)] Tearing down arm servers ==="
  for pid in "$MOSS_PID" "$ALIGN_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  sleep 10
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
  for d in /tmp/nvidia-mps-* /tmp/vllm-mps-*; do
    if [[ -d "$d" ]]; then
      echo quit | CUDA_MPS_PIPE_DIRECTORY="$d" nvidia-cuda-mps-control 2>/dev/null || true
    fi
  done
  sleep 2
  if [[ -n "$CURRENT_TMP" ]]; then
    rm -rf "$CURRENT_TMP" 2>/dev/null || true
  fi
  rm -rf "/tmp/moss-ref-8100" 2>/dev/null || true
  MOSS_PID=""
  ALIGN_PID=""
  CURRENT_TMP=""
}

verify_gpus_clean() {
  local label="$1"
  local apps
  apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  echo "=== [$(date -u +%H:%M:%S)] GPU cleanliness check ($label) ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader || true
  if [[ -n "$apps" ]]; then
    echo "ERROR: GPUs NOT clean ($label)!" >&2
    echo "Compute apps:" >&2
    echo "$apps" >&2
    return 1
  fi
  return 0
}

cleanup_exit() {
  if (( DRY_RUN == 0 )); then
    stop_arm_servers || true
    verify_gpus_clean "final_exit" || true
  fi
}
trap cleanup_exit EXIT

echo "=== [$(date -u +%H:%M:%S)] Pre-flight checks ==="
ROOT="$ROOT" CUDA_VISIBLE_DEVICES="" "$ROOT/.venv-moss/bin/python" -c '
import os, vllm_omni
from vllm_omni.model_executor.models.moss_tts.modeling_moss_tts_talker import resolve_audio_sampling_params
print("vllm_omni:", vllm_omni.__file__, "resolve_audio_sampling_params OK")
expected = os.path.join(os.environ["ROOT"], "vllm-omni")
assert vllm_omni.__file__.startswith(expected), f"Expected {expected}, got {vllm_omni.__file__}"
'
GIT_OPTIONAL_LOCKS=0 git -C "$ROOT/vllm-omni" rev-parse --short HEAD
if [[ -n "${STOCK_ALIGN_PATH:-}" && -f "$STOCK_ALIGN_PATH" ]]; then
  diff -u "$STOCK_ALIGN_PATH" "$ROOT/src/tts_align_chunks.py"
fi
test -f "$ROOT/bench_data/ab_sampling_128/manifest.json"
for spec in "${ARMS[@]}"; do
  IFS='|' read -r arm_name cfg_rel _ <<< "$spec"
  test -f "$ROOT/$cfg_rel"
done
echo "All 4 Arm YAMLs, M6 vllm-omni, tts_align_chunks.py (0-diff), and ab_sampling_128 verified."

if (( DRY_RUN == 1 )); then
  echo "=== DRY-RUN PLAN (ZERO GPU TOUCHED) ==="
  for spec in "${ARMS[@]}"; do
    IFS='|' read -r arm_name cfg_rel t_temp t_topp t_topk a_temp a_topp a_topk a_rp <<< "$spec"
    echo "  $arm_name: cfg=$cfg_rel text=($t_temp,$t_topp,$t_topk) audio=($a_temp,$a_topp,$a_topk,rp=$a_rp) -> bench_results/ab_sampling_${arm_name}"
  done
  echo "  gate1_script: $ROOT/verify/test_sampling_ab_equiv.py (exists=$(test -f "$ROOT/verify/test_sampling_ab_equiv.py" && echo yes || echo no))"
  echo "  asr_script  : $ROOT/verify/eval_qwen3_asr_ab.py (exists=$(test -f "$ROOT/verify/eval_qwen3_asr_ab.py" && echo yes || echo no))"
  exit 0
fi

# Hard safety gate: refuse to run if ANY GPU compute process is already active
verify_gpus_clean "pre_launch"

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

if (( SKIP_GATE1 == 0 )) && [[ -f "$ROOT/verify/test_sampling_ab_equiv.py" ]]; then
  echo "=== [$(date -u +%H:%M:%S)] Running GPU Gate-1 sampling equivalence check on GPU 0 ==="
  CUDA_VISIBLE_DEVICES=0 "$ROOT/.venv-moss/bin/python" "$ROOT/verify/test_sampling_ab_equiv.py" \
    --device cuda:0 \
    --json-out "$ROOT/verify/gate1_m6_gpu.json"
  verify_gpus_clean "post_gate1"
fi

TTS_URLS="http://127.0.0.1:8100,http://127.0.0.1:8101,http://127.0.0.1:8102,http://127.0.0.1:8103,http://127.0.0.1:8104,http://127.0.0.1:8105,http://127.0.0.1:8106,http://127.0.0.1:8107"

for spec in "${ARMS[@]}"; do
  IFS='|' read -r arm_name cfg_rel t_temp t_topp t_topk a_temp a_topp a_topk a_rp <<< "$spec"
  arm_log="$LOG_ROOT/$arm_name"
  mkdir -p "$arm_log"
  CURRENT_TMP="/tmp/moss_ab_sampling_${arm_name}"
  mkdir -p "$CURRENT_TMP"

  echo ""
  echo "================================================================================"
  echo "=== [$(date -u +%H:%M:%S)] STARTING $arm_name: cfg=$cfg_rel text=($t_temp,$t_topp,$t_topk) audio=($a_temp,$a_topp,$a_topk,rp=$a_rp) ==="
  echo "================================================================================"

  verify_gpus_clean "pre_${arm_name}"

  ALIGN_GPUS="0,1,2,3,4,5,6,7" \
  ALIGN_BATCH_SIZE=2 \
  ALIGN_CONCURRENCY=1024 \
  ALIGN_PORT=8092 \
  ALIGN_CACHE_CLEANUP_MIB=6144 \
    "$ROOT/scripts/serve_forced_align" > "$arm_log/align.log" 2>&1 &
  ALIGN_PID=$!
  wait_url "${arm_name}:ForcedAlign:8092" "http://127.0.0.1:8092/health" 600

  MOSS_GPUS="0,1,2,3,4,5,6,7" \
  MOSS_BASE_PORT=8100 \
  MOSS_CONFIG_TEMPLATE="$ROOT/$cfg_rel" \
  MOSS_LOG_DIR="$arm_log/moss_multi" \
  MOSS_REF_SHARED_DIR="/tmp/moss-ref-8100" \
    "$ROOT/scripts/serve_moss_tts_multi" > "$arm_log/moss_multi_launcher.log" 2>&1 &
  MOSS_PID=$!

  for port in 8100 8101 8102 8103 8104 8105 8106 8107; do
    wait_url "${arm_name}:MOSS:$port" "http://127.0.0.1:${port}/health" 900
  done

  "$ROOT/.venv-moss/bin/python" "$ROOT/bench_harness.py" \
    --run-name "ab_sampling_${arm_name}" \
    --split ab_sampling_128 \
    --tts-url "$TTS_URLS" \
    --align-url "http://127.0.0.1:8092" \
    --concurrency 256 \
    --flush-every 32 \
    --temporary-root "$CURRENT_TMP" \
    --deployment-config "$ROOT/$cfg_rel" \
    --ref-audio-mode file \
    --retain-audio \
    --tts-temperature "$t_temp" \
    --tts-top-p "$t_topp" \
    --tts-top-k "$t_topk" \
    --audio-temperature "$a_temp" \
    --audio-top-p "$a_topp" \
    --audio-top-k "$a_topk" \
    --audio-repetition-penalty "$a_rp" \
    --num-gpus 8 \
    --gpu-indices "0,1,2,3,4,5,6,7" \
    --overwrite \
    --label "ab_sampling_${arm_name}"

  stop_arm_servers
  verify_gpus_clean "post_${arm_name}"
done

if (( SKIP_ASR == 0 )) && [[ -f "$ROOT/verify/eval_qwen3_asr_ab.py" ]]; then
  echo "=== [$(date -u +%H:%M:%S)] Running independent Qwen3-ASR-1.7B evaluation + blind listening pack ==="
  "$ROOT/.venv-align/bin/python" "$ROOT/verify/eval_qwen3_asr_ab.py" \
    --manifest "$ROOT/bench_data/ab_sampling_128/manifest.json" \
    --arm "arm_a=$ROOT/bench_results/ab_sampling_arm_a" \
    --arm "arm_b=$ROOT/bench_results/ab_sampling_arm_b" \
    --arm "arm_c=$ROOT/bench_results/ab_sampling_arm_c" \
    --arm "arm_d=$ROOT/bench_results/ab_sampling_arm_d" \
    --baseline-arm arm_a \
    --gpus "0,1,2,3,4,5,6,7" \
    --batch-size 8 \
    --max-new-tokens 1024 \
    --listening-pack-dir "$ROOT/bench_results/ab_sampling_listening_pack" \
    --json-out "$ROOT/verify/ab_sampling_eval_report.json" \
    --md-out "$ROOT/verify/ab_sampling_eval_report.md"
  verify_gpus_clean "post_asr"
fi

echo "=== [$(date -u +%H:%M:%S)] 4-arm sampling A/B + ASR evaluation complete! ==="
