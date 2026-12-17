#!/usr/bin/env bash
# Shared environment defaults for moss-ttsd-vllm-omni-opt.
# Optional local overrides (gitignored) can be placed in .env.local.
export MOSS_OPT_ROOT="${MOSS_OPT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
if [[ -f "$MOSS_OPT_ROOT/.env.local" ]]; then
  # shellcheck disable=SC1091
  source "$MOSS_OPT_ROOT/.env.local"
fi
export MOSS_TTSD_MODEL="${MOSS_TTSD_MODEL:-$MOSS_OPT_ROOT/checkpoints/OpenMOSS-Team/MOSS-TTSD-v1.0}"
export MOSS_TTS_CODEC_PATH="${MOSS_TTS_CODEC_PATH:-$MOSS_OPT_ROOT/checkpoints/OpenMOSS-Team/MOSS-Audio-Tokenizer}"
export ALIGN_MODEL="${ALIGN_MODEL:-$MOSS_OPT_ROOT/checkpoints/Qwen/Qwen3-ForcedAligner-0.6B-hf}"
# Ensure PYTHONPATH points to local patched vllm-omni unless MOSS_OPT_USE_STOCK_VLLM_OMNI=1
if [[ "${MOSS_OPT_USE_STOCK_VLLM_OMNI:-0}" != "1" ]]; then
  export PYTHONPATH="$MOSS_OPT_ROOT/vllm-omni${PYTHONPATH:+:$PYTHONPATH}"
fi
