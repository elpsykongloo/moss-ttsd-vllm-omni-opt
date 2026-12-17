#!/usr/bin/env bash

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$project_root/.env.local" ]]; then
  # shellcheck disable=SC1091
  source "$project_root/.env.local"
fi
export XDG_CACHE_HOME="$project_root/.cache"
export XDG_CONFIG_HOME="$project_root/.cache/config"
export XDG_DATA_HOME="$project_root/.cache/share"
export XDG_STATE_HOME="$project_root/.cache/state"
export TMPDIR="$project_root/.cache/tmp"
export PIP_CACHE_DIR="$project_root/.cache/pip"
export PYTHONPYCACHEPREFIX="$project_root/.cache/python"
export HF_HOME="$project_root/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MODELSCOPE_CACHE="$project_root/.cache/modelscope"
export MODELSCOPE_HOME="$project_root/.cache/modelscope-home"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME"
