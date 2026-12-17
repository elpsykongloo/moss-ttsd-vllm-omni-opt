#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_URL="${VLLM_OMNI_UPSTREAM_URL:-https://github.com/vllm-project/vllm-omni.git}"
UPSTREAM_COMMIT="${VLLM_OMNI_UPSTREAM_COMMIT:-06a2882}"
TARGET_DIR="${1:-$ROOT/vllm-omni}"
PATCH_DIR="$ROOT/patches/vllm-omni"

if [[ ! -d "$PATCH_DIR" ]]; then
  echo "ERROR: patch directory not found: $PATCH_DIR" >&2
  exit 1
fi

if [[ ! -d "$TARGET_DIR/.git" ]]; then
  echo "Cloning $UPSTREAM_URL -> $TARGET_DIR ..."
  git clone "$UPSTREAM_URL" "$TARGET_DIR"
fi

echo "Checking out upstream base commit $UPSTREAM_COMMIT in $TARGET_DIR ..."
git -C "$TARGET_DIR" fetch origin "$UPSTREAM_COMMIT" 2>/dev/null || true
git -C "$TARGET_DIR" checkout -B moss-ttsd-opt "$UPSTREAM_COMMIT"

echo "Applying 4 MOSS-TTSD optimization patches ..."
git -C "$TARGET_DIR" am "$PATCH_DIR"/000*.patch

echo ""
echo "Patched vllm-omni ready at: $TARGET_DIR"
echo "Install in editable mode into your vllm-omni venv:"
echo "  .venv-moss/bin/pip install --no-build-isolation --no-deps -e \"$TARGET_DIR\""
