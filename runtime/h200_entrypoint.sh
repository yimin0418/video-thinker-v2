#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/ml/input/data/model}"
MEDIA_DIR="${MEDIA_DIR:-/opt/ml/input/data/data/media}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/opt/ml/checkpoints}"
OUTPUT_DIR="${OUTPUT_DIR:-/opt/ml/output/data}"
VT2_TP="${VT2_TP:-2}"
VT2_LIMIT="${VT2_LIMIT:-10}"
VT2_K_SLOTS="${VT2_K_SLOTS:-2}"

mkdir -p "$CHECKPOINT_DIR" "$OUTPUT_DIR"
cd /opt/vt2

echo "[vt2-entrypoint] host=$(hostname) tp=${VT2_TP} limit=${VT2_LIMIT} k=${VT2_K_SLOTS}"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader || true
echo "[vt2-entrypoint] model files: $(ls -1 "$MODEL_DIR" | wc -l)"
echo "[vt2-entrypoint] media files: $(ls -1 "$MEDIA_DIR"/*.mp4 2>/dev/null | wc -l)"

on_fail() {
  local rc=$?
  echo "vla-017-vt2 smoke job failed with exit code ${rc}" > /opt/ml/output/failure || true
  exit "$rc"
}
trap on_fail ERR

export PYTHONPATH="/opt/vt2:${PYTHONPATH:-}"
python3 -m runtime.h200_smoke_runner \
  --model-dir "$MODEL_DIR" \
  --media-dir "$MEDIA_DIR" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --tp "$VT2_TP" \
  --limit "$VT2_LIMIT" \
  --k-slots "$VT2_K_SLOTS"
