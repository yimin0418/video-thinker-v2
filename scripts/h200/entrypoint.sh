#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/ml/input/data/model}"
MEDIA_DIR="${MEDIA_DIR:-/opt/ml/input/data/data/media}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/opt/ml/checkpoints}"
OUTPUT_DIR="${OUTPUT_DIR:-/opt/ml/output/data}"
VT2_TP="${VT2_TP:-2}"
VT2_LIMIT="${VT2_LIMIT:-10}"
VT2_MODE="${VT2_MODE:-synthesis}"
VT2_K_SLOTS="${VT2_K_SLOTS:-2}"

mkdir -p "$CHECKPOINT_DIR" "$OUTPUT_DIR"
cd "$(dirname "$0")/../.."

echo "[vt2-entrypoint] mode=${VT2_MODE} host=$(hostname) tp=${VT2_TP} limit=${VT2_LIMIT} k=${VT2_K_SLOTS}"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader || true
echo "[vt2-entrypoint] model files: $(ls -1 "$MODEL_DIR" | wc -l)"
echo "[vt2-entrypoint] media files: $(ls -1 "$MEDIA_DIR"/*.mp4 2>/dev/null | wc -l)"

on_fail() {
  local rc=$?
  echo "vt2 ${VT2_MODE} job failed with exit code ${rc}" > /opt/ml/output/failure || true
  exit "$rc"
}
trap on_fail ERR

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
if [[ "$VT2_MODE" == "synthesis" ]]; then
  synthesis_args=(--media-dir "$MEDIA_DIR" --out-dir "$CHECKPOINT_DIR/synthesis")
  # Keep the job type (synthesis vs. legacy-smoke) separate from per-video control.
  if [[ -n "${VT2_SYNTHESIS_MODE:-}" ]]; then
    synthesis_args+=(--mode "$VT2_SYNTHESIS_MODE")
  fi
  if [[ -n "${VT2_AGENT_STEPS:-}" ]]; then
    synthesis_args+=(--agent-steps "$VT2_AGENT_STEPS")
  fi
  if [[ "${VT2_GROUNDED:-0}" == "1" ]]; then
    synthesis_args+=(--grounded)
  fi
  if [[ "${VT2_VISUAL_EVENTS:-0}" == "1" ]]; then
    synthesis_args+=(--visual-events --event-sampling "${VT2_EVENT_SAMPLING:-contrast}" --event-size "${VT2_EVENT_SIZE:-4}")
    if [[ "${VT2_GROUP_VIEWS:-0}" == "1" ]]; then
      synthesis_args+=(--group-views)
    fi
    if [[ "${VT2_LOCATE_EVIDENCE:-0}" == "1" ]]; then
      synthesis_args+=(--locate-evidence)
    fi
  fi
  python3 -m workflows.synthesis "${synthesis_args[@]}" \
    --backend vllm --model "$MODEL_DIR" --tp "$VT2_TP" --limit "$VT2_LIMIT" \
    --revision "${VT2_MODEL_REVISION:-}" --config "${VT2_CONFIG:-configs/workflow.json}"
  cp "$CHECKPOINT_DIR/synthesis/summary.json" "$CHECKPOINT_DIR/synthesis/candidates.jsonl" "$OUTPUT_DIR/"
  exit 0
elif [[ "$VT2_MODE" != "legacy-smoke" ]]; then
  echo "Unsupported VT2_MODE: $VT2_MODE" >&2
  exit 2
fi

python3 -m runtime.legacy.h200_smoke_runner \
  --model-dir "$MODEL_DIR" \
  --media-dir "$MEDIA_DIR" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --tp "$VT2_TP" \
  --limit "$VT2_LIMIT" \
  --k-slots "$VT2_K_SLOTS"
