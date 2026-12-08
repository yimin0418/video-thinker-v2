#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="${VT2_WORKSPACE:-/workspace}"
REWARD_DIR="${VT2_REWARD_DIR:-/logs/verifier}"

python3 "$SCRIPT_DIR/verify.py" \
  --workspace "$WS_DIR" \
  --gt "$SCRIPT_DIR/ground_truth.json" \
  --reward-dir "$REWARD_DIR"
