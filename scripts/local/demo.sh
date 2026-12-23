#!/usr/bin/env bash
# Generate and replay the shipped synthetic exercise without a model.
set -euo pipefail
cd "$(dirname "$0")/../.."
args=(--backend offline --manifest examples/seeds_manifest.jsonl
      --out-dir "${1:-artifacts/synthesis/example}")
python3 -m workflows.synthesis "${args[@]}"
python3 -m workflows.synthesis "${args[@]}" --replay
