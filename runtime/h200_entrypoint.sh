#!/usr/bin/env bash
# Historical local path. Images copy the actual script into /opt/vt2/scripts/h200.
set -euo pipefail
exec bash "$(dirname "$0")/../scripts/h200/entrypoint.sh" "$@"
