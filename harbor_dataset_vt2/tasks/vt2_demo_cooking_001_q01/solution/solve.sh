#!/usr/bin/env bash
set -euo pipefail

WS_DIR="${VT2_WORKSPACE:-/workspace}"
DRY_RUN_FLAG="${VT2_DRY_RUN:+--dry-run}"

python3 "$WS_DIR/tools/zoom_clip.py" --video "/mnt/videos_ro/demo_cooking_001.mp4" --start 2.0 --end 12.0 --fps 2.0 --out-dir "$WS_DIR/clips" --audit-log "$WS_DIR/.viewed_log.json" $DRY_RUN_FLAG >/dev/null
python3 "$WS_DIR/tools/zoom_clip.py" --video "/mnt/videos_ro/demo_cooking_001.mp4" --start 24.0 --end 34.0 --fps 2.0 --out-dir "$WS_DIR/clips" --audit-log "$WS_DIR/.viewed_log.json" $DRY_RUN_FLAG >/dev/null
python3 "$WS_DIR/tools/zoom_clip.py" --video "/mnt/videos_ro/demo_cooking_001.mp4" --start 42.0 --end 54.0 --fps 2.0 --out-dir "$WS_DIR/clips" --audit-log "$WS_DIR/.viewed_log.json" $DRY_RUN_FLAG >/dev/null

cat <<'EOF' > "$WS_DIR/output.json"
{
  "evidence": [
    {
      "start": 2.0,
      "end": 12.0,
      "caption": "The chef cracks two eggs into a glass bowl and whisks them with flour."
    },
    {
      "start": 24.0,
      "end": 34.0,
      "caption": "The chef pours melted butter into the batter and folds it with a spatula."
    },
    {
      "start": 42.0,
      "end": 54.0,
      "caption": "The chef sets the oven to 180 C and places the baking pan inside."
    }
  ],
  "reasoning": "Integrating all three inspected intervals confirms that the chef first whisks eggs with flour (2-12s), then folds in melted butter (24-34s), and finally sets the oven to 180 C and puts the pan inside (42-54s), matching option A.",
  "answer": "A"
}
EOF
echo "[solve.sh] Oracle solution written to $WS_DIR/output.json"
