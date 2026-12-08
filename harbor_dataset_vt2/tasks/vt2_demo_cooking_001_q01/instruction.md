# Video Reasoning Task: `vt2_demo_cooking_001_q01`

## Video Context
- Source video path (read-only): `/mnt/videos_ro/demo_cooking_001.mp4`
- Total duration: `75.0` seconds
- Initial sparse overview frames (`16` frames) manifest: `/workspace/overview/manifest.json`

## Question
Which sequence accurately captures all batter preparation and baking steps shown before the finished cake is removed?

### Candidate Options
- **A**. Whisking eggs with flour, folding melted butter into the batter, and baking in a 180 C oven.
- **B**. Folding melted butter into dry flour directly without whisking eggs, then baking in a 180 C oven.
- **C**. Whisking eggs with flour and placing the batter straight into a 180 C oven without adding melted butter.
- **D**. Whisking eggs with flour and folding melted butter into the batter, then leaving the bowl on the counter without baking.

## Observability Contract & Tools
1. Start by inspecting the sparse overview frames in `/workspace/overview/`.
2. **Never fabricate `<time>` intervals or visual descriptions for moments you did not visually observe.**
3. Whenever a needed detail falls in the gap between overview frames or appears blurry, invoke the audited clip inspector to inspect high-FPS frames:
   ```bash
   python3 /workspace/tools/zoom_clip.py \
     --video "/mnt/videos_ro/demo_cooking_001.mp4" \
     --start <start_sec> --end <end_sec> --fps 2.0
   ```
   Every call logs your inspected interval to `/workspace/.viewed_log.json` and returns extracted frame paths.

## Required Output (`/workspace/output.json`)
Write your final answer and grounded evidence spans to `/workspace/output.json`:
```json
{
  "evidence": [
    {"start": 2.0, "end": 12.0, "caption": "Concise factual visual clue observed in this interval."}
  ],
  "reasoning": "Step-by-step deduction integrating all cited visual evidence.",
  "answer": "A"
}
```
- Cite **only** the minimal set of necessary evidence spans (extraneous or unviewed spans are penalized by Span-F1 and the Observability Contract).
