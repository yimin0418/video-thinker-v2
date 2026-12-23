# Video Reasoning Task: `vt2_97d137d29625140e1915`

## Video Context
- Source video path (read-only): `synthetic://relations_fixture`
- Total duration: `60.0` seconds
- Initial sparse overview frames (`0` frames) manifest: `/workspace/overview/manifest.json`

## Question
In what order do these actions involving the coach in yellow occur? (A) She stretches both arms out to her sides. (B) She touches her forehead. (C) She points at the ceiling. Give the three letters in chronological order, separated by commas.

## Observability Contract & Tools
1. Start by inspecting the sparse overview frames in `/workspace/overview/`.
2. **Never fabricate `<time>` intervals or visual descriptions for moments you did not visually observe.**
3. Whenever a needed detail falls in the gap between overview frames or appears blurry, invoke the audited clip inspector to inspect high-FPS frames:
   ```bash
   python3 /workspace/tools/zoom_clip.py \
     --video synthetic://relations_fixture \
     --start <start_sec> --end <end_sec> --fps 2.0
   ```
   Every call logs your inspected interval to `/workspace/.viewed_log.json` and returns extracted frame paths.

## Required Output (`/workspace/output.json`)
Write one JSON object to `/workspace/output.json` with these fields.

- `evidence` must be a non-empty array of objects with numeric `start` and `end` in seconds and a factual `caption` string. Cite only the necessary observed spans.
- `reasoning` must be a short string explaining how the cited evidence supports your answer.
- `answer` must match the ordering format. List every event label exactly once in chronological order, earliest first. Use a comma-separated string or a JSON array of single-letter strings.
