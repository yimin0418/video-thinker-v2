#!/usr/bin/env python3
"""Standard Harbor Task exporter for Video-Thinker v2.

Exports a certified task JSON into a self-contained Harbor task directory:
  harbor_dataset_vt2/
  ├── dataset.toml
  └── tasks/<task_id>/
      ├── task.toml
      ├── instruction.md
      ├── environment/
      │   ├── Dockerfile
      │   └── workspace/
      │       ├── overview/manifest.json
      │       └── tools/zoom_clip.py
      ├── solution/solve.sh
      └── tests/
          ├── test.sh
          ├── verify.py          (self-contained: Span-F1 + Visibility Contract + Faithfulness hook)
          └── ground_truth.json  (hidden from agent during execution)
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import stat
from pathlib import Path
from typing import Dict, List


ANSWER_INSTRUCTIONS = {
    "mcq": "Return a JSON string containing exactly one option letter.",
    "ordering": (
        "List every event label exactly once in chronological order, earliest first. "
        "Use a comma-separated string or a JSON array of single-letter strings."
    ),
    "counting": "Return a single non-negative JSON integer without units, decimals or explanations.",
}


DATASET_TOML_TEMPLATE = """name = "video-thinker-v2"
version = "0.1.0"
description = "Video-Thinker v2 video reasoning tasks. See task metadata for review status."

[environment]
base_image = "vt2-runtime:latest"
video_volume_host = "${VT2_HOST_VIDEOS_DIR:-./videos_ro}"
video_volume_container = "/mnt/videos_ro"
read_only_videos = true
agent_network_disabled = true
verifier_judge_endpoint = "${VT2_VERIFIER_JUDGE_URL:-}"
"""


VERIFY_PY_CONTENT = '''#!/usr/bin/env python3
"""Self-contained Harbor Verifier for Video-Thinker v2 tasks.

Computes:
- format_ok: strict schema check on output.json
- answer_acc: exact match against hidden ground_truth.json
- span_f1 / e_recall / e_precision: Hungarian 1-to-1 optimal bipartite matching
  (eliminates span-spamming reward hacking!)
- vis_ok / vis_ratio: Observability Contract check against overview/manifest.json
  and .viewed_log.json (catches out-of-view hallucinated timestamps!)
- e_sem: optional semantic/counterfactual faithfulness score (1.0 fallback when
  offline deterministic mode is active; hooks into VT2_VERIFIER_JUDGE_URL if set)
- e_combined: span_f1 * vis_ok * e_sem (veto product)

Writes both reward.txt (scalar) and reward.json (multi-metric) for Harbor & RL Trainers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


Span = Tuple[float, float]


def temporal_iou(a: Span, b: Span) -> float:
    sa, ea = float(a[0]), float(a[1])
    sb, eb = float(b[0]), float(b[1])
    if ea <= sa or eb <= sb:
        return 0.0
    inter = max(0.0, min(ea, eb) - max(sa, sb))
    union = max(ea, eb) - min(sa, sb)
    return inter / union if union > 0.0 else 0.0


def hungarian_max_weight_matching(weight_matrix: Sequence[Sequence[float]]) -> Tuple[float, List[Tuple[int, int]]]:
    rows = len(weight_matrix)
    cols = len(weight_matrix[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        return 0.0, []
    n = max(rows, cols)
    max_val = max(max(row) for row in weight_matrix)
    cost = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(n):
            w = float(weight_matrix[i][j]) if (i < rows and j < cols) else 0.0
            cost[i + 1][j + 1] = max_val - w
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0][j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs: List[Tuple[int, int]] = []
    total = 0.0
    for j in range(1, n + 1):
        i = p[j]
        if 1 <= i <= rows and 1 <= j <= cols:
            pairs.append((i - 1, j - 1))
            total += float(weight_matrix[i - 1][j - 1])
    pairs.sort()
    return total, pairs


def compute_span_f1(pred_spans: Sequence[Span], certified_spans: Sequence[Sequence[Span]]) -> Dict[str, float]:
    k, m = len(certified_spans), len(pred_spans)
    if k == 0 or m == 0:
        return {"span_f1": 0.0, "e_recall": 0.0, "e_precision": 0.0}
    w_mat = [
        [max((temporal_iou(pred, gt) for gt in eq_spans), default=0.0) for pred in pred_spans]
        for eq_spans in certified_spans
    ]
    matched_sum, pairs = hungarian_max_weight_matching(w_mat)
    by_slot = {j: w_mat[j][r] for j, r in pairs}
    e_recall = min(by_slot.get(j, 0.0) for j in range(k))
    e_precision = matched_sum / float(m)
    f1 = (2.0 * e_recall * e_precision) / (e_recall + e_precision) if (e_recall + e_precision) > 0 else 0.0
    return {
        "span_f1": round(f1, 6),
        "e_recall": round(e_recall, 6),
        "e_precision": round(e_precision, 6),
    }


def check_visibility(
    pred_spans: Sequence[Span],
    viewed_intervals: Sequence[Span],
    overview_timestamps: Sequence[float],
    tol: float = 0.5,
) -> Dict:
    if not pred_spans:
        return {"vis_ok": 0.0, "vis_ratio": 0.0, "hallucinated_spans": []}
    hallucinated: List[List[float]] = []
    for s, e in pred_spans:
        hit_zoom = any(max(s - tol, vs) <= min(e + tol, ve) for vs, ve in viewed_intervals)
        hit_over = any((s - tol) <= t <= (e + tol) for t in overview_timestamps)
        if not (hit_zoom or hit_over):
            hallucinated.append([s, e])
    vis_ratio = (len(pred_spans) - len(hallucinated)) / float(len(pred_spans))
    return {
        "vis_ok": 1.0 if not hallucinated else 0.0,
        "vis_ratio": round(vis_ratio, 6),
        "hallucinated_spans": hallucinated,
    }


def parse_time_str(val: str) -> float:
    val = str(val).strip().lower().rstrip("s")
    if ":" in val:
        parts = [float(p) for p in val.split(":")]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    return float(val)


def normalize_answer(ans: object, task_type: str) -> Optional[str]:
    """Match the complete JSON value. Never extract the first plausible answer."""
    if task_type == "counting":
        if type(ans) is int:
            return str(ans) if ans >= 0 else None
        if isinstance(ans, str) and re.fullmatch(r"[0-9]+", ans.strip()):
            return ans.strip().lstrip("0") or "0"
        return None
    if task_type == "mcq":
        if isinstance(ans, str) and re.fullmatch(r"[A-Za-z]", ans.strip()):
            return ans.strip().upper()
        return None
    if task_type == "ordering":
        labels = ans.split(",") if isinstance(ans, str) else ans
        if not isinstance(labels, list) or len(labels) < 2:
            return None
        if not all(isinstance(v, str) and re.fullmatch(r"[A-Za-z]", v.strip()) for v in labels):
            return None
        ids = [v.strip().upper() for v in labels]
        return ",".join(ids) if len(set(ids)) == len(ids) else None
    return None


def query_semantic_faithfulness(output_data: Dict, gt: Dict) -> float:
    """Optional Verifier-phase semantic & faithfulness judge hook via host-internal vLLM."""
    endpoint = os.environ.get("VT2_VERIFIER_JUDGE_URL", "").strip()
    if not endpoint:
        # Pure deterministic offline mode: check non-empty grounded captions
        evidence = output_data.get("evidence", [])
        if not evidence:
            return 0.0
        non_empty = sum(1 for item in evidence if len(str(item.get("caption", "")).strip()) >= 8)
        return round(non_empty / float(len(evidence)), 6)

    payload = json.dumps({"output": output_data, "ground_truth": gt}).encode("utf-8")
    req = urllib.request.Request(
        endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return max(0.0, min(1.0, float(body.get("e_sem", 0.0))))
    except Exception:
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Video-Thinker v2 Harbor rollout.")
    parser.add_argument("--workspace", default="/workspace", help="Agent workspace directory.")
    parser.add_argument("--gt", default="/tests/ground_truth.json", help="Hidden ground truth JSON.")
    parser.add_argument("--reward-dir", default="/logs/verifier", help="Harbor verifier log directory.")
    args = parser.parse_args()

    ws = Path(args.workspace)
    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    out_file = ws / "output.json"

    metrics: Dict = {
        "reward": 0.0,
        "answer_acc": 0.0,
        "format_ok": 0.0,
        "span_f1": 0.0,
        "e_recall": 0.0,
        "e_precision": 0.0,
        "vis_ok": 0.0,
        "vis_ratio": 0.0,
        "e_sem": 0.0,
        "e_combined": 0.0,
        "zoom_calls": 0,
        "hallucinated_spans": [],
    }

    if out_file.exists():
        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
            evidence_items = data.get("evidence", [])
            task_type = gt.get("task_type", "mcq")
            pred_answer = normalize_answer(data.get("answer"), task_type)
            expected = normalize_answer(gt["answer"], task_type)
            if expected is None:
                raise ValueError("Invalid ground truth for " + task_type)
            if task_type == "ordering" and pred_answer is not None:
                if set(pred_answer.split(",")) != set(expected.split(",")):
                    pred_answer = None
            if task_type == "mcq" and gt.get("option_labels") and pred_answer not in gt["option_labels"]:
                pred_answer = None
            if isinstance(evidence_items, list) and pred_answer is not None and len(evidence_items) > 0:
                pred_spans: List[Span] = []
                valid_items = True
                for item in evidence_items:
                    if "start" in item and "end" in item:
                        s, e = parse_time_str(item["start"]), parse_time_str(item["end"])
                    elif "time" in item and "-" in str(item["time"]):
                        raw_s, raw_e = str(item["time"]).split("-", 1)
                        s, e = parse_time_str(raw_s), parse_time_str(raw_e)
                    else:
                        valid_items = False
                        break
                    if e <= s:
                        valid_items = False
                        break
                    pred_spans.append((s, e))

                if valid_items:
                    metrics["format_ok"] = 1.0
                    acc = float(pred_answer == expected)
                    metrics["answer_acc"] = acc

                    cert_spans = [
                        [(float(iv[0]), float(iv[1])) for iv in slot_intervals]
                        for slot_intervals in gt["certified_evidence_spans"].values()
                    ]
                    sf1 = compute_span_f1(pred_spans, cert_spans)
                    metrics.update(sf1)

                    # Read Observability Contract logs (overview manifest + .viewed_log.json)
                    overview_ts: List[float] = []
                    overview_manifest = ws / "overview" / "manifest.json"
                    if overview_manifest.exists():
                        om = json.loads(overview_manifest.read_text(encoding="utf-8"))
                        overview_ts = [float(t) for t in om.get("frame_timestamps_sec", [])]

                    viewed_intervals: List[Span] = []
                    audit_log = ws / ".viewed_log.json"
                    if audit_log.exists():
                        logs = json.loads(audit_log.read_text(encoding="utf-8"))
                        metrics["zoom_calls"] = len(logs)
                        for rec in logs:
                            iv = rec.get("interval")
                            if isinstance(iv, list) and len(iv) == 2:
                                viewed_intervals.append((float(iv[0]), float(iv[1])))

                    vis = check_visibility(pred_spans, viewed_intervals, overview_ts)
                    metrics["vis_ok"] = vis["vis_ok"]
                    metrics["vis_ratio"] = vis["vis_ratio"]
                    metrics["hallucinated_spans"] = vis["hallucinated_spans"]

                    e_sem = query_semantic_faithfulness(data, gt)
                    metrics["e_sem"] = e_sem
                    e_combined = round(metrics["span_f1"] * metrics["vis_ok"] * e_sem, 6)
                    metrics["e_combined"] = e_combined

                    # Harbor scalar reward.txt uses primary task accuracy (for standard evals);
                    # outer Lexicographic RL trainer consumes answer_acc + e_combined from reward.json.
                    metrics["reward"] = acc
        except Exception as exc:
            metrics["error"] = str(exc)

    reward_dir = Path(args.reward_dir)
    reward_dir.mkdir(parents=True, exist_ok=True)
    (reward_dir / "reward.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reward_dir / "reward.txt").write_text(f"{metrics['reward']}\\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
'''


def _make_executable(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def export_harbor_task(task_spec: Dict, dataset_root: Path, zoom_clip_src: Path) -> Path:
    """Export one certified Video-Thinker v2 task dict into Harbor Task directory format."""
    task_type = task_spec.get("task_type", "mcq")
    if task_type not in ANSWER_INSTRUCTIONS:
        raise ValueError(f"Unsupported task type: {task_type}")
    options = task_spec.get("options") or {}
    video_arg = shlex.quote(task_spec["video_uri"])
    dataset_root.mkdir(parents=True, exist_ok=True)
    dataset_toml = dataset_root / "dataset.toml"
    if not dataset_toml.exists():
        dataset_toml.write_text(DATASET_TOML_TEMPLATE, encoding="utf-8")

    task_id = task_spec["task_id"]
    task_dir = dataset_root / "tasks" / task_id
    env_dir = task_dir / "environment"
    ws_dir = env_dir / "workspace"
    overview_dir = ws_dir / "overview"
    tools_dir = ws_dir / "tools"
    sol_dir = task_dir / "solution"
    tests_dir = task_dir / "tests"

    for d in (overview_dir, tools_dir, sol_dir, tests_dir):
        d.mkdir(parents=True, exist_ok=True)

    duration = float(task_spec["duration_sec"])
    num_overview = int(task_spec.get("num_overview_frames", 16))
    # Uniform sparse timestamps for initial overview frames
    if num_overview > 1:
        overview_ts = [round(i * duration / (num_overview - 1), 2) for i in range(num_overview)]
    else:
        overview_ts = [round(duration / 2.0, 2)] if num_overview else []

    # 1. task.toml
    tags = task_spec.get("capability_tags", ["temporal_reasoning"])
    tags_toml = ", ".join(f'"{t}"' for t in tags)
    k_hops = len(task_spec["certified_evidence_spans"])
    task_toml = f"""version = "1.0"

[metadata]
task_id = "{task_id}"
video_id = {json.dumps(task_spec["video_id"], ensure_ascii=False)}
task_type = "{task_type}"
num_required_slots = {k_hops}
difficulty_route = "{task_spec.get('route', 'unrouted')}"
review_status = "{task_spec.get('status', 'unspecified')}"
tags = [{tags_toml}]

[verifier]
timeout_sec = 120.0

[agent]
timeout_sec = 300.0

[environment]
build_timeout_sec = 60.0
cpus = 2
memory_mb = 4096
storage_mb = 4096
"""
    (task_dir / "task.toml").write_text(task_toml, encoding="utf-8")

    # 2. instruction.md (strictly NO graph/ground-truth leakage!)
    options_block = ""
    if options and task_type != "counting":
        title = "Events to Order" if task_type == "ordering" else "Candidate Options"
        # Display in label order even if the generator inserted events chronologically.
        opts = "\n".join(f"- **{k}**. {options[k]}" for k in sorted(options))
        options_block = f"\n### {title}\n{opts}\n"

    instruction_md = f"""# Video Reasoning Task: `{task_id}`

## Video Context
- Source video path (read-only): `{task_spec['video_uri']}`
- Total duration: `{duration:.1f}` seconds
- Initial sparse overview frames (`{num_overview}` frames) manifest: `/workspace/overview/manifest.json`

## Question
{task_spec['question']}
{options_block}
## Observability Contract & Tools
1. Start by inspecting the sparse overview frames in `/workspace/overview/`.
2. **Never fabricate `<time>` intervals or visual descriptions for moments you did not visually observe.**
3. Whenever a needed detail falls in the gap between overview frames or appears blurry, invoke the audited clip inspector to inspect high-FPS frames:
   ```bash
   python3 /workspace/tools/zoom_clip.py \\
     --video {video_arg} \\
     --start <start_sec> --end <end_sec> --fps 2.0
   ```
   Every call logs your inspected interval to `/workspace/.viewed_log.json` and returns extracted frame paths.

## Required Output (`/workspace/output.json`)
Write one JSON object to `/workspace/output.json` with these fields.

- `evidence` must be a non-empty array of objects with numeric `start` and `end` in seconds and a factual `caption` string. Cite only the necessary observed spans.
- `reasoning` must be a short string explaining how the cited evidence supports your answer.
- `answer` must match the {task_type} format. {ANSWER_INSTRUCTIONS[task_type]}
"""
    (task_dir / "instruction.md").write_text(instruction_md, encoding="utf-8")

    # 3. environment/Dockerfile + workspace assets
    env_dockerfile = """FROM vt2-runtime:latest
COPY workspace/ /workspace/
RUN chmod +x /workspace/tools/zoom_clip.py
WORKDIR /workspace
"""
    (env_dir / "Dockerfile").write_text(env_dockerfile, encoding="utf-8")

    overview_manifest = {
        "video_id": task_spec["video_id"],
        "video_uri": task_spec["video_uri"],
        "duration_sec": duration,
        "num_frames": num_overview,
        "frame_timestamps_sec": overview_ts,
        "note": "Initial sparse overview timestamps; use zoom_clip.py to inspect unseen gaps.",
    }
    (overview_dir / "manifest.json").write_text(
        json.dumps(overview_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    shutil.copy2(zoom_clip_src, tools_dir / "zoom_clip.py")
    _make_executable(tools_dir / "zoom_clip.py")

    # 4. solution/solve.sh (Oracle solution: calls zoom_clip.py on certified spans + writes output.json)
    oracle = task_spec["oracle_solution"]
    zoom_cmds: List[str] = []
    for ev in oracle["evidence"]:
        zoom_cmds.append(
            f'python3 "$WS_DIR/tools/zoom_clip.py" '
            f'--video {video_arg} '
            f'--start {float(ev["start"])} --end {float(ev["end"])} --fps 2.0 '
            f'--out-dir "$WS_DIR/clips" --audit-log "$WS_DIR/.viewed_log.json" $DRY_RUN_FLAG >/dev/null'
        )
    zoom_block = "\n".join(zoom_cmds)
    oracle_json_str = json.dumps(oracle, indent=2, ensure_ascii=False)
    solve_sh = f"""#!/usr/bin/env bash
set -euo pipefail

WS_DIR="${{VT2_WORKSPACE:-/workspace}}"
DRY_RUN_FLAG=""
if [[ "${{VT2_DRY_RUN:-0}}" == "1" ]]; then DRY_RUN_FLAG="--dry-run"; fi

{zoom_block}

cat <<'EOF' > "$WS_DIR/output.json"
{oracle_json_str}
EOF
echo "[solve.sh] Oracle solution written to $WS_DIR/output.json"
"""
    solve_path = sol_dir / "solve.sh"
    solve_path.write_text(solve_sh, encoding="utf-8")
    _make_executable(solve_path)

    # 5. tests/ground_truth.json + tests/verify.py + tests/test.sh
    gt_payload = {
        "task_id": task_id,
        "video_id": task_spec["video_id"],
        "task_type": task_type,
        "answer": task_spec["answer"],
        "certified_evidence_spans": task_spec["certified_evidence_spans"],
        "evidence_captions": task_spec.get("evidence_captions", {}),
        "causal_audit": task_spec.get("causal_audit", {}),
    }
    if task_type == "mcq":
        gt_payload["option_labels"] = sorted(k.upper() for k in options)
    (tests_dir / "ground_truth.json").write_text(
        json.dumps(gt_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    verify_path = tests_dir / "verify.py"
    verify_path.write_text(VERIFY_PY_CONTENT, encoding="utf-8")
    _make_executable(verify_path)

    test_sh = """#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="${VT2_WORKSPACE:-/workspace}"
REWARD_DIR="${VT2_REWARD_DIR:-/logs/verifier}"

python3 "$SCRIPT_DIR/verify.py" \\
  --workspace "$WS_DIR" \\
  --gt "$SCRIPT_DIR/ground_truth.json" \\
  --reward-dir "$REWARD_DIR"
"""
    test_sh_path = tests_dir / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    _make_executable(test_sh_path)

    return task_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a certified Video-Thinker v2 task to Harbor format.")
    parser.add_argument("--task-json", required=True, help="Input certified task JSON path.")
    parser.add_argument("--dataset-root", required=True, help="Output Harbor dataset root directory.")
    args = parser.parse_args()

    task_spec = json.loads(Path(args.task_json).read_text(encoding="utf-8"))
    zoom_clip_src = Path(__file__).resolve().parent / "zoom_clip.py"
    out_dir = export_harbor_task(task_spec, Path(args.dataset_root), zoom_clip_src)
    print(json.dumps({"status": "exported", "harbor_task_dir": str(out_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
