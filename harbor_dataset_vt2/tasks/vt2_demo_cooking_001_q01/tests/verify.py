#!/usr/bin/env python3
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
from typing import Dict, List, Sequence, Tuple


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


def normalize_answer(ans: str, task_type: str) -> str:
    s = str(ans).strip()
    if task_type == "mcq":
        m = re.search(r"\b([A-F])\b", s.upper())
        return m.group(1) if m else s.upper()
    if task_type == "counting":
        m = re.search(r"-?\d+", s)
        return m.group(0) if m else s
    return re.sub(r"\s+", " ", s).lower()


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
            pred_answer = data.get("answer")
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
                    task_type = gt.get("task_type", "mcq")
                    acc = 1.0 if normalize_answer(pred_answer, task_type) == normalize_answer(gt["answer"], task_type) else 0.0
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
    (reward_dir / "reward.txt").write_text(f"{metrics['reward']}\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
