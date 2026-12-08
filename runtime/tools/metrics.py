#!/usr/bin/env python3
"""Video-Thinker v2 core verification & RL metrics (pure Python 3.9+ stdlib).

Implements:
1. Temporal IoU (tIoU)
2. Exact Hungarian maximum-weight bipartite matching (pure Python O(n^3))
3. Anti-spamming Span-F1 grounding score (defeats Reviewer 9M7H Q2 span-spamming)
4. Observability / Visibility Contract verifier against .viewed_log.json (fixes ESZK Q3)
5. Lexicographic dual-objective advantage redistribution (fixes ESZK W2)
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


Span = Tuple[float, float]


def temporal_iou(a: Span, b: Span) -> float:
    """Compute 1D temporal Intersection-over-Union in [0, 1]."""
    sa, ea = float(a[0]), float(a[1])
    sb, eb = float(b[0]), float(b[1])
    if ea <= sa or eb <= sb:
        return 0.0
    inter = max(0.0, min(ea, eb) - max(sa, sb))
    union = max(ea, eb) - min(sa, sb)
    return inter / union if union > 0.0 else 0.0


def hungarian_max_weight_matching(weight_matrix: Sequence[Sequence[float]]) -> Tuple[float, List[Tuple[int, int]]]:
    """Exact maximum-weight 1-to-1 bipartite matching via Kuhn-Munkres (Hungarian) algorithm.

    Supports arbitrary rectangular rows x cols non-negative matrices.
    Returns (total_weight, list of (row_idx, col_idx) pairs within original bounds).
    """
    rows = len(weight_matrix)
    cols = len(weight_matrix[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        return 0.0, []

    n = max(rows, cols)
    max_val = max(max(row) for row in weight_matrix)
    # Convert maximization to minimization on square n x n cost matrix (1-indexed)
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

    assignment: List[Tuple[int, int]] = []
    total = 0.0
    for j in range(1, n + 1):
        i = p[j]
        if 1 <= i <= rows and 1 <= j <= cols:
            w = float(weight_matrix[i - 1][j - 1])
            assignment.append((i - 1, j - 1))
            total += w
    assignment.sort()
    return total, assignment


def compute_legacy_v1_score(
    pred_spans: Sequence[Span],
    certified_evidence_spans: Sequence[Sequence[Span]],
) -> float:
    """Video-Thinker v1 Eq. (6): min_j max_{I in I(s_j)} max_{c in C} tIoU(c, I).

    Retained for side-by-side ablation (vulnerable to span-spamming!).
    """
    if not pred_spans or not certified_evidence_spans:
        return 0.0
    slot_scores: List[float] = []
    for eq_spans in certified_evidence_spans:
        best = 0.0
        for gt in eq_spans:
            for pred in pred_spans:
                best = max(best, temporal_iou(pred, gt))
        slot_scores.append(best)
    return min(slot_scores)


def compute_span_f1(
    pred_spans: Sequence[Span],
    certified_evidence_spans: Sequence[Sequence[Span]],
) -> Dict[str, float]:
    """Video-Thinker v2 anti-spamming grounding score via 1-to-1 Hungarian matching.

    - Recall (e_recall): min_j w*_j over optimal 1-to-1 slot assignments (conjunction:
      omitting any required evidence slot collapses recall and Span-F1 to 0).
    - Precision (e_precision): (sum of matched slot scores) / |C|, strictly penalizing
      extra sliding-window or duplicate spans.
    - Span-F1: harmonic mean of e_recall and e_precision.
    """
    k = len(certified_evidence_spans)
    m = len(pred_spans)
    if k == 0 or m == 0:
        return {
            "span_f1": 0.0,
            "e_recall": 0.0,
            "e_precision": 0.0,
            "legacy_v1_score": 0.0,
            "num_pred_spans": float(m),
            "num_required_slots": float(k),
        }

    # Build k x m weight matrix where W[j][r] = max_{I in I(s_j)} tIoU(pred_r, I)
    weight_matrix: List[List[float]] = []
    for eq_spans in certified_evidence_spans:
        row = [max((temporal_iou(pred, gt) for gt in eq_spans), default=0.0) for pred in pred_spans]
        weight_matrix.append(row)

    matched_sum, pairs = hungarian_max_weight_matching(weight_matrix)
    matched_by_slot: Dict[int, float] = {j: weight_matrix[j][r] for j, r in pairs}

    # Every required slot must be matched; missing slot -> score 0.0
    slot_scores = [matched_by_slot.get(j, 0.0) for j in range(k)]
    e_recall = min(slot_scores)
    e_precision = matched_sum / float(m)
    span_f1 = (
        (2.0 * e_recall * e_precision) / (e_recall + e_precision)
        if (e_recall + e_precision) > 0.0
        else 0.0
    )

    return {
        "span_f1": round(span_f1, 6),
        "e_recall": round(e_recall, 6),
        "e_precision": round(e_precision, 6),
        "legacy_v1_score": round(compute_legacy_v1_score(pred_spans, certified_evidence_spans), 6),
        "num_pred_spans": float(m),
        "num_required_slots": float(k),
    }


def check_visibility_contract(
    pred_spans: Sequence[Span],
    viewed_intervals: Sequence[Span],
    overview_timestamps: Sequence[float],
    tolerance_sec: float = 0.5,
) -> Dict:
    """Enforce the Observability Contract against audited viewing history.

    A predicted <time> interval [s, e] is visibility-supported iff EITHER:
    - It overlaps an explicitly inspected high-res clip interval in .viewed_log.json, OR
    - At least one supplied initial overview frame timestamp falls in [s - tol, e + tol].
    """
    if not pred_spans:
        return {
            "vis_ok": 0.0,
            "vis_ratio": 0.0,
            "supported_spans": [],
            "hallucinated_spans": [],
        }

    supported: List[List[float]] = []
    hallucinated: List[List[float]] = []

    for s, e in pred_spans:
        s_f, e_f = float(s), float(e)
        hit_zoom = any(
            max(s_f - tolerance_sec, float(vs)) <= min(e_f + tolerance_sec, float(ve))
            for vs, ve in viewed_intervals
        )
        hit_overview = any(
            (s_f - tolerance_sec) <= float(t) <= (e_f + tolerance_sec)
            for t in overview_timestamps
        )
        if hit_zoom or hit_overview:
            supported.append([s_f, e_f])
        else:
            hallucinated.append([s_f, e_f])

    ratio = len(supported) / float(len(pred_spans))
    return {
        "vis_ok": 1.0 if len(hallucinated) == 0 else 0.0,
        "vis_ratio": round(ratio, 6),
        "supported_spans": supported,
        "hallucinated_spans": hallucinated,
    }


def compute_lexicographic_advantage(
    answer_accs: Sequence[float],
    evidence_scores: Sequence[float],
    lam: float = 0.25,
    all_correct_scale: float = 0.5,
    eps: float = 1e-8,
) -> Dict:
    """Lexicographic dual-objective advantage redistribution across a GRPO group of size G.

    Guarantees:
    1. Theoretical sign-preservation safety bound: lam < 1 / sqrt(G - 1).
    2. Mixed-correctness group: A_i = z(a_i) + lam * (e_i - e_bar), strictly preserving
       A_i > 0 for every correct rollout and A_i < 0 for every incorrect rollout.
    3. All-incorrect group: strictly mutes process term (A_i = 0.0) so hallucinated
       wrong answers never receive positive credit.
    4. All-correct group: non-negative tie-breaker A_i = all_correct_scale * lam * max(0, e_i - e_bar)
       so factually correct answers are never negatively penalized (fixes ESZK W2).
    """
    g = len(answer_accs)
    if g != len(evidence_scores) or g < 2:
        raise ValueError("Require matching group sequences of size G >= 2.")

    lam_bound = 1.0 / math.sqrt(g - 1)
    if lam >= lam_bound:
        raise ValueError(
            f"Safety bound violated: lam={lam} must be strictly < 1/sqrt(G-1)={lam_bound:.4f}"
        )

    a = [float(x) for x in answer_accs]
    e = [float(x) for x in evidence_scores]
    mean_e = sum(e) / g

    num_correct = sum(1 for x in a if x >= 0.5)
    if num_correct == 0:
        return {
            "regime": "all_incorrect_muted",
            "lambda_bound": round(lam_bound, 6),
            "advantages": [0.0] * g,
        }

    if num_correct == g:
        advs = [round(all_correct_scale * lam * max(0.0, ei - mean_e), 6) for ei in e]
        return {
            "regime": "all_correct_nonneg_tiebreaker",
            "lambda_bound": round(lam_bound, 6),
            "advantages": advs,
        }

    mean_a = sum(a) / g
    var_a = sum((x - mean_a) ** 2 for x in a) / g
    std_a = math.sqrt(var_a) + eps
    advs = [round(((ai - mean_a) / std_a) + lam * (ei - mean_e), 6) for ai, ei in zip(a, e)]
    return {
        "regime": "mixed_sign_preserved",
        "lambda_bound": round(lam_bound, 6),
        "advantages": advs,
    }
