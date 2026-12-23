"""Paired visual evidence and shortcut checks on sampled frames."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from prompts import prompt_path
from runtime.evaluation.options import balanced_option_permutations
from runtime.export.harbor_exporter import ANSWER_INSTRUCTIONS

PROMPT = prompt_path("audit")
AUDIT_DEFAULTS = {
    "trials": 4, "seed": 42, "min_full_acc": 0.75, "min_evidence_acc": 0.75,
    "max_text_acc": 0.25, "max_single_acc": 0.50, "min_slot_drop": 0.25,
    "min_shuffle_drop": 0.25,
}


def _answer(value, kind):
    if kind == "counting":
        if type(value) is int and value >= 0:
            return value
        if isinstance(value, str) and re.fullmatch("[0-9]+", value.strip()):
            return int(value)
    if kind == "mcq" and isinstance(value, str) and re.fullmatch("[A-Da-d]", value.strip()):
        return value.strip().upper()
    if kind == "ordering":
        parts = value.split(",") if isinstance(value, str) else value
        if isinstance(parts, list) and len(parts) >= 2 and all(
            isinstance(p, str) and re.fullmatch("[A-Za-z]", p.strip()) for p in parts
        ):
            labels = [p.strip().upper() for p in parts]
            if len(set(labels)) == len(labels):
                return ",".join(labels)
    raise ValueError(f"Invalid {kind} answer")


def _slot_indices(spans, frames):
    if not spans or len(spans) < 2:
        raise ValueError("missing_evidence_slots")
    if not frames or any(not p.is_file() or not p.stat().st_size for _, p in frames):
        raise ValueError("missing_frames")
    slots, used = {}, set()
    for sid, intervals in spans.items():
        indices = [i for i, (t, _) in enumerate(frames) if any(a <= t < b for a, b in intervals)]
        if not indices:
            raise ValueError(f"missing_slot_frames:{sid}")
        if used.intersection(indices):
            raise ValueError(f"shared_slot_frames:{sid}")
        used.update(indices)
        slots[sid] = indices
    return slots


def audit_candidate(task: dict, frames: list[tuple[float, Path]], ask, config: dict) -> dict:
    """Compare each view to the same full-sample trials, without routing for training."""
    cfg = {**AUDIT_DEFAULTS, **config}
    n = cfg["trials"]
    kind, tid = task["task_type"], task["task_id"]
    if type(n) is not int or n <= 0 or (kind == "mcq" and n % 4):
        raise ValueError("trials must be positive and a multiple of four for MCQ")
    for key in AUDIT_DEFAULTS.keys() - {"trials", "seed"}:
        if not 0 <= cfg[key] <= 1:
            raise ValueError(f"{key} must lie in [0, 1]")
    try:
        slots = _slot_indices(task.get("certified_evidence_spans"), frames)
    except ValueError as exc:
        return {"passed": False, "failures": [str(exc)], "conditions": {}}

    answer = _answer(task["answer"], kind)
    options = task.get("options") or {}
    if kind == "mcq":
        if set(options) != set("ABCD") or len(set(options.values())) != 4:
            raise ValueError("MCQ requires distinct options A through D")
        trials = balanced_option_permutations(options, answer, n, cfg["seed"])
    else:
        trials = [(options, answer)] * n
    prefix = PROMPT.read_text(encoding="utf-8").strip() + " " + ANSWER_INSTRUCTIONS[kind]
    prompts = [
        prefix + "\n\n" + json.dumps({"question": task["question"], "options": opts}, ensure_ascii=False)
        for opts, _ in trials
    ]

    def validate(result):
        if not isinstance(result, dict) or set(result) != {"answer"}:
            raise ValueError("Expected one answer field")
        pred = _answer(result["answer"], kind)
        if kind == "ordering" and set(pred.split(",")) != set(answer.split(",")):
            raise ValueError("Use every event label exactly once")

    indices = list(range(len(frames)))
    evidence = sorted(i for group in slots.values() for i in group)
    reps = sorted(group[len(group) // 2] for group in slots.values())
    conditions = {}

    def evaluate(name, view):
        rows = []
        for i, (_, expected) in enumerate(trials):
            order = list(view)
            if name == "shuffled":
                random.Random(f"{cfg['seed']}:{tid}:{i}").shuffle(order)
                # A random permutation may preserve the order of all the event representatives.
                if [idx for idx in order if idx in reps] == reps:
                    order.reverse()
            key = f"audit_{tid}_{name}_{i}"
            response = ask(key, prompts[i], [frames[j][1] for j in order], validate)
            pred = _answer(response["answer"], kind)
            rows.append({"key": key, "frame_indices": order, "prediction": pred, "expected": expected})
        hits = sum(row["prediction"] == row["expected"] for row in rows)
        conditions[name] = {"hits": hits, "trials": rows, "accuracy": hits / n}
        return hits / n

    full = evaluate("full", indices)
    sufficient = evaluate("evidence", evidence)
    text = evaluate("text", [])
    single = max(evaluate(f"single_{i}", [i]) for i in reps)
    shuffled = evaluate("shuffled", indices)
    omitted = {
        sid: evaluate(f"without_{sid}", [i for i in indices if i not in group])
        for sid, group in slots.items()
    }
    drops = {sid: full - score for sid, score in omitted.items()}
    temporal = kind == "ordering" or task.get("family") in {
        "state_change", "object_tracking", "attempt_comparison", "temporal_order",
    } or task.get("is_temporal_order_task", False)

    # For counts and permutations, screen relative to the full view, not four-way chance.
    text_limit = cfg["max_text_acc"] if kind == "mcq" else full - cfg["min_slot_drop"]
    single_limit = cfg["max_single_acc"] if kind == "mcq" else full - cfg["min_slot_drop"]
    failures = []
    if full < cfg["min_full_acc"]:
        failures.append("low_full_accuracy")
    if sufficient < cfg["min_evidence_acc"]:
        failures.append("insufficient_evidence")
    if text > text_limit:
        failures.append("text_shortcut")
    if single > single_limit:
        failures.append("single_frame_shortcut")
    if temporal and full - shuffled < cfg["min_shuffle_drop"]:
        failures.append("order_shortcut")
    failures.extend(f"unnecessary_slot:{sid}" for sid, drop in drops.items() if drop < cfg["min_slot_drop"])
    return {
        "passed": not failures, "failures": failures, "conditions": conditions, "trials": n,
        "full_acc": full, "evidence_acc": sufficient, "text_only_acc": text,
        "single_frame_acc": single, "shuffled_frame_acc": shuffled,
        "leave_one_slot_out_acc": omitted, "slot_drops": drops,
        "shuffle_drop": full - shuffled, "shuffle_required": temporal,
        "frame_times_sec": [t for t, _ in frames], "slot_indices": slots,
    }
