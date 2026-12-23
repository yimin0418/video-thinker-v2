"""Stress-test every first-round success with new label positions and new sampling seeds."""

from __future__ import annotations

from runtime.evaluation.checked_audit import checked_audit
from runtime.models.model_calls import ModelCalls, digest
from runtime.reasoning.changes import render_order


def rotate(task, seed):
    """Rebuild the question from its label map, never by replacing letters in a string."""
    relation = task["relation"]
    if task["task_type"] != "ordering" or relation["style"] not in (
        "visual_changes",
        "visual_triple",
        "paired_views",
    ):
        raise ValueError("Only localized ordering questions support label rotation")
    letters = "ABC" if relation["style"] == "visual_triple" else "ABCD"
    answer = task["answer"].split(",")
    slots = task["slot_ids"]
    if (
        sorted(answer) != list(letters)
        or set(relation["label_slots"]) != set(letters)
        or set(relation["label_values"]) != set(letters)
        or len(set(slots)) != 2
        or len(slots) != 2
        or render_order(relation) != task["question"]
    ):
        raise ValueError("Inconsistent label assignment")
    sequence = [relation["label_slots"][v] for v in answer]
    if (
        list(dict.fromkeys(sequence)) != slots
        or sequence.count(slots[0]) > 2
        or sequence.count(slots[1]) > 2
        or sequence != sorted(sequence, key=slots.index)
    ):
        raise ValueError("Inconsistent evidence owners")
    swap = dict(zip(letters, letters[1:] + letters[0]))
    values = {swap[k]: v for k, v in relation["label_values"].items()}
    owners = {swap[k]: v for k, v in relation["label_slots"].items()}
    question = render_order(dict(relation, label_slots=owners, label_values=values))
    if task["question"] == question:
        raise ValueError("Label rotation did not change the task")
    return dict(
        task_id="confirm_" + digest([task["task_id"], question, seed])[:20],
        family=task["family"],
        task_type="ordering",
        question=question,
        options={},
        answer=",".join(swap[a] for a in answer),
        slot_ids=task["slot_ids"],
        relation=dict(relation, label_slots=owners, label_values=values),
        certified_evidence_spans=task["certified_evidence_spans"],
    )


def confirm(task, frames, client):
    """Retain the full first audit. Reject failed confirmations, never retry with new wording."""
    if task["causal_audit"].get("passed") is not True:
        raise ValueError("Confirmation requires an initial pass")
    cfg = client.config
    seed = 1701 if cfg["seed"] != 1701 else 1702
    trials = max(8, 2 * cfg["audit"]["trials"])
    settings = dict(cfg, seed=seed, audit=dict(cfg["audit"], trials=trials))
    other = ModelCalls(
        client.directory.parent / "confirmation" / task["task_id"] / "calls",
        client.backend,
        settings,
        client.replay,
    )
    rotated = rotate(task, seed)
    try:
        audit = checked_audit(rotated, frames, other, dict(settings["audit"], seed=seed))
    finally:
        client.requests += other.requests
        client.hits += other.hits
    return dict(
        task_id=rotated["task_id"],
        seed=seed,
        trials=trials,
        question=rotated["question"],
        answer=rotated["answer"],
        relation=rotated["relation"],
        audit=audit,
    )
