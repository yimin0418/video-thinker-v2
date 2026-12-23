"""Model decisions over public events and drafts. The context owns generation and review."""
from __future__ import annotations

from functools import partial

from runtime.tools.extraction import _prompt


def _target(result, key, available):
    if (set(result) != {"action", key} or not isinstance(result[key], str)
            or result[key] not in available):
        raise ValueError(f"Expected exactly action and an available {key}")


def _validate(state, result):
    """Only accept actions on the objects exposed in this decision."""
    if not isinstance(result, dict):
        raise ValueError("Expected one JSON action object")
    action = result.get("action")
    if action == "inspect":
        available = {e["id"] for e in state["events"]} - {e["id"] for e in state["inspections"]}
        _target(result, "event_id", available)
    elif state["mode"] == "hybrid":
        ids = result.get("ids")
        available = {c["id"] for c in state["candidates"]}
        if (action != "select" or set(result) != {"action", "ids"} or not isinstance(ids, list)
                or not all(isinstance(i, str) and i in available for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Expected select with a list of distinct candidate IDs")
    elif action == "generate":
        _target(result, "family", state["remaining_families"])
    elif action == "submit":
        _target(result, "id", {c["id"] for c in state["candidates"]})
    elif result != {"action": "finish"}:
        raise ValueError("Expected generate, inspect, submit or finish")


def _preview(caption):
    return caption if len(caption) <= 320 else caption[:319] + "…"


class _Controller:
    def __init__(self, ctx, mode):
        self.ctx = ctx
        self.mode = mode
        self.events = [
            dict(id=e["id"], start=e["start"], end=e["end"], caption=_preview(e["caption"]))
            for e in ctx.events
        ]
        self.inspections = []
        self.frames = []

    def inspect(self, event_id):
        detail, self.frames = self.ctx.inspect(event_id)
        self.inspections.append(dict(
            id=event_id, caption=detail["caption"], intervals=detail["intervals"],
            timestamps_sec=detail["timestamps_sec"], frame_count=len(self.frames),
        ))

    def decide(self, steps_left, candidates, **extra):
        fields = ("id", "family", "task_type", "question", "options", "slot_ids")
        state = dict(
            mode=self.mode, steps_left=steps_left, events=self.events,
            inspections=self.inspections, candidates=[{k: c[k] for k in fields} for c in candidates],
            **extra,
        )
        prompt = _prompt(self.mode + "_control", state)
        result = self.ctx.decide(prompt, self.frames, partial(_validate, state))
        # Keep the textual record, but pay for each inspected image only on the next decision.
        self.frames = []
        return result


def hybrid(ctx):
    """Commit one ordered selection before any review results exist."""
    candidates = ctx.generate()
    if not candidates:
        ctx.stop("no_candidates")
        return
    controller = _Controller(ctx, "hybrid")
    for steps_left in range(ctx.max_steps, 0, -1):
        decision = controller.decide(steps_left, candidates)
        if decision["action"] == "inspect":
            controller.inspect(decision["event_id"])
            continue
        for candidate_id in decision["ids"]:
            ctx.submit(candidate_id)
        ctx.stop("selected")
        return
    ctx.stop("step_limit")


def agent(ctx):
    """Choose generation and submissions incrementally, with feedback after each review."""
    controller = _Controller(ctx, "agent")
    remaining = list(ctx.families)
    pending = {}
    feedback = []
    for steps_left in range(ctx.max_steps, 0, -1):
        decision = controller.decide(
            steps_left, pending.values(), remaining_families=remaining, feedback=feedback,
        )
        action = decision["action"]
        if action == "finish":
            ctx.stop("finished")
            return
        if action == "inspect":
            controller.inspect(decision["event_id"])
        elif action == "generate":
            family = decision["family"]
            remaining.remove(family)
            for candidate in ctx.generate(family):
                pending[candidate["id"]] = candidate
        elif action == "submit":
            candidate_id = decision["id"]
            candidate = pending.pop(candidate_id)
            review = ctx.submit(candidate_id)
            feedback.append(dict(
                id=candidate_id, family=candidate["family"],
                status=review["status"], failures=review["failures"],
            ))
    ctx.stop("step_limit")
