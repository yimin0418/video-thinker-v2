"""Per-video control surface shared by registered modes, separate from the blind solver."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy

from runtime.models.model_calls import digest, read_json, save_json


DEFAULT_AGENT_STEPS = 12
MAX_AGENT_STEPS = 64


def validate_steps(value):
    if type(value) is not int or not 1 <= value <= MAX_AGENT_STEPS:
        raise ValueError(f"agent_steps must be between 1 and {MAX_AGENT_STEPS}")
    return value


class ControlContext:
    """Expose opaque candidate IDs. Only the host can construct, score or export a task."""

    def __init__(self, *, mode, cfg, graph, frames, calls, generate, evaluate):
        self.families = tuple(dict.fromkeys(cfg["families"]))
        self.max_steps = validate_steps(cfg.get("agent_steps", DEFAULT_AGENT_STEPS)) if mode.uses_agent else 0
        self._nodes = {n["id"]: n for n in graph["canonical_nodes"]}
        self._frames = frames
        self._calls = calls
        self._generate = generate
        self._evaluate = evaluate
        self._cap = cfg["max_per_family"]
        self._attempted = set()
        self._pool = {}
        self._submitted = set()
        self._inspected = set()
        self._trace = dict(mode=mode.name, control=mode.control, version=mode.version,
                           max_steps=self.max_steps, decisions=[], actions=[], stop_reason=None)

    @property
    def events(self):
        return [dict(id=k, caption=n["caption"], start=n["bounding_interval"][0],
                     end=n["bounding_interval"][1]) for k, n in self._nodes.items()]

    def _active(self):
        if self._trace["stop_reason"] is not None:
            raise ValueError("Controller already stopped")

    def generate(self, family=None):
        """Run a generator once per family. Expose no answer, rationale or label mapping."""
        self._active()
        families = self.families if family is None else (family,)
        if any(f not in self.families or f in self._attempted for f in families):
            raise ValueError("Unknown or already generated family")
        self._attempted.update(families)
        views, counts = [], Counter()
        for proposal in self._generate(families):
            kind = proposal["family"]
            if kind not in families or counts[kind] >= self._cap:
                continue
            counts[kind] += 1
            cid = f"c{len(self._pool) + 1}"
            self._pool[cid] = proposal
            # For counts, matched slots alone reveal the answer. Show the full coverage.
            slots = proposal.get("coverage_slot_ids", proposal["slot_ids"])
            views.append(dict(id=cid, family=kind, task_type=proposal["task_type"],
                              question=proposal["question"], options=deepcopy(proposal["options"]),
                              slot_ids=sorted(slots)))
        self._trace["actions"].append(dict(action="generate", families=list(families),
                                           candidates={v["id"]: digest(self._pool[v["id"]]) for v in views}))
        return views

    def inspect(self, event_id):
        """Return only previously sampled images in the event's actual (possibly disjoint) intervals."""
        self._active()
        if event_id not in self._nodes or event_id in self._inspected:
            raise ValueError("Unknown or already inspected event")
        self._inspected.add(event_id)
        node = self._nodes[event_id]
        frames = [(t, p) for t, p in self._frames if any(a <= t < b for a, b in node["intervals"])]
        if len(frames) > 3:
            frames = [frames[0], frames[len(frames) // 2], frames[-1]]
        times = [t for t, _ in frames]
        self._trace["actions"].append(dict(action="inspect", event_id=event_id, timestamps_sec=times))
        return (dict(id=event_id, caption=node["caption"], intervals=deepcopy(node["intervals"]),
                     timestamps_sec=times), [p for _, p in frames])

    def submit(self, candidate_id):
        """Submit an immutable proposal through the normal checks, at most once."""
        self._active()
        if candidate_id not in self._pool or candidate_id in self._submitted:
            raise ValueError("Unknown or already submitted candidate")
        self._submitted.add(candidate_id)
        task = self._evaluate(self._pool[candidate_id])
        verdict = task.get("confirmation", {}).get("audit", task["causal_audit"])
        failures = sorted({label.split(":")[0] for label in verdict.get("failures", [])})
        feedback = dict(status=task["status"], failures=failures)
        self._trace["actions"].append(dict(action="submit", id=candidate_id, task_id=task["task_id"], **feedback))
        return feedback

    def decide(self, prompt, frames, validate):
        """One bounded decision, with the same cache, retry and replay protocol as other calls."""
        self._active()
        decisions = self._trace["decisions"]
        if len(decisions) >= self.max_steps:
            raise ValueError("Controller decision budget exhausted")
        key = f"control_{self._trace['mode']}_{len(decisions) + 1}"
        choice = self._calls(key, prompt, frames, validate)
        decisions.append(deepcopy(choice))
        return choice

    def stop(self, reason):
        self._active()
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Missing stop reason")
        self._trace["stop_reason"] = reason

    def finalize(self, path, *, failed=False):
        if failed:
            self._trace["stop_reason"] = "error"
        elif self._trace["stop_reason"] is None:
            raise ValueError("Controller returned without stop()")
        if self._calls.replay:
            if path is not None and not failed and read_json(path) != self._trace:
                raise ValueError("Control trace differs on replay")
        else:
            save_json(path, self._trace)
        return dict(attempted_families=sorted(self._attempted),
                    generated=len(self._pool), submitted=len(self._submitted),
                    agent_steps=len(self._trace["decisions"]), stop_reason=self._trace["stop_reason"])
