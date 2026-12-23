"""Deterministic candidate proposals from observations bound to raw video segments.

An observation names a stable subject, an attribute (action, state, location
or attempt), a visible value and optionally an aspect (e.g. the task being
attempted). Only exhaustive event annotations may mark attempts complete.
These are hypotheses for visual review, never an independent certification.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from itertools import product
from math import isfinite
from typing import Dict, List, Sequence

from runtime.reasoning.graph_builder import certified_evidence_spans


FAMILIES = (
    "temporal_order", "state_change", "object_tracking",
    "conditional_count", "attempt_comparison",
)
_ATTRIBUTES = {
    "action": {"temporal_order"},
    "state": {"state_change"},
    "location": {"object_tracking"},
    "attempt": {"conditional_count", "attempt_comparison"},
}
_UNKNOWN = {"unknown", "unclear", "n/a", "none", "null", "ambiguous", "unseen"}
_ORDER_HINT = re.compile(r"\b(first|second|third|last|finally|then|next|before|after)\b|\d+:\d+", re.I)
_BINARY_OUTCOMES = (("scored", "missed"), ("succeeded", "failed"), ("success", "failure"),
                    ("hit", "miss"), ("won", "lost"))


def validate_observations(segments: Sequence[Dict], observations: List[Dict]) -> List[Dict]:
    """Validate the extraction boundary and return normalized copies. [] is valid."""
    ids = set()
    for segment in segments:
        sid = segment.get("id") if isinstance(segment, dict) else None
        if not isinstance(sid, str) or not sid.strip() or sid in ids:
            raise ValueError("Each segment must have a unique nonempty string id")
        ids.add(sid)
    if not isinstance(observations, list):
        raise ValueError("observations must be a list")

    result = []
    for i, obs in enumerate(observations):
        if not isinstance(obs, dict):
            raise ValueError(f"observations[{i}] must be an object")
        row = dict(obs)
        sid = row.get("segment_id")
        if not isinstance(sid, str) or sid not in ids:
            raise ValueError(f"observations[{i}] references an unknown segment_id")
        for key in ("subject", "attribute", "aspect", "value"):
            raw = row.get(key, "")
            if not isinstance(raw, str):
                raise ValueError(f"observations[{i}].{key} must be a string")
            value = " ".join(raw.split()).rstrip(".").strip()
            if (key != "aspect" and not value) or value.casefold() in _UNKNOWN:
                raise ValueError(f"observations[{i}].{key} must be concrete")
            row[key] = value
        row["attribute"] = row["attribute"].lower()
        if row["attribute"] not in _ATTRIBUTES:
            raise ValueError(f"observations[{i}] has an unsupported attribute")
        if not isinstance(row.setdefault("complete", False), bool):
            raise ValueError(f"observations[{i}].complete must be boolean")
        result.append(row)
    return result


def _independent(slots, spans, duration):
    """Also reject shared or temporally ambiguous equivalent evidence."""
    end = 0.0
    for slot in slots:
        intervals = spans[slot]
        if not intervals:
            return False
        for start, stop in intervals:
            if not (isfinite(start) and isfinite(stop) and end <= start < stop):
                return False
            if duration > 0 and stop > duration:
                return False
            end = stop
    return True


def _order(subject, actions, slots, rng):
    # Each action must be identifiable exactly once, without verbal ordering hints.
    if len(actions) < 3 or len(set(map(str.casefold, actions))) != len(actions):
        return None
    if any(_ORDER_HINT.search(a) for a in actions):
        return None
    indices = [0, len(actions) // 2, len(actions) - 1]
    labels = list("ABC")
    rng.shuffle(labels)
    displayed = {letter: actions[i] for letter, i in zip(labels, indices)}
    items = " ".join(f"({key}) {displayed[key]}." for key in "ABC")
    return {
        "family": "temporal_order", "task_type": "ordering",
        "question": f"In what order do these actions involving the {subject} occur? "
                    f"{items} Give the three letters in chronological order, separated by commas.",
        "options": {}, "answer": ",".join(labels),
        "slot_ids": [slots[i] for i in indices],
        "rationale": " → ".join(actions[i] for i in indices) + ".",
    }


def _pair(family, question, choices, correct, values, slots, rng):
    # Each value appears twice in each column, even when both answers are equal.
    pairs = list(product(choices, repeat=2))
    rng.shuffle(pairs)
    return {
        "family": family, "task_type": "mcq", "question": question,
        "options": {label: f"{a}, then {b}" for label, (a, b) in zip("ABCD", pairs)},
        "answer": "ABCD"[pairs.index(correct)],
        "slot_ids": slots,
        "rationale": " → ".join(values) + ".",
    }


def _track_by_origin(tracks, rng):
    """Bind an unnamed subject at the start to its destination in a shared scene."""
    # Ambiguous anchors, partial tracks or shared destinations cannot identify
    # four distinct answers. Leave these scenes to the single-subject workflow.
    if len(tracks) < 2:
        return None
    for field in ("subject", "origin", "destination"):
        if len({track[field].casefold() for track in tracks}) != len(tracks):
            return None
    moved = [t for t in tracks if t["origin"].casefold() != t["destination"].casefold()]
    if not moved:
        return None
    target = rng.choice(moved)
    origin, identity, destination = (target[k] for k in ("origin", "subject", "destination"))
    others = [t for t in tracks if t != target]
    if len(tracks) >= 4:
        prompt = f"Where is the subject initially seen {origin} when it is last shown?"
        choices = [destination] + [t["destination"] for t in rng.sample(others, 3)]
        answer = destination
    else:
        prompt = (f"Which subject is initially seen {origin}, and where is that same subject "
                  "when it is last shown?")
        other = rng.choice(others)
        choices = [f"{a} → {b}" for a, b in product((identity, other["subject"]),
                                                     (destination, other["destination"]))]
        answer = f"{identity} → {destination}"
    rng.shuffle(choices)
    slots = target["slots"]
    return {
        "family": "object_tracking", "task_type": "mcq", "question": prompt,
        "options": dict(zip("ABCD", choices)), "answer": "ABCD"[choices.index(answer)],
        "slot_ids": slots,
        "rationale": f"The {identity} is initially {origin} and finally {destination}.",
        "relation": {
            "subject": identity, "attribute": "location", "aspect": target["aspect"],
            "slot_values": dict(zip(slots, (origin, destination))), "scene_tracks": tracks,
        },
    }


def _comparison(subject, attribute, aspect, values, slots, rng):
    if attribute == "state":
        family = "state_change"
        feature = f"{aspect} of the {subject}" if aspect else subject
        prompt = f"How does the {feature} appear in its first and last clear views, respectively?"
        reference = f"the state of the {feature} in its first clear view"
        positions = "the second and last clear views"
    elif attribute == "location":
        family = "object_tracking"
        prompt = f"Where is the {subject} when first and last seen, in that order?"
        reference = f"the location of the {subject} on its first appearance"
        positions = "its second and last appearances"
    else:
        family = "attempt_comparison"
        prompt = f"How do the first and last attempts at the {aspect} by the {subject} turn out, in order?"
        reference = f"the outcome of the first {aspect} attempted by the {subject}"
        positions = "the second and last attempts"

    normalized = [v.casefold() for v in values]
    if attribute != "attempt" and len(set(normalized)) == 1:
        return None
    if len(slots) == 2:
        choices = tuple(values)
        correct = choices
        if normalized[0] == normalized[1]:
            choices = next((p for p in _BINARY_OUTCOMES if normalized[0] in p), None)
            if not choices:
                return None
            correct = tuple(normalized)
        return _pair(family, prompt, choices, correct, values, slots, rng)

    # Use both comparisons to the reference. A -> B -> A is distinguishable
    # from A -> B -> C and the middle observation is necessary in both cases.
    indices = [0, 1, len(slots) - 1]
    prompt = f"Compare {positions} with {reference}. For each comparison, is it the same or different?"
    choices = ("same", "different")
    correct = tuple("same" if normalized[i] == normalized[0] else "different" for i in indices[1:])
    return _pair(family, prompt, choices, correct, [values[i] for i in indices],
                 [slots[i] for i in indices], rng)


def _mine(subject, attribute, aspect, values, slots, complete, rng):
    if attribute == "action":
        question = _order(subject, values, slots, rng)
        if question:
            yield question
        return

    if attribute == "attempt" and not aspect:
        return  # No shared task to compare or count.
    comparison = _comparison(subject, attribute, aspect, values, slots, rng)
    if comparison:
        yield comparison

    normalized = [v.casefold() for v in values]
    if attribute != "attempt" or not complete or len(set(normalized)) < 2:
        return
    # Require both multiple matching events and at least one excluded event.
    targets = sorted(v for v, n in Counter(normalized).items() if n >= 2)
    if targets:
        target = rng.choice(targets)
        matching = [s for s, v in zip(slots, normalized) if v == target]
        outcome = values[normalized.index(target)]
        yield {
            "family": "conditional_count", "task_type": "counting",
            "question": f'How many attempts at the {aspect} by the {subject} have the outcome "{outcome}"? '
                        "Give an integer.",
            "options": {}, "answer": len(matching), "slot_ids": matching,
            "coverage_slot_ids": list(slots),
            "rationale": f'Of {len(slots)} distinct attempts, {len(matching)} have the outcome "{outcome}".',
        }


def build_candidates(graph: Dict, observations: List[Dict], seed: int = 42, *, families=FAMILIES) -> List[Dict]:
    """Join on subject, attribute and aspect, then derive answers in time order."""
    nodes = graph["canonical_nodes"]
    raw_segments = [{"id": raw} for n in nodes for raw in n["member_segments"]]
    try:
        valid = validate_observations(raw_segments, observations)
    except ValueError:
        return []  # Dropping a bad row alone could invent a first/last event or count.
    canonical = {raw: n["id"] for n in nodes for raw in n["member_segments"]}
    starts = {n["id"]: n["bounding_interval"][0] for n in nodes}
    spans = certified_evidence_spans(graph, list(starts))
    groups = defaultdict(list)
    location_counts = Counter()
    for obs in valid:
        # Keep every observation of the requested attributes. Never count a subset
        # of attempts or drop possible identities before binding locations.
        if _ATTRIBUTES[obs["attribute"]].isdisjoint(families):
            continue
        key = tuple(obs[field].casefold() for field in ("subject", "attribute", "aspect"))
        slot = canonical[obs["segment_id"]]
        groups[key].append((slot, obs))
        if key[1] == "location":
            location_counts[key[2], slot] += 1

    results = []
    scenes = defaultdict(list)
    singles = defaultdict(list)
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda pair: starts[pair[0]])
        slots = [slot for slot, _ in rows]
        if len(slots) < 2 or len(set(slots)) != len(slots):
            continue  # Repeated or conflicting observations of one canonical event.
        if not _independent(slots, spans, graph.get("duration_sec", 0.0)):
            continue
        first = rows[0][1]
        subject = re.sub(r"^the\s+", "", first["subject"], flags=re.I)
        rng = random.Random(str((seed, graph["video_id"], key)))
        values = {slot: r["value"] for slot, r in rows}
        if key[1] == "location":
            scene = (key[2], slots[0], slots[-1])
            scenes[scene].append({
                "subject": subject, "aspect": first["aspect"], "slots": [slots[0], slots[-1]],
                "origin": first["value"], "destination": values[slots[-1]],
            })
        for candidate in _mine(subject, first["attribute"], first["aspect"], list(values.values()),
                               slots, all(r["complete"] for _, r in rows), rng):
            # Both attempt families share the same seeded draws.
            if candidate["family"] not in families:
                continue
            sources = candidate.get("coverage_slot_ids", candidate["slot_ids"])
            candidate["relation"] = {
                "subject": subject, "attribute": first["attribute"], "aspect": first["aspect"],
                "slot_values": {s: values[s] for s in sources},
            }
            if key[1] == "location":
                singles[scene].append(candidate)
            else:
                results.append(candidate)

    for scene, tracks in scenes.items():
        rng = random.Random(str((seed, graph["video_id"], scene)))
        aspect, start, end = scene
        complete_scene = location_counts[aspect, start] == location_counts[aspect, end] == len(tracks)
        binding = _track_by_origin(tracks, rng) if complete_scene else None
        results.extend([binding] if binding else singles[scene])

    # Different aspect labels must not lead to the same prompt with competing keys.
    frequencies = Counter(q["question"].casefold() for q in results)
    unique = [q for q in results if frequencies[q["question"].casefold()] == 1]
    return sorted(unique, key=lambda q: FAMILIES.index(q["family"]))
