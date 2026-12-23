"""Local transitions bounded by actual matched pictures, independent of the blind solver."""

from __future__ import annotations

import random
import re
from collections import Counter
from functools import partial
from itertools import combinations
from pathlib import Path

from runtime.models.model_calls import digest
from runtime.video.extraction import _prompt, _text
from runtime.video.grounding import _normalize, _require
from runtime.video.landmarks import analyze_grid, describe_grid, specific_views
from runtime.video.moments import _grid, _shuffle


def _matches_schema(reply, n):
    matches = reply.get("matches") if isinstance(reply, dict) else None
    _require(
        isinstance(matches, list)
        and len(matches) == 2
        and type(reply.get("distinct")) is bool
        and _text(reply.get("reason")),
        "need two match lists and a judgment",
    )
    for xs in matches:
        _require(
            isinstance(xs, list)
            and all(type(x) is int and 1 <= x <= n for x in xs)
            and len(set(xs)) == len(xs),
            "invalid position in episode",
        )


def _match(segment, labels, seed, ask):
    order = _shuffle(range(len(segment["frames"])), seed + ":images")
    ids = _shuffle(range(2), seed + ":labels")
    data = {"descriptions": [labels[i] for i in ids], "image_count": len(order)}
    images = [Path(segment["frames"][i]["path"]) for i in order]
    result = ask(
        "passage_" + segment["id"],
        _prompt("episode_check", data),
        images,
        lambda r: _matches_schema(r, len(order)),
    )
    located = [sorted(order[pos - 1] + 1 for pos in result["matches"][ids.index(i)]) for i in range(2)]
    return dict(result, local_positions=located)


def _assign_schema(reply, n):
    indices = reply.get("positions") if isinstance(reply, dict) else None
    _require(
        isinstance(indices, list)
        and len(indices) == n
        and all(type(x) is int and 0 <= x <= n for x in indices)
        and _text(reply.get("reason")),
        "expected matching positions",
    )


def _assign(group, key, frames, ask):
    n = len(group)
    a = _shuffle(range(n), key + ":bind")
    b = _shuffle(range(n), key + ":pictures")
    packet = {"clues": [group[i]["clue"] for i in a], "count": n}
    expected = [b.index(i) + 1 for i in a]
    result = ask(
        "assign_" + key,
        _prompt("detail_assign", packet),
        [Path(frames[group[i]["source_frame"] - 1]["path"]) for i in b],
        lambda r: _assign_schema(r, n),
    )
    return dict(result, expected=expected, passed=result["positions"] == expected)


def _choice_schema(value, n):
    _require(
        isinstance(value, dict)
        and _text(value.get("reason"))
        and type(value.get("choice")) is int
        and 0 <= value["choice"] <= n,
        "expected a 1-based clue reference or zero",
    )


def _decide(grid, groups, ask):
    photos = _grid(grid)
    decisions, accepted = [], []
    for n, photo in enumerate(photos, 1):
        rows = [g[n - 1] for g in groups if g[n - 1]["reason"] == "first_supported"]
        for r in rows:
            _require(r["source_frame"] == n, "wrong source photograph")
        # These descriptions involve hard-to-establish absences, tiny counts or a
        # precise tool type which has often been misidentified in this footage.
        rows = [
            r
            for r in rows
            if not re.search(
                r"\b(empty|single|pair of|two (?:pale |thin )?strands?|sponge|spatula|foam|lit burner|"
                r"food|cup|lid on|powdered|pinpoint|smoke|steam|steaming)\b",
                r["clue"],
                re.IGNORECASE,
            )
        ]
        if not rows:
            continue
        rows = _shuffle(rows, digest([grid["video_id"], n, "choose"]))
        data = {"descriptions": [r["clue"] for r in rows]}
        verdict = ask(
            f"choose_{n}",
            _prompt("matched_clue", data),
            [Path(photo["path"])],
            partial(_choice_schema, n=len(rows)),
        )
        decisions.append(dict(frame=n, proposals=data["descriptions"], verdict=verdict))
        if verdict["choice"]:
            accepted.append(rows[verdict["choice"] - 1])
    return accepted, decisions


def _interval(photos, a, b, duration):
    """An interval containing exactly photos a..b (1-based), never an arbitrary surrounding segment."""
    _require(type(a) is int and type(b) is int and 1 <= a <= b <= len(photos), "invalid frame interval")
    times = [f["timestamp_sec"] for f in photos]
    _require(
        0 <= times[0] and times[-1] < duration and all(x < y for x, y in zip(times, times[1:])),
        "expected increasing frame timestamps within duration",
    )
    first, last = times[a - 1], times[b - 1]
    left = 0 if a == 1 else (photos[a - 2]["timestamp_sec"] + first) / 2
    right = duration if b == len(photos) else (photos[b]["timestamp_sec"] + last) / 2
    return max(left, first - 0.6), min(right, last + 0.6)


def _units(grid, rows, ask):
    photos = _grid(grid)
    segments = []
    tests = []
    for u, v in combinations(rows, 2):
        a, b = u["source_frame"], v["source_frame"]
        if b - a not in (1, 2) or _normalize(u["clue"]) == _normalize(v["clue"]):
            continue
        left, right = _interval(photos, a, b, grid["duration_sec"])
        if right - left > grid["duration_sec"] / len(grid["segments"]):
            continue
        # The targeted check must map each phrase to its own moment. The two
        # landmarks are allowed to recur later, but never first in reverse order.
        sid = f"change_{a}_{b}"
        local = dict(id=sid, frames=photos[a - 1 : b])
        check = _match(local, [u["clue"], v["clue"]], digest([grid["video_id"], sid]), ask)
        tests.append(dict(id=sid, result=check))
        x, y = check["local_positions"]
        if not (check["distinct"] and 1 in x and b - a + 1 in y and max(x) < min(y)):
            continue
        segments.append(
            dict(
                id=sid,
                start=left,
                end=right,
                steps=[u, v],
                caption=u["clue"] + " → " + v["clue"],
                grid_frames=list(range(a, b + 1)),
            )
        )
    return segments, tests


def gather_changes(grid, ask):
    wide = analyze_grid(grid, ask)
    close = analyze_grid(grid, ask, compact=True)
    groups = [wide["landmarks"], close["landmarks"]]
    selected, decisions = _decide(grid, groups, ask)
    units, comparisons = _units(grid, selected, ask)
    return dict(
        close,
        variants=groups,
        selected=selected,
        clue_decisions=decisions,
        unit_checks=comparisons,
        event_segments=units,
    )


def assemble(grid, rows, ask):
    ann = describe_grid(grid, rows)
    available = [r for r in rows if r["reason"] == "first_supported"]
    units, tests = _units(grid, available, ask)
    return dict(ann, selected=available, unit_checks=tests, event_segments=units)


def salient_changes(grid, ask):
    rows = specific_views(grid, ask)
    return assemble(grid, rows, ask)


def _blocked(clue):
    return re.search(
        r"\b(reflect\w*|empty|steam\w*|shiny|shadow\w*|foam|scrubber|sponge|"
        r"cup|single|unobstructed|untouched|small black rectangle|dark rectangle|"
        r"clasped|exposed dashboard)\b",
        clue,
        re.IGNORECASE,
    )


def combined_changes(grid, ask):
    """Choose the most distinctive verified description that has support from the neighboring images."""
    standard = gather_changes(grid, ask)
    specific = salient_changes(grid, ask)
    candidates = {}
    for r in standard["selected"] + specific["selected"]:
        if not _blocked(r["clue"]):
            candidates.setdefault(r["source_frame"], []).append(r)
    selected = []
    for frame in sorted(candidates):

        def priority(row):
            return (
                min(9, len(row["later_hits"])),
                -sum(row["check"]["visible"]),
                "contrast" not in row,
                len(row["clue"]),
            )

        best = min(candidates[frame], key=priority)
        selected.append(dict(best, contrast=grid["similarity"][frame - 1]["distance"]))
    units, checks = _units(grid, selected, ask)
    return dict(
        specific,
        selected=selected,
        unit_checks=checks,
        event_segments=units,
        alternative_landmarks=standard["selected"],
    )


def render_order(relation):
    """Only the unordered grouping is public. Never serialize evidence slot IDs to the solver."""
    labels = relation["label_values"]
    count = {3: "three", 4: "four"}[len(labels)]
    words = " ".join(f"({k}) {s[:1].upper() + s[1:]}." for k, s in sorted(labels.items()))
    prefix = ""
    if relation["style"] == "paired_views":
        by_slot = {}
        for letter, slot in relation["label_slots"].items():
            by_slot.setdefault(slot, []).append(letter)
        groups = sorted(" and ".join(sorted(v)) for v in by_slot.values())
        _require(len(groups) == 2 and all(len(g) == 2 for g in by_slot.values()), "expected two view pairs")
        prefix = (
            f"Views {groups[0]} occur close together. Views {groups[1]} occur close together "
            "in a different part of the video. "
        )
    return (
        prefix
        + f"In what order do these {count} views first appear in the video? "
        + words
        + f" Give the {count} letters in chronological order, using each exactly once, separated by commas."
    )


def _reconstruct(changes, seed, grouped=False):
    steps = [row for change in changes for row in change["steps"]]
    slots = [g["slot"] for g in changes]
    _require(
        len(set(slots)) == len(slots) == 2 and sorted(len(g["steps"]) for g in changes) in ([1, 2], [2, 2]),
        "need two nonempty visual changes",
    )
    _require(not grouped or len(steps) == 4, "grouped questions need four views")
    points = [r["source_frame"] for r in steps]
    _require(sorted(set(points)) == points, "source pictures must have distinct increasing indices")
    names = list("ABCD"[: len(steps)])
    random.Random(seed).shuffle(names)
    labels = dict(zip(names, [s["clue"] for s in steps]))
    values = {g["slot"]: " → ".join(row["clue"] for row in g["steps"]) for g in changes}
    style = "paired_views" if grouped else "visual_changes" if len(names) == 4 else "visual_triple"
    relation = dict(
        style=style,
        source_segments=[g["id"] if "id" in g else g["segment"] for g in changes],
        source_frames=points,
        label_values=labels,
        slot_values=values,
        label_slots=dict(zip(names, [s["slot"] for s in changes for _ in s["steps"]])),
    )
    return dict(
        family="temporal_order",
        task_type="ordering",
        question=render_order(relation),
        options={},
        answer=",".join(names),
        slot_ids=slots,
        relation=relation,
        rationale=" → ".join(labels.values()) + ".",
    )


def change_candidates(ann, graph, ask, cfg):
    slots = {s: n["id"] for n in graph["canonical_nodes"] for s in n["member_segments"]}
    pool = []
    previous = {tuple(sorted(row)) for row in ann.get("excluded_sequences", [])}
    for a, b in combinations(ann["event_segments"], 2):
        if tuple(r["source_frame"] for r in a["steps"] + b["steps"]) in previous:
            continue
        if a["end"] > b["start"] or slots[a["id"]] == slots[b["id"]]:
            continue
        if len({_normalize(r["clue"]) for r in a["steps"] + b["steps"]}) != 4:
            continue
        pool.append([dict(c, slot=slots[c["id"]], segment=c["id"]) for c in (a, b)])
    log = dict(pool=len(pool), assignments=[])
    seed = digest([cfg["seed"], ann["video_id"], "adjacent"])
    frames, use, tasks = _grid(ann), Counter(), []
    limit = cfg["max_per_family"]

    def ids(pair):
        return [r["source_frame"] for unit in pair for r in unit["steps"]]

    def rank(pair):
        points = ids(pair)
        repeat = sum(min(7, len(r["later_hits"])) for c in pair for r in c["steps"])
        contrasts = [r.get("contrast", 0) for c in pair for r in c["steps"]]
        visibility = min(contrasts) / 5 + sum(contrasts) / 20
        prior = sum(sum(ann.get("predictability", {}).get(c["id"], [])) for c in pair)
        return (
            7 * sum(use[i] for i in points) + repeat + 3 * prior - visibility,
            -min(6, points[2] - points[1]),
            digest([seed, points]),
        )

    while pool and len(tasks) < limit and len(log["assignments"]) < 4 * limit:
        group = min(pool, key=rank)
        pool.remove(group)
        points = ids(group)
        token = digest([seed, points])[:16]
        result = _assign([r for c in group for r in c["steps"]], token, frames, ask)
        log["assignments"].append(dict(frames=points, result=result))
        if not result["passed"]:
            continue
        task = _reconstruct(group, token, cfg.get("group_views", False))
        tasks.append(task)
        use.update(points)
        pool = [g for g in pool if len(set(points).intersection(ids(g))) <= 2]
    return tasks, log
