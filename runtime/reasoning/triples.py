"""Order a localized change relative to a third visual observation."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from runtime.models.model_calls import digest
from runtime.reasoning.changes import _assign, _interval, _reconstruct
from runtime.video.grounding import _normalize
from runtime.video.moments import _grid
from runtime.video.onset import _check_onset, _negative_pool, language_baseline


def add_landmarks(ann, ask):
    pool, previews = _negative_pool(ann)
    checks = dict(ann["onset_checks"])
    photos = _grid(ann)
    singles = []
    for row in ann["selected"]:
        i = row["source_frame"]
        if str(i) not in checks:
            checks[str(i)] = _check_onset(ann, row, pool, previews, ask)
        if not checks[str(i)]["passed"]:
            continue
        start, end = _interval(photos, i, i, ann["duration_sec"])
        singles.append(
            dict(id=f"sight_{i}", start=start, end=end, steps=[row], caption=row["clue"], grid_frames=[i])
        )
    # Predict only pairwise order from the phrases before selecting any task.
    comparisons = [
        dict(id=f"order_{a['grid_frames'][0]}_{b['grid_frames'][0]}", steps=a["steps"] + b["steps"])
        for a, b in combinations(singles, 2)
    ]
    scores = language_baseline(dict(ann, event_segments=comparisons), ask)["predictability"]
    return dict(ann, event_segments=ann["event_segments"] + singles, onset_checks=checks, pair_costs=scores)


def triple_candidates(ann, graph, ask, cfg):
    slots = {s: n["id"] for n in graph["canonical_nodes"] for s in n["member_segments"]}
    prior = [set(p) for p in ann.get("excluded_sequences", [])]
    photos = _grid(ann)
    changes = [p for p in ann["event_segments"] if len(p["steps"]) == 2]
    singles = [p for p in ann["event_segments"] if len(p["steps"]) == 1]
    costs = ann["pair_costs"]
    pool = {}
    seed = digest([ann["video_id"], cfg["seed"], "triple"])
    use = Counter()
    for change in changes:
        a, b = [r["source_frame"] for r in change["steps"]]
        for single in singles:
            c = single["grid_frames"][0]
            if a <= c <= b or slots[single["id"]] == slots[change["id"]]:
                continue
            key = tuple(sorted([a, b, c]))
            if any(set(key) <= x for x in prior) or key in pool:
                continue
            group = sorted([change, single], key=lambda s: s["start"])
            if group[0]["end"] > group[1]["start"]:
                continue
            rows = [r for s in group for r in s["steps"]]
            if len({_normalize(r["clue"]) for r in rows}) < 3:
                continue

            def guess(x, y):
                return sum(costs[f"order_{min(x, y)}_{max(x, y)}"])

            # The isolated photo must be necessary. Favor cases where the language prior
            # does not place it reliably relative to the other two.
            risk = 3 * (guess(a, c) + guess(b, c)) + 2 * guess(a, b)
            repeats = sum(min(4, len(r.get("later_hits", []))) for r in rows)
            visible = min(r["contrast"] for r in rows) / 5 + sum(r["contrast"] for r in rows) / 14
            pool[key] = (risk + 2 * repeats - visible, [dict(s, slot=slots[s["id"]]) for s in group])
    log = dict(pool=len(pool), assignments=[])
    tasks = []
    limit = cfg["max_per_family"]
    while pool and len(tasks) < limit and len(log["assignments"]) < 4 * limit:
        ids = min(pool, key=lambda k: (pool[k][0] + 9 * sum(use[i] for i in k), digest([seed, k])))
        rank, pair = pool.pop(ids)
        token = digest([seed, ids])[:16]
        result = _assign([r for s in pair for r in s["steps"]], token, photos, ask)
        log["assignments"].append(dict(frames=list(ids), rank=rank, result=result))
        if result["passed"]:
            tasks.append(_reconstruct(pair, token))
            use.update(ids)
            pool = {k: v for k, v in pool.items() if len(set(k) & set(ids)) <= 1}
    return tasks, log
