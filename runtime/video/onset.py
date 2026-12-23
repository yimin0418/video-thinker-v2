"""Cross-check a visual clue against earlier lookalikes before making a question."""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path

from runtime.models.model_calls import digest, file_hash
from runtime.reasoning.changes import _units
from runtime.video.extraction import _prompt, _text
from runtime.video.grounding import _require
from runtime.video.keyframes import _distance, _features
from runtime.video.landmarks import _lookup_schema
from runtime.video.moments import _BANNED, _grid, _shuffle, verify_one


def read_cues(grid, record):
    """Refuse proofread descriptions that came from another clip or another frame grid."""
    photos = _grid(grid)
    _require(
        isinstance(record, dict) and set(record) == {"video_sha256", "frames", "cues"},
        "expected one reviewed cue record per video",
    )
    _require(record["video_sha256"] == file_hash(Path(grid["video_uri"])), "reviewed video hash mismatch")
    _require(record["frames"] == [f["sha256"] for f in photos], "reviewed frame hashes mismatch")
    cues = record["cues"]
    _require(isinstance(cues, dict), "cues must map 1-based frame numbers to descriptions")
    rows = []
    for key, value in cues.items():
        _require(
            isinstance(key, str) and re.fullmatch(r"[1-9][0-9]*", key) and int(key) <= len(photos),
            "invalid reviewed frame number",
        )
        _require(
            _text(value)
            and 3 <= len(value.split()) <= 24
            and len(value) <= 240
            and not re.search(r"[?!<>\n]|\. ", value)
            and not _BANNED.search(re.sub(r"\bnext to\b", "beside", value, flags=re.IGNORECASE)),
            "invalid reviewed clue",
        )
        rows.append(dict(source_frame=int(key), clue=" ".join(value.split()).strip(". ")))
    return sorted(rows, key=lambda r: r["source_frame"])


def reviewed_changes(grid, record, ask):
    """Reviewers supply descriptions only. Flash must still localize each sight and verify each change."""
    rows = read_cues(grid, record)
    for r in rows:
        n = r["source_frame"]
        r.update(
            check=verify_one(grid, grid["probes"], dict(frame=n, cue=r["clue"]), ask),
            contrast=grid["similarity"][n - 1]["distance"],
            later_hits=[],
        )
    selected = [r for r in rows if r["check"]["passed"]]
    changes, checks = _units(grid, selected, ask)
    return dict(
        grid,
        rows=rows,
        selected=selected,
        event_segments=changes,
        unit_checks=checks,
        fact_source="reviewed_descriptions",
    )


def _negative_pool(ann):
    """Use tiny previews for retrieval only. All pair judgments are made on full JPEGs."""
    ordered = sorted(
        _grid(ann) + ann["probes"]["sweep"] + ann["probes"]["neighbors"], key=lambda f: f["timestamp_sec"]
    )
    wanted = {f["timestamp_sec"] for f in ordered}
    # _features emits the midpoint of every quarter second at constant frame rate.
    buckets = {}
    for t in wanted:
        buckets.setdefault(int(t * 4), []).append(t)
    previews = {}
    for i, (_, pixels) in enumerate(_features(Path(ann["video_uri"]))):
        for t in buckets.get(i, ()):
            previews[t] = pixels
    return {f["timestamp_sec"]: f for f in ordered}, previews


def _check_onset(ann, row, pool, previews, ask):
    """A point that is already present before the previous grid image is unsuitable as a new cue."""
    n = row["source_frame"]
    grid = _grid(ann)
    t = grid[n - 1]["timestamp_sec"]
    if n == 1:
        return dict(passed=True, source=t, photos=[], reason="first_grid_photo")
    previous = grid[n - 2]["timestamp_sec"]
    candidates = [stamp for stamp in pool if stamp <= previous]
    _require(t in previews, "missing source preview")
    nearest = sorted(
        (s for s in candidates if s in previews), key=lambda s: (_distance(previews[s], previews[t]), s)
    )
    flagged = sorted(
        s for s in row.get("possible", []) + row.get("seen", []) if s in pool and s <= previous
    )
    times = list(dict.fromkeys([previous, *flagged[:2], *nearest[:6], *candidates[-3:]]))[:7]
    points = _shuffle([t] + times, digest([ann["video_id"], n, "onset"]))
    reply = ask(
        f"onset_{n}",
        _prompt("onset_match", dict(descriptions=[row["clue"]], count=len(points))),
        [Path(pool[s]["path"]) for s in points],
        lambda r: _lookup_schema(r, 1, len(points)),
    )
    result = reply["results"][0]
    clear = sorted(points[j - 1] for j in result["seen"])
    possible = sorted(points[j - 1] for j in result["possible"])
    return dict(
        source=t, photos=points, seen=clear, possible=possible, passed=clear == [t] and not possible
    )


def _guesses(reply, count):
    g = reply.get("guesses") if isinstance(reply, dict) else None
    _require(
        isinstance(g, list) and len(g) == count and all(type(s) is int and s in (0, 1, 2) for s in g),
        "one earlier-sight judgment per pair",
    )


def language_baseline(ann, ask):
    """Try both display orders without disclosing any timestamps, labels, IDs or task answers."""
    units = ann["event_segments"]
    seed = digest([ann["video_id"], "pair-order"])
    costs = {u["id"]: [] for u in units}
    for turn in range(2):
        order = _shuffle(units, seed + str(turn))
        for i in range(0, len(order), 6):
            group = order[i : i + 6]
            pairs, earlier = [], []
            for u in group:
                perm = _shuffle([0, 1], seed + u["id"])
                if turn:
                    perm.reverse()
                pairs.append([u["steps"][j]["clue"] for j in perm])
                earlier.append(perm.index(0) + 1)
            result = ask(
                f"guess_{turn}_{i}",
                _prompt("order_guess", dict(pairs=pairs)),
                [],
                partial(_guesses, count=len(group)),
            )
            for u, truth, guess in zip(group, earlier, result["guesses"]):
                costs[u["id"]].append(1 if guess == 0 else 2 * int(guess == truth))
    return dict(ann, predictability=costs)


def guard_changes(ann, ask):
    pool, previews = _negative_pool(ann)
    checks, accepted = {}, []
    for unit in ann["event_segments"]:
        for row in unit["steps"]:
            key = str(row["source_frame"])
            if key not in checks:
                checks[key] = _check_onset(ann, row, pool, previews, ask)
        if all(checks[str(r["source_frame"])]["passed"] for r in unit["steps"]):
            accepted.append(unit)
    return language_baseline(dict(ann, event_segments=accepted, onset_checks=checks), ask)


def extract_visual_events(media, work, ask, cfg, reviewed=None):
    """Build proposals independently from the pictures used to screen answers."""
    from runtime.reasoning.changes import combined_changes, salient_changes
    from runtime.reasoning.triples import add_landmarks
    from runtime.video.keyframes import adaptive_observations
    from runtime.video.landmarks import similar_views
    from runtime.video.moments import sample_probes, video_grid

    if cfg["event_sampling"] == "contrast":
        grid = adaptive_observations(media, work, cfg["sampling"])
    else:
        grid = video_grid(media, work, cfg["sampling"])
        grid.update(
            probes=sample_probes(grid, work),
            sampling_policy="uniform",
            observations=[],
            entailment_edges=[],
        )
    grid["similarity"] = similar_views(grid)
    if "reviewed_cues_digest" in cfg:
        ann = reviewed_changes(grid, reviewed, ask)
    else:
        propose = combined_changes if cfg["event_sampling"] == "contrast" else salient_changes
        ann = dict(propose(grid, ask), fact_source="automatic")
    ann = guard_changes(ann, ask)
    return add_landmarks(ann, ask) if cfg["event_size"] == 3 else ann
