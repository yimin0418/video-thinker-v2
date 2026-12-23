"""Verify literal visual landmarks and localize their first appearances."""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path

from runtime.models.model_calls import digest
from runtime.video.extraction import _prompt, _text
from runtime.video.grounding import _require
from runtime.video.keyframes import _distance, _features
from runtime.video.moments import _BANNED, _extra_schema, _grid, _shuffle, verify_one

_SKIP = re.compile(
    r"\b(?:text|letters|lettering|words|blurr\w*|reflection|title|logo|complet\w*|begin\w*|end|"
    r"instruction\w*|writing|earlier|afterwards|replac\w*|install\w*|remov\w*|tear\w*)\b",
    re.IGNORECASE,
)


def _conflict_schema(reply):
    _require(
        isinstance(reply, dict)
        and all(_text(reply.get(k)) for k in ("one", "two"))
        and reply.get("match") in ("one", "two", "both", "neither", "unclear"),
        "expected a visual comparison of two images",
    )


def _resolve_outside(event, frames, hits, ask):
    """Confirm a possible recurrence side by side. Doubt excludes the event."""
    evidence = []
    if len(hits) > 5:
        return dict(excluded=True, reason="many_matches", evidence=evidence)
    for hit in hits:
        ref = event["source_frame"]
        order = _shuffle([ref, hit], digest([event["caption"], hit]))
        expected = ("one", "two")[order.index(ref)]
        packet = {"description": event["caption"]}
        result = ask(
            f"conflict_{ref}_{hit}",
            _prompt("moment_conflict", packet),
            [Path(frames[i - 1]["path"]) for i in order],
            _conflict_schema,
        )
        evidence.append(dict(order=order, expected=expected, result=result))
        if result["match"] != expected:
            return dict(excluded=True, reason="conflict", evidence=evidence)
    return dict(excluded=False, reason="clear", evidence=evidence)


def _literal_schema(result):
    _require(
        isinstance(result, dict)
        and _text(result.get("observation"))
        and _text(result.get("weakest"))
        and result.get("verdict") in ("supported", "uncertain", "contradicted"),
        "expected an assessment of the weakest visual claim",
    )


def _lookup_schema(result, ncues, nimages):
    rows = result.get("results") if isinstance(result, dict) else None
    _require(isinstance(rows, list) and len(rows) == ncues, "each clue requires its own occurrence list")
    for item in rows:
        _require(
            isinstance(item, dict) and all(isinstance(item.get(k), list) for k in ("seen", "possible")),
            "invalid occurrence list",
        )
        locations = item["seen"] + item["possible"]
        _require(
            all(type(i) is int and 1 <= i <= nimages for i in locations)
            and len(locations) == len(set(locations)),
            "invalid or duplicate photo",
        )


def _review(ann, rows, ask):
    photos = _grid(ann)
    for row in rows:
        k = row["source_frame"]
        if not row["eligible"]:
            row["reason"] = "unsuitable_wording"
            continue
        packet = {"description": row["clue"]}
        check = ask(
            f"literal_{k}",
            _prompt("landmark_check", packet),
            [Path(photos[k - 1]["path"])],
            _literal_schema,
        )
        row["literal"] = check
        if check["verdict"] != "supported":
            row["reason"] = "weak_claim"
            continue
        local = verify_one(ann, ann["probes"], dict(frame=k, cue=row["clue"]), ask)
        row["check"] = local
        row["reason"] = "local_support" if local["passed"] else "local_mismatch"


def _find(ann, rows, ask):
    """Check all original frames and both interleaved sweeps. One to four clues per request."""
    grid = _grid(ann)
    photos = sorted(grid + ann["probes"]["sweep"], key=lambda f: f["timestamp_sec"])
    seed = "positions:" + ann["video_id"]
    ids = _shuffle(range(len(photos)), seed)
    clues = _shuffle([r for r in rows if r["reason"] == "local_support"], seed + ":clues")
    for start in range(0, len(clues), 4):
        group = clues[start : start + 4]
        for r in group:
            r.update(seen=[], possible=[])
        for j in range(0, len(ids), 6):
            part = ids[j : j + 6]
            packet = {"descriptions": [r["clue"] for r in group], "image_count": len(part)}
            result = ask(
                f"find_{start}_{j}",
                _prompt("landmark_find", packet),
                [Path(photos[i]["path"]) for i in part],
                partial(_lookup_schema, ncues=len(group), nimages=len(part)),
            )
            for row, item in zip(group, result["results"]):
                for level in ("seen", "possible"):
                    row[level].extend(photos[part[i - 1]]["timestamp_sec"] for i in item[level])
        for row in group:
            row["seen"].sort()
            row["possible"].sort()
            ref = grid[row["source_frame"] - 1]["timestamp_sec"]
            if ref not in row["seen"]:
                row["reason"] = "unconfirmed"
                continue
            support = sorted(
                set(
                    row["seen"]
                    + row["possible"]
                    + [t for t, yes in zip(row["check"]["times"], row["check"]["visible"]) if yes]
                )
            )
            row["support"] = support
            # A sustained landmark can extend over a boundary. A distant reappearance
            # is different and invalidates that landmark for the order question.
            step = ann["duration_sec"] / len(grid)
            if (
                any(b - a > 1.4 * step for a, b in zip(support, support[1:]))
                or support[-1] - support[0] > 4 * step
            ):
                row["reason"] = "recurrence"
            else:
                row["reason"] = "localized"


def _contrasts(ann, ask):
    rows = []
    for seg in ann["segments"]:
        frames = seg["frames"]
        order = _shuffle(range(len(frames)), digest([ann["video_id"], seg["id"], "contrasts"]))
        inp = [Path(frames[i]["path"]) for i in order]
        reply = ask(
            "contrast_" + seg["id"],
            _prompt("contrasts", {"image_count": len(inp)}),
            inp,
            partial(_extra_schema, count=len(inp)),
        )
        for k in range(len(frames)):
            clue = " ".join(reply["cues"][order.index(k)].split()).strip(". ")
            eligible = (
                4 <= len(clue.split()) <= 17
                and not _SKIP.search(clue)
                and not _BANNED.search(clue)
                and not re.search(r"[?!<>]", clue)
            )
            rows.append(dict(source_frame=len(rows) + 1, clue=clue, segment=seg["id"], eligible=eligible))
    _review(ann, rows, ask)
    return rows


def _first_support(ann, rows, ask):
    """Exclude earlier matches. Later repetitions are recorded and penalized, never masked."""
    grid = _grid(ann)
    photos = sorted(grid + ann["probes"]["sweep"], key=lambda f: f["timestamp_sec"])
    indices = {f["timestamp_sec"]: i for i, f in enumerate(photos, 1)}
    bounds = {s["id"]: (s["start"], s["end"]) for s in ann["segments"]}
    for row in rows:
        if row["reason"] not in ("localized", "recurrence", "unconfirmed"):
            continue
        ref = grid[row["source_frame"] - 1]["timestamp_sec"]
        start, end = bounds[row["segment"]]
        hits = sorted(set(row["seen"] + row["possible"]))
        before = [indices[t] for t in hits if t < start]
        row["later_hits"] = [t for t in hits if t >= end]
        event = {"caption": row["clue"], "source_frame": indices[ref]}
        row["prior"] = _resolve_outside(event, photos, before, ask)
        if row["prior"]["excluded"]:
            row["reason"] = "earlier_match"
            continue
        support = sorted(
            set(
                [t for t in hits if start <= t < end]
                + [t for t, ok in zip(row["check"]["times"], row["check"]["visible"]) if ok]
            )
        )
        row["local_times"] = support
        row["reason"] = "first_supported"


def describe_grid(ann, rows):
    """Associate only verified descriptions with each original time interval."""
    segments = []
    for s in ann["segments"]:
        cues = [r["clue"] for r in rows if r["segment"] == s["id"] and r["reason"] == "first_supported"]
        segments.append(dict(s, caption=". ".join(cues) if cues else "No verified landmark."))
    return dict(ann, segments=segments, landmarks=rows)


def analyze_grid(grid, ask, compact=False):
    rows = compact_details(grid, ask) if compact else _contrasts(grid, ask)
    _find(grid, rows, ask)
    _first_support(grid, rows, ask)
    return describe_grid(grid, rows)


def compact_details(ann, ask):
    """One visual landmark per photo, without a procedure description or a proposed answer."""

    def validate(result):
        if not isinstance(result, dict) or not isinstance(result.get("cue"), str):
            raise ValueError("one short visual phrase required")

    rows = []
    for seg in ann["segments"]:
        for photo in seg["frames"]:
            n = len(rows) + 1
            result = ask(f"landmark_{n}", _prompt("landmark_short", {}), [Path(photo["path"])], validate)
            clue = " ".join(result["cue"].split()).strip(". ")
            eligible = (
                3 <= len(clue.split()) <= 14
                and not _SKIP.search(clue)
                and not _BANNED.search(clue)
                and not re.search(r"[?!<>]", clue)
            )
            rows.append(dict(source_frame=n, clue=clue, segment=seg["id"], eligible=eligible))
    _review(ann, rows, ask)
    return rows


def similar_views(grid):
    """Use the nearest small previews only for ranking. The model receives the original JPEGs."""
    photos = _grid(grid)
    ts = [p["timestamp_sec"] for p in photos]
    chosen = [None] * len(ts)
    for timestamp, rgb in _features(Path(grid["video_uri"])):
        for i, t in enumerate(ts):
            dt = abs(timestamp - t)
            if chosen[i] is None or chosen[i][0] > dt:
                chosen[i] = (dt, rgb)
    _require(all(v and v[0] < 0.3 for v in chosen), "missing preview for similar-view lookup")
    result = []
    for i, (_, sample) in enumerate(chosen):
        distances = sorted((_distance(sample, other), j) for j, (_, other) in enumerate(chosen) if j != i)
        # Include the closest comparisons and the closest one far away in time.
        indices = [j for _, j in distances[:2]]
        far = next((j for _, j in distances if abs(j - i) >= len(ts) / 5 and j not in indices), None)
        if far is not None:
            indices.append(far)
        result.append(dict(others=[k + 1 for k in indices], distance=round(distances[0][0], 3)))
    return result


def _schema(reply):
    _require(
        isinstance(reply, dict) and _text(reply.get("distinction")) and isinstance(reply.get("cue"), str),
        "a concrete distinction or an abstention is required",
    )


def specific_views(grid, ask):
    rows = []
    photos = _grid(grid)
    comparisons = grid["similarity"]
    near = grid["probes"]["neighbors"]
    for seg in grid["segments"]:
        for f in seg["frames"]:
            k = len(rows)
            neighbors = comparisons[k]
            packet = {"other_views": len(neighbors["others"])}
            images = [f, near[2 * k], near[2 * k + 1]] + [photos[j - 1] for j in neighbors["others"]]
            result = ask(
                f"specific_{k + 1}",
                _prompt("specific_view", packet),
                [Path(p["path"]) for p in images],
                _schema,
            )
            clue = " ".join(result["cue"].split()).strip(". ")
            eligible = (
                4 <= len(clue.split()) <= 17
                and not _SKIP.search(clue)
                and not _BANNED.search(clue)
                and not re.search(r"[?!<>]", clue)
            )
            rows.append(
                dict(
                    source_frame=k + 1,
                    clue=clue,
                    segment=seg["id"],
                    eligible=eligible,
                    distinction=result["distinction"],
                    contrast=neighbors["distance"],
                )
            )
    _review(grid, rows, ask)
    _find(grid, rows, ask)
    _first_support(grid, rows, ask)
    return rows
