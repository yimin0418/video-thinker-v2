"""Review extra source frames without changing the question, answer or blind evaluation."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from runtime.models.model_calls import digest, file_hash
from runtime.reasoning.changes import _choice_schema
from runtime.video.extraction import _prompt
from runtime.video.grounding import _require
from runtime.video.moments import _capture, _shuffle


def _score_schema(result, clues, count):
    rows = result.get("scores") if isinstance(result, dict) else None
    _require(
        isinstance(rows, list)
        and len(rows) == clues
        and all(
            isinstance(row, list) and len(row) == count and all(type(s) is int and 0 <= s <= 2 for s in row)
            for row in rows
        ),
        "expected one visibility score per clue and photo",
    )


def _single_schema(result, n):
    values = result.get("ratings") if isinstance(result, dict) else None
    _require(
        isinstance(values, list)
        and len(values) == n
        and all(type(v) is int and 0 <= v <= 2 for v in values),
        "one score per description for the single photo",
    )


def _inspect(group, photos, seed, ask):
    order = _shuffle(sorted(group), seed + ":cues")
    shuffled = _shuffle(photos, seed + ":times")
    scores = {k: [] for k in order}
    for i in range(0, len(shuffled), 6):
        part = shuffled[i : i + 6]
        payload = dict(descriptions=[group[k] for k in order], count=len(part))
        if len(part) == 1:
            reply = ask(
                f"localizesingle_{seed}_{i}",
                _prompt("locate_single", payload),
                [Path(part[0]["path"])],
                lambda r: _single_schema(r, len(order)),
            )
            seen = {"scores": [[v] for v in reply["ratings"]]}
        else:
            seen = ask(
                f"localize_{seed}_{i}",
                _prompt("locate_evidence", payload),
                [Path(f["path"]) for f in part],
                partial(_score_schema, clues=len(order), count=len(part)),
            )
        for k, values in zip(order, seen["scores"]):
            scores[k].extend(values)
    matches = {}
    for k in order:
        scored = sorted(zip(shuffled, scores[k]), key=lambda x: x[0]["timestamp_sec"])
        clear = [p for p, s in scored if s == 2]
        # Use the whole time range, never the expected order of the events.
        if len(clear) > 6:
            clear = [clear[round(i * (len(clear) - 1) / 5)] for i in range(6)]
        chosen = _shuffle(clear, seed + group[k])
        verdict = dict(choice=0, reason="No clear frame")
        if chosen:
            verdict = ask(
                f"locatebest_{seed}_{k}",
                _prompt("locate_best", dict(description=group[k], count=len(chosen))),
                [Path(p["path"]) for p in chosen],
                partial(_choice_schema, n=len(chosen)),
            )
        matches[k] = dict(
            scores=[s for _, s in scored],
            candidates=[p["timestamp_sec"] for p in chosen],
            decision=verdict,
            selected_sec=chosen[verdict["choice"] - 1]["timestamp_sec"] if verdict["choice"] else None,
        )
    return matches


def locate(task, directory, ask, replay=False):
    """Independent per-slot retrieval at about 2 fps, capped for long videos. Flags require review."""
    from runtime.models.model_calls import read_json, save_json

    relation = task["relation"]
    output = {}
    for slot, spans in task["certified_evidence_spans"].items():
        _require(len(spans) == 1, "expected one interval per localized visual slot")
        start, end = spans[0]
        _require(0 <= start < end <= task["duration_sec"] + 0.001, "evidence out of range")
        count = min(42, max(2, round(2 * (end - start))))
        times = [start + (i + 0.5) * (end - start) / count for i in range(count)]
        seed = digest([task["video_id"], start, end, "trace"])[:16]
        folder = directory / seed
        manifest = folder / "frames.json"
        photos = read_json(manifest) if manifest.exists() else []
        valid = [f["timestamp_sec"] for f in photos] == [round(t, 3) for t in times] and all(
            Path(f["path"]).is_file() and file_hash(Path(f["path"])) == f["sha256"] for f in photos
        )
        if not valid:
            if replay:
                raise ValueError("Missing or modified source checks")
            photos = _capture(Path(task["video_uri"]), times, folder.resolve())
            save_json(manifest, photos)
        group = {k: relation["label_values"][k] for k, s in relation["label_slots"].items() if s == slot}
        _require(bool(group), "empty evidence slot")
        matches = _inspect(group, photos, seed, ask)
        output[slot] = dict(images=photos, matches=matches)
    located = {k: r["selected_sec"] for slot in output.values() for k, r in slot["matches"].items()}
    _require(set(located) == set(task["answer"].split(",")), "clue labels do not match task")
    order = None
    if None not in located.values() and len(set(located.values())) == len(located):
        order = ",".join(sorted(located, key=located.get))
    return dict(
        slots=output,
        selected_sec=located,
        detected_order=order,
        agrees=order == task["answer"],
        scope="inside_proposed_intervals_only",
    )
