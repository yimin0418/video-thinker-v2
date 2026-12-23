"""Find concrete, localized moments and check for recurrences in the original media."""

from __future__ import annotations

import random
import re
from pathlib import Path

from runtime.models.model_calls import digest, file_hash
from runtime.video.extraction import _prompt, _text
from runtime.video.grounding import _require
from runtime.video.media import extract_frames_at_timestamps, probe_duration

_BANNED = re.compile(
    r"\b(?:first|second|third|last|earlier|later|before|after|next|then|finally|initial|"
    r"beginning|final|finished|completed|already|again|still|now|previously|eventually|"
    r"logo|subtitle|caption|timestamp|intro|outro|title|subscribe|watermark|"
    r"image|frame|segment|answer|question|option)\b|\d+:\d+|\([a-d]\)",
    re.IGNORECASE,
)


def _check_schema(reply):
    votes = reply.get("visible") if isinstance(reply, dict) else None
    _require(
        isinstance(votes, list)
        and len(votes) == 3
        and all(type(v) is bool for v in votes)
        and type(reply.get("misleading")) is bool
        and _text(reply.get("reason")),
        "invalid visual check",
    )


def _capture(video, times, folder):
    samples = extract_frames_at_timestamps(video, times, folder)
    _require(len(samples) == len(times), "incomplete frame extraction")
    return [{"timestamp_sec": t, "path": str(p), "sha256": file_hash(p)} for t, p in samples]


def video_grid(video, directory, sampling):
    """The blind solver receives exactly this uniform grid, without auxiliary frames."""
    video = video.resolve(strict=True)
    duration = probe_duration(video)
    n, m = sampling["segments"], sampling["frames_per_segment"]
    _require(duration > 0 and n > 0 and m > 0, "invalid grid")
    parts = []
    for i in range(n):
        sid = f"seg_{i + 1}"
        start, end = duration * (i / n), duration * ((i + 1) / n)
        times = [start + (j + 0.5) * (end - start) / m for j in range(m)]
        frames = _capture(video, times, directory.resolve() / "frames" / sid)
        parts.append(dict(id=sid, start=start, end=end, frames=frames))
    return dict(video_id=video.stem, duration_sec=duration, video_uri=str(video), segments=parts)


def _grid(grid):
    return [f for s in grid["segments"] for f in s["frames"]]


def sample_probes(grid, directory):
    """Two interleaved sweeps plus close views of each original observation."""
    count = len(_grid(grid))
    step = grid["duration_sec"] / count
    _require(step >= 0.06, "video too short for distinct follow-up frames")
    offset = min(0.55, step / 6)
    between = [(i + delta) * step for i in range(count) for delta in (1 / 6, 5 / 6)]
    near = [f["timestamp_sec"] + delta for f in _grid(grid) for delta in (-offset, offset)]
    video = Path(grid["video_uri"])
    where = directory.resolve() / "probes"
    return {
        "sweep": _capture(video, between, where / "sweep"),
        "neighbors": _capture(video, near, where / "neighbors"),
    }


def _shuffle(items, seed):
    mixed = list(items)
    random.Random(seed).shuffle(mixed)
    return mixed


def verify_one(observed, probes, record, ask):
    """Require a positive source and corroboration from a close neighbor in a fresh call."""
    photos = _grid(observed)
    source = record["frame"]
    _require(type(source) is int and 1 <= source <= len(photos), "invalid source frame")
    _require(len(probes["neighbors"]) == 2 * len(photos), "incomplete adjacent observations")
    j = source - 1
    triplet = [probes["neighbors"][2 * j], photos[j], probes["neighbors"][2 * j + 1]]
    left, center, right = (f["timestamp_sec"] for f in triplet)
    _require(left < center < right, "adjacent observations do not bracket source frame")
    order = _shuffle(range(3), digest([observed["video_id"], record["frame"]]))
    reply = ask(
        "verify_moment_" + str(j + 1),
        _prompt("moment_verify", {"description": record["cue"]}),
        [Path(triplet[k]["path"]) for k in order],
        _check_schema,
    )
    visible = [reply["visible"][order.index(i)] for i in range(3)]
    return dict(
        reply,
        visible=visible,
        times=[f["timestamp_sec"] for f in triplet],
        passed=not reply["misleading"] and visible[1] and sum(visible) >= 2,
    )


def _extra_schema(reply, count):
    cues = reply.get("cues") if isinstance(reply, dict) else None
    _require(
        isinstance(cues, list) and len(cues) == count and all(isinstance(c, str) for c in cues),
        "expected one detail or blank per image",
    )
