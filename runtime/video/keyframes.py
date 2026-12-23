"""Pick stable, visually distinct views inside fixed time intervals with ffmpeg and Python."""

from __future__ import annotations

import subprocess
from itertools import combinations

from runtime.video.grounding import _require
from runtime.video.media import probe_duration
from runtime.video.moments import _capture, sample_probes

_RATE = 4
_BYTES = 24 * 14 * 3


def _distance(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def _features(video):
    # Decode once. Ignore edge stripes containing most subtitles, rather than
    # picking a change because a text overlay was added to an identical picture.
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video),
        "-an",
        "-sn",
        "-vf",
        f"fps={_RATE},crop=iw:ih*0.78:0:ih*0.11,scale=24:14:flags=area",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        i = 0
        while True:
            chunk = proc.stdout.read(_BYTES)
            if not chunk:
                break
            _require(len(chunk) == _BYTES, "truncated preview from ffmpeg")
            yield (i + 0.5) / _RATE, chunk
            i += 1
    finally:
        proc.stdout.close()
        if proc.wait():
            raise RuntimeError("preview decoding failed")


def _select(photos, start, end):
    """Maximize pairwise visual contrast, penalizing rapid motion and transition blends."""
    n = len(photos)
    if n < 7:
        return [start + (end - start) * (i + 0.5) / 3 for i in range(3)]
    times = [t for t, _ in photos]
    # Bound work even for long recordings. Each point has two close neighbors.
    stride = max(1, (n - 2) // 64)
    ids = list(range(1, n - 1, stride))
    movement = {
        i: sum(_distance(photos[i][1], photos[i + offset][1]) for offset in (-1, 1)) / 2 for i in ids
    }
    distances = {(i, j): _distance(photos[i][1], photos[j][1]) for i, j in combinations(ids, 2)}
    gap = (end - start) / 7

    def score(triple):
        i, j, k = triple
        ds = [distances[i, j], distances[j, k], distances[i, k]]
        span = min(times[k] - times[j], times[j] - times[i])
        return min(ds) + sum(ds) / 4 - 0.48 * sum(movement[x] for x in triple) + 4 * span / (end - start)

    groups = (
        g
        for g in combinations(ids, 3)
        if times[g[1]] - times[g[0]] >= gap and times[g[2]] - times[g[1]] >= gap
    )
    best = max(groups, key=score, default=None)
    return (
        [times[i] for i in best]
        if best is not None
        else [start + (end - start) * (i + 0.5) / 3 for i in range(3)]
    )


def adaptive_grid(video, directory, sampling):
    video = video.resolve(strict=True)
    duration = probe_duration(video)
    count = sampling["segments"]
    _require(
        sampling["frames_per_segment"] == 3 and count > 0,
        "adaptive selection needs three views per segment",
    )
    _require(duration / count >= 3, "video is too short for three separated views per segment")
    segments = []
    stream = iter(_features(video))
    current = next(stream, None)
    for i in range(count):
        left, right = duration * (i / count), duration * ((i + 1) / count)
        photos = []
        while current is not None and current[0] < right:
            if 0.8 <= current[0] <= duration - 0.8:
                photos.append(current)
            current = next(stream, None)
        _require(photos, "segment missing from preview")
        sid = f"seg_{i + 1}"
        times = _select(photos, left, right)
        frames = _capture(video, times, directory.resolve() / "frames" / sid)
        segments.append(dict(id=sid, start=left, end=right, frames=frames))
    # Surface any decoder error, including on the final frame.
    for _ in stream:
        pass
    return dict(
        video_id=video.stem,
        duration_sec=duration,
        video_uri=str(video),
        segments=segments,
        sampling_policy="contrast_in_fixed_segments_v1",
    )


def adaptive_observations(video, directory, sampling):
    grid = adaptive_grid(video, directory, sampling)
    probes = sample_probes(grid, directory)
    return dict(grid, probes=probes, observations=[], entailment_edges=[])
