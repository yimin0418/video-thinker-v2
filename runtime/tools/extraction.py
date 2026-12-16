"""Convert local videos or existing segment captions to grounded observations."""

from __future__ import annotations

import json
import math
from pathlib import Path

from runtime.tools.media import extract_frames_at_timestamps, probe_duration
from runtime.tools.relations import validate_observations


PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


def _prompt(name: str, data: dict) -> str:
    template = (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return template.strip() + "\n\n" + json.dumps(data, ensure_ascii=False)


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _validate_caption(result: dict) -> None:
    if not isinstance(result, dict) or not _text(result.get("caption")):
        raise ValueError("caption must be a non-empty string")


def _validate_segments(annotation: dict) -> set[str]:
    if not isinstance(annotation, dict) or not _text(annotation.get("video_id")):
        raise ValueError("video_id must be a non-empty string")
    duration = annotation.get("duration_sec")
    if not _number(duration) or duration <= 0:
        raise ValueError("duration_sec must be finite and positive")
    segments = annotation.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments must be a non-empty list")
    ids = set()
    for seg in segments:
        _validate_caption(seg)
        sid = seg.get("id")
        if not _text(sid) or sid in ids:
            raise ValueError(f"invalid or duplicate segment id: {sid!r}")
        ids.add(sid)
        start, end = seg.get("start"), seg.get("end")
        if not (_number(start) and _number(end) and 0 <= start < end <= duration):
            raise ValueError(f"invalid interval for {sid}")
    return ids


def _validate_edges(edges: list, ids: set[str]) -> None:
    if not isinstance(edges, list):
        raise ValueError("entailment_edges must be a list")
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("every entailment edge must be an object")
        src, dst = edge.get("specific"), edge.get("general")
        if not (_text(src) and _text(dst) and src in ids and dst in ids and src != dst):
            raise ValueError(f"invalid entailment edge: {src!r} -> {dst!r}")


def enrich_annotation(annotation: dict, ask) -> dict:
    """Preserve curated edges and observations. Never infer exhaustive coverage."""
    ids = _validate_segments(annotation)
    segments = annotation["segments"]
    edges = annotation.get("entailment_edges", annotation.get("demo_entailment_edges"))
    if edges is not None:
        _validate_edges(edges, ids)
    if annotation.get("observations") is not None:
        rows = validate_observations(segments, annotation["observations"])
    else:
        # Restrict model input to captions and timestamps. Exclude paths and unrelated labels.
        data = {"segments": [{k: s[k] for k in ("id", "start", "end", "caption")} for s in segments]}
        if edges is not None:
            data["entailment_edges"] = [{"specific": e["specific"], "general": e["general"]} for e in edges]

        def validate(result: dict) -> None:
            if not isinstance(result, dict) or not isinstance(result.get("observations"), list):
                raise ValueError("expected observations array")
            validate_observations(segments, result["observations"])
            _validate_edges(result.get("entailment_edges", [] if edges is not None else None), ids)

        result = ask("observations", _prompt("observations", data), [], validate)
        if edges is None:
            edges = result["entailment_edges"]
        rows = validate_observations(segments, result["observations"])
        rows = [dict(row, complete=False) for row in rows]
    return {**annotation, "entailment_edges": edges or [], "observations": rows}


def describe_segment(segment, samples, ask):
    data = {**segment, "timestamps_sec": [t for t, _ in samples]}
    result = ask(f"caption_{segment['id']}", _prompt("caption", data), [p for _, p in samples], _validate_caption)
    return dict(segment, caption=result["caption"].strip(),
                frames=[{"timestamp_sec": t, "path": str(p)} for t, p in samples])


def extract_annotation(video_path: Path, work_dir: Path, ask, config: dict, *, grounded=False) -> dict:
    """Sample segment midpoints uniformly and keep the source JPEGs for review."""
    count, per_segment = config.get("segments", 8), config.get("frames_per_segment", 3)
    if any(type(n) is not int or n < 1 for n in (count, per_segment)):
        raise ValueError("segments and frames_per_segment must be positive integers")
    video_path = video_path.resolve(strict=True)
    duration = probe_duration(video_path)
    if not _number(duration) or duration <= 0:
        raise ValueError("invalid video duration")
    segments = []
    for i in range(count):
        sid = f"seg_{i + 1}"
        start = duration * (i / count)
        end = duration * ((i + 1) / count)
        times = [start + (j + 0.5) * (end - start) / per_segment for j in range(per_segment)]
        samples = extract_frames_at_timestamps(video_path, times, work_dir.resolve() / "frames" / sid)
        if len(samples) != per_segment or any(not p.is_file() or not p.stat().st_size for _, p in samples):
            raise RuntimeError(f"{video_path.name} {sid}: failed to extract {per_segment} frames")
        segment = {"id": sid, "start": start, "end": end}
        segments.append(describe_segment(segment, samples, ask))
    annotation = {
        "video_id": video_path.stem,
        "duration_sec": duration,
        "video_uri": str(video_path),
        "segments": segments,
    }
    if grounded:
        from runtime.tools.grounding import ground_annotation
        return ground_annotation(annotation, ask)
    return enrich_annotation(annotation, ask)
