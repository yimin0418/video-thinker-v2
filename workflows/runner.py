"""Generate video questions through a registered controller and common verification pipeline."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from runtime.evaluation.audit import audit_candidate
from runtime.evaluation.checked_audit import checked_audit
from runtime.evaluation.confirmation import confirm
from runtime.export.export import make_task, package_task
from runtime.models.model_calls import (
    Backend,
    ModelCalls,
    digest,
    file_hash,
    read_json,
    save_json,
)
from runtime.reasoning.authoring import author_candidates
from runtime.reasoning.changes import change_candidates
from runtime.reasoning.graph_builder import build_video_reasoning_graph
from runtime.reasoning.relations import build_candidates
from runtime.reasoning.triples import triple_candidates
from runtime.video.extraction import enrich_annotation, extract_annotation
from runtime.video.locate import locate
from runtime.video.media import extract_frames_at_timestamps, probe_duration
from runtime.video.onset import extract_visual_events
from workflows.base import ControlContext
from workflows.checkpoints import PreviousRecordings, item_key, versions
from workflows.configuration import ROOT, configuration, input_path
from workflows.registry import get_mode


def sources(args):
    if args.media_dir:
        paths = [("video", p) for p in sorted(args.media_dir.glob("*.mp4"))]
    elif args.manifest:
        paths = []
        for i, line in enumerate(args.manifest.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            name = item.get("annotation_path") or item.get("video_uri")
            if not name:
                raise ValueError(f"Manifest line {i} requires annotation_path or video_uri")
            path = Path(name)
            if not path.is_absolute():
                relative = args.manifest.parent / path
                fallback = input_path(ROOT / path)
                path = fallback if not relative.exists() and fallback.exists() else relative
            paths.append(("annotation" if item.get("annotation_path") else "video", path))
    else:
        paths = [("annotation", args.annotation)] if args.annotation else [("video", args.video)]
    if not paths:
        raise ValueError("Empty input collection")
    return paths[:args.limit]


def read_source(kind, path):
    if kind == "video":
        return None, path
    ann = read_json(path)
    uri = ann.get("video_uri")
    media = None
    if uri and not ann.get("synthetic") and "://" not in uri:
        media = (path.parent / uri).resolve()
        if not media.is_file():
            media = None
    return ann, media


def sample_annotation(ann, media, directory, count):
    """Sample real media for curated segments. Never trust paths embedded in annotations."""
    if abs(probe_duration(media) - ann["duration_sec"]) > 0.5:
        raise ValueError("Annotation and media durations do not agree")
    for i, seg in enumerate(ann["segments"]):
        step = (seg["end"] - seg["start"]) / count
        ts = [seg["start"] + (j + 0.5) * step for j in range(count)]
        images = extract_frames_at_timestamps(media, ts, directory / f"part_{i}")
        if len(images) != count:
            raise ValueError(f"Missing sample for {seg['id']}")
        seg["frames"] = [{"timestamp_sec": t, "path": str(p)} for t, p in images]


def prepare(source, media, work, calls, cfg, reviewed=None):
    grounded = cfg.get("grounded", False)
    events = cfg.get("visual_events", False)
    if (grounded or events) and source is not None:
        raise ValueError("Visual extraction requires raw video inputs, including in manifests")
    # The work directory identity includes the source bytes, configuration and code.
    # Reuse completed annotations only with their original image bytes.
    checkpoint = work / "annotation.json"
    stamp = work / "annotation.sha256.json"
    if checkpoint.is_file() and stamp.exists() and read_json(stamp) == file_hash(checkpoint):
        ann = read_json(checkpoint)
        assets = [f for s in ann["segments"] for f in s.get("frames", [])]
        if events:
            assets.extend(f for group in ("sweep", "neighbors") for f in ann["probes"][group])
        if all(Path(f["path"]).is_file() and file_hash(Path(f["path"])) == f["sha256"] for f in assets):
            return ann
        if calls.replay:
            raise ValueError("Replay requires the original sampled frames")
    if calls.replay:
        raise FileNotFoundError(f"Missing annotation checkpoint: {checkpoint}")
    sampling = cfg["sampling"]
    segments = sampling["segments"] if source is None else len(source.get("segments", []))
    if cfg["backend"] == "vllm" and media and (cfg["screen"] or grounded or events) and segments * sampling["frames_per_segment"] > 64:
        raise ValueError("More than 64 images per request. Reduce segments or frames_per_segment.")
    if source is None:
        if cfg["backend"] == "offline":
            raise ValueError("Raw video requires --backend http or vllm")
        if events:
            ann = extract_visual_events(media, work, calls, cfg, reviewed)
        else:
            ann = extract_annotation(media, work, calls, sampling, grounded=grounded)
    else:
        ann = enrich_annotation(source, calls)
        for s in ann["segments"]:
            s.pop("frames", None)
        if media and cfg["screen"]:
            sample_annotation(ann, media, work / "frames", cfg["sampling"]["frames_per_segment"])
    if media:
        ann["video_uri"] = str(media)
    for segment in ann["segments"]:
        for frame in segment.get("frames", []):
            frame["sha256"] = file_hash(Path(frame["path"]))
    save_json(checkpoint, ann)
    save_json(stamp, file_hash(checkpoint))
    return ann


def process(ann, work, source_id, calls, cfg, *, report=None):
    """Build a common graph, then hand proposal scheduling to the registered controller."""
    mode = get_mode(cfg.get("mode", "workflow"))
    events = cfg.get("visual_events", False)
    nodes = ann["event_segments"] if events else ann["segments"]
    graph = build_video_reasoning_graph(ann["video_id"], nodes, ann["entailment_edges"],
                                        ann["duration_sec"])
    if not calls.replay:
        save_json(work / "graph.json", graph)
    frames = sorted((f["timestamp_sec"], Path(f["path"])) for s in ann["segments"]
                    for f in s.get("frames", []))
    rows = []
    families = tuple(dict.fromkeys(cfg["families"]))
    if events:
        families = ("temporal_order",) if "temporal_order" in families else ()
    elif cfg.get("grounded"):
        # Sparse observations cannot certify exhaustive counts.
        families = tuple(f for f in families if f != "conditional_count")

    authored = set()

    def generate(requested):
        if not cfg.get("grounded") and not events:
            return build_candidates(graph, ann["observations"], cfg["seed"], families=requested)
        settings = dict(cfg, families=list(requested))
        if events:
            author = triple_candidates if cfg["event_size"] == 3 else change_candidates
            proposals, log = author(ann, graph, calls, settings)
        else:
            proposals, log = author_candidates(ann, graph, calls, settings, seen_questions=authored)
        # Agent-led generation is lazy. Keep distinct checkpoints for each requested family.
        log_path = work / "authoring.json"
        if requested != families:
            log_path = work / "authoring" / (requested[0] + ".json")
        if calls.replay:
            if read_json(log_path) != log:
                raise ValueError("Replay produced different drafts or visual judgments")
        else:
            save_json(log_path, log)
        return proposals

    def evaluate(proposal):
        task = make_task(proposal, graph, source_id, ann.get("video_uri") or "unavailable")
        task["synthetic"] = bool(ann.get("synthetic"))
        if "mode" in cfg:
            task["mode"] = mode.name
        screening = cfg["screen"] and bool(frames) and not task["synthetic"]
        if events:
            task["fact_source"] = ann["fact_source"]
        if screening:
            screen = checked_audit if events else audit_candidate
            verdict = screen(task, frames, calls, dict(cfg["audit"], seed=cfg["seed"]))
            task["causal_audit"] = verdict
            status = "review" if verdict["passed"] else "rejected"
            if events and verdict["passed"]:
                task["confirmation"] = confirm(task, frames, calls)
                if task["confirmation"]["audit"]["passed"]:
                    task["source_review"] = "pending"
                    if cfg.get("locate_evidence"):
                        folder = work / "source_checks" / task["task_id"]
                        task["source_check"] = locate(task, folder, calls, calls.replay)
                        if not task["source_check"]["agrees"]:
                            task["source_review"] = "check_alignment"
                else:
                    status = "rejected"
        else:
            status = "draft"
            reason = "synthetic" if task["synthetic"] else "disabled" if not cfg["screen"] else "no_video"
            task["causal_audit"] = {"passed": None, "reason": reason}
        task["status"] = status
        rows.append(task)
        return task

    ctx = ControlContext(mode=mode, cfg=dict(cfg, families=families), graph=graph, frames=frames,
                         calls=calls, generate=generate, evaluate=evaluate)
    trace = work / "control.json"
    try:
        mode.run(ctx)
    except Exception:
        partial = ctx.finalize(trace, failed=True)
        if report is not None:
            report.update(partial)
        raise
    # Historical recordings called process() directly, before control traces existed.
    historical = "mode" not in cfg and calls.replay and not trace.exists()
    counters = ctx.finalize(None if historical else trace)
    if report is not None:
        report.update(counters)

    # An invalid late decision must not publish packages from an unfinished input.
    for task in rows:
        status = task["status"]
        if status != "rejected":
            if not calls.replay:
                package_task(task, work / status, frames)
            target = work / status / "tasks" / task["task_id"]
            if not (target / "task.toml").exists():
                raise FileNotFoundError(f"Missing task package: {target}")
            task["package"] = str(target.relative_to(work.parent.parent))
            task["oracle_dry_run"] = "passed"
        stored = work / "tasks" / (task["task_id"] + ".json")
        if calls.replay:
            if read_json(stored) != task:
                raise ValueError(f"Replay mismatch: {task['task_id']}")
        else:
            save_json(stored, task)
    return rows


def run(args, backend=None):
    cfg = configuration(args)
    paths = sources(args)
    cue_bank = read_json(args.reviewed_cues) if args.reviewed_cues else None
    if args.reviewed_cues and (not isinstance(cue_bank, dict) or digest(cue_bank) != cfg["reviewed_cues_digest"]):
        raise ValueError("Expected a stable video-to-cues mapping")
    # A wheel install must never write experiment outputs to site-packages.
    default = (ROOT if (ROOT / "pyproject.toml").is_file() else Path.cwd()) / "artifacts/synthesis"
    if cfg["mode"] != "workflow":
        default = default / cfg["mode"]
    out = (args.out_dir or default).resolve()
    engine = backend or Backend(cfg)
    run_info = {"config": cfg, "versions": versions()}
    archived = PreviousRecordings(out / "items", run_info["versions"]) if args.replay else None
    results, entries, seen = [], [], set()
    requests = hits = 0
    for kind, path in paths:
        path = path.resolve()
        entry = {"source": str(path), "kind": kind}
        entries.append(entry)
        calls = None
        try:
            source, media = read_source(kind, path)
            identity = {"annotation": digest(source) if source is not None else None,
                        "video": file_hash(media) if media else None}
            source_id = digest(identity)
            if source_id in seen:
                entry["status"] = "duplicate"
                continue
            settings = cfg
            key = item_key(source_id, run_info, path)
            if archived is not None and not (out / "items" / key).exists():
                previous = archived.find(source_id, path, cfg)
                if previous:
                    key, settings, entry["replayed_from"] = previous
            work = out / "items" / key
            calls = ModelCalls(work / "calls", engine, settings, args.replay)
            entry["item"] = key
            if not args.replay:
                save_json(work / "source.json", dict(entry, **identity, **run_info))
            if cue_bank is not None and path.stem not in cue_bank:
                raise ValueError(f"No reviewed cues for {path.stem}")
            ann = prepare(source, media, work, calls, settings, cue_bank[path.stem] if cue_bank is not None else None)
            rows = process(ann, work, source_id, calls, settings, report=entry)
            index = work / "task_ids.json"
            ids = [t["task_id"] for t in rows]
            if args.replay:
                if read_json(index) != ids:
                    raise ValueError("Replay produced a different set of questions")
            else:
                save_json(index, ids)
            results.extend(rows)
            if rows:
                entry["status"] = "processed"
            elif entry["generated"]:
                entry["status"] = "no_selection"
            else:
                entry["status"] = "no_relations" if entry["attempted_families"] else "not_attempted"
            entry["candidates"] = len(rows)
            seen.add(source_id)
        except Exception as exc:
            entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
            print(f"{path}: {entry['error']}", file=sys.stderr)
        finally:
            if calls:
                requests += calls.requests
                hits += calls.hits
    summary = {
        "mode": cfg["mode"], "control": cfg["control"], "mode_version": cfg["mode_version"],
        "generated": sum(x.get("generated", 0) for x in entries),
        "submitted": sum(x.get("submitted", 0) for x in entries),
        "agent_steps": sum(x.get("agent_steps", 0) for x in entries),
        "inputs": entries, "errors": sum(x["status"] == "error" for x in entries),
        "model_requests": requests, "recorded_responses_used": hits,
        "candidates": len(results), "by_family": dict(Counter(t["family"] for t in results)),
        "by_status": dict(Counter(t["status"] for t in results)),
    }
    if cfg.get("visual_events"):
        summary.update(initial_passes=sum(t["causal_audit"].get("passed") is True for t in results),
                       confirmation_passes=sum("source_review" in t for t in results),
                       source_review=dict(Counter(t["source_review"] for t in results if "source_review" in t)),
                       incomplete_audits=sum(t.get("confirmation", {}).get("audit", t["causal_audit"]).get("complete") is False
                                             for t in results))
    if args.replay:
        save_json(out / "replay.json", summary)
    else:
        save_json(out / "candidates.jsonl", results, lines=True)
        save_json(out / "summary.json", summary)
    return summary
