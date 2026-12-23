"""Generate video questions through a registered controller and common verification pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from runtime.model_calls import (
    Backend,
    ModelCalls,
    digest,
    file_hash,
    read_json,
    save_json,
)
from runtime.tools.authoring import author_candidates
from runtime.tools.changes import change_candidates
from runtime.tools.extraction import enrich_annotation, extract_annotation
from runtime.tools.graph_builder import build_video_reasoning_graph
from runtime.tools.locate import locate
from runtime.tools.media import extract_frames_at_timestamps, probe_duration
from runtime.tools.onset import extract_visual_events
from runtime.tools.relations import FAMILIES, build_candidates
from runtime.tools.triples import triple_candidates
from workflows.audit import audit_candidate
from workflows.checked_audit import checked_audit
from workflows.confirmation import confirm
from workflows.control import ControlContext, DEFAULT_AGENT_STEPS, MAX_AGENT_STEPS, validate_steps
from workflows.export import make_task, package_task
from workflows.modes import get_mode, list_modes

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/synthesis.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = list_modes()
    catalog = [dict(name=m.name, control=m.control, uses_agent=m.uses_agent,
                    version=m.version, description=m.description) for m in modes]
    parser.add_argument("--list-modes", action="version", version=json.dumps(catalog, indent=2, ensure_ascii=False),
                        help="List registered controllers as JSON and exit")
    parser.add_argument("--mode", choices=[m.name for m in modes],
                        help="Synthesis controller (default: workflow). Overrides config mode.")
    parser.add_argument("--agent-steps", type=int,
                        help=f"Max controller decisions per input, 1..{MAX_AGENT_STEPS} (default: {DEFAULT_AGENT_STEPS})")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--annotation", type=Path, help="JSON with segments and optional observations")
    source.add_argument("--video", type=Path)
    source.add_argument("--media-dir", type=Path, help="Sorted MP4 files")
    source.add_argument("--manifest", type=Path, help="JSONL with annotation_path or video_uri")
    parser.add_argument("--limit", type=int, help="Maximum number of inputs, not questions")
    parser.add_argument("--out-dir", type=Path,
                        help="Output directory (default: artifacts/synthesis, with a subdir for other modes)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--backend", choices=("offline", "vllm", "http"), default="offline")
    parser.add_argument("--model", default="Qwen3-VL-8B-Instruct", help="Model name or local model directory")
    parser.add_argument("--revision", default="", help="Weights revision for cache isolation")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--tp", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--grounded", action="store_true",
                      help="Check entity tracks and write questions using the sampled video frames")
    mode.add_argument("--visual-events", action="store_true",
                      help="Locate distinctive moments with dense probes and compare their timing")
    parser.add_argument("--event-sampling", choices=("contrast", "uniform"),
                        help="Choose visually distinct pictures (default) or equally spaced pictures")
    parser.add_argument("--locate-evidence", action="store_true",
                        help="After confirmation, find clearer source shots inside each evidence interval")
    parser.add_argument("--group-views", action="store_true", help="Disclose unordered pairs for four-view questions")
    parser.add_argument("--event-size", choices=(3, 4), type=int,
                        help="Order four views from two changes, or a change and a separate view")
    parser.add_argument("--reviewed-cues", type=Path, help="Optional video- and frame-bound cue JSON")
    parser.add_argument("--no-audit", action="store_true", help="Drafts only, skip the blind audit")
    parser.add_argument("--replay", action="store_true", help="Forbid fresh model requests")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if (args.grounded or args.visual_events) and (args.annotation or args.backend == "offline"):
        parser.error("Visual extraction requires raw video and --backend http or vllm")
    if args.locate_evidence and (not args.visual_events or args.no_audit):
        parser.error("--locate-evidence needs --visual-events with both audits enabled")
    if args.group_views and args.event_size == 3:
        parser.error("--group-views requires four views")
    if (args.group_views or args.event_sampling or args.event_size or args.reviewed_cues) and not args.visual_events:
        parser.error("Event options require --visual-events")
    return args


def configuration(args):
    endpoint = urlsplit(args.base_url)
    if endpoint.username is not None or endpoint.query or endpoint.fragment:
        raise ValueError("Use VT2_API_KEY for credentials. The endpoint is stored with the run.")
    cfg = read_json(args.config)
    valid = read_json(DEFAULT_CONFIG)
    optional = {"mode", "agent_steps"}
    if (not isinstance(cfg, dict) or set(cfg) - optional != set(valid) - optional
            or any(not isinstance(cfg[k], dict) or set(cfg[k]) != set(valid[k]) for k in ("sampling", "audit"))):
        raise ValueError("Config must have the fields shown in configs/synthesis.json")
    controller = get_mode(args.mode or cfg.get("mode", "workflow"))
    cfg.update(mode=controller.name, mode_version=controller.version, control=controller.control)
    if controller.uses_agent:
        if args.backend == "offline":
            raise ValueError(f"--mode {controller.name} requires --backend http or vllm, including for replay")
        steps = args.agent_steps if args.agent_steps is not None else cfg.get("agent_steps", DEFAULT_AGENT_STEPS)
        cfg["agent_steps"] = validate_steps(steps)
    elif args.agent_steps is not None or (args.mode is None and "agent_steps" in cfg):
        raise ValueError("agent_steps requires an agent-enabled mode")
    else:
        cfg.pop("agent_steps", None)
    families = cfg["families"]
    if not isinstance(families, list) or not families or any(f not in FAMILIES for f in families):
        raise ValueError(f"Choose families from {FAMILIES}")
    for value in [args.tp, cfg["max_per_family"], cfg["audit"]["trials"], *cfg["sampling"].values()]:
        if type(value) is not int or value < 1:
            raise ValueError("Counts must be positive integers")
    if type(cfg["seed"]) is not int or type(cfg["retries"]) is not int or cfg["retries"] < 0:
        raise ValueError("Expected integer seed and nonnegative integer retries")
    if cfg["audit"]["trials"] % 4 or not 0 <= cfg["audit_temperature"] <= 2:
        raise ValueError("Need a multiple of four trials and valid audit_temperature")
    for key, value in cfg["audit"].items():
        if key != "trials" and not 0 <= value <= 1:
            raise ValueError(f"Invalid audit threshold: {key}")
    cfg.update(backend=args.backend, model=args.model, revision=args.revision, tp=args.tp,
               base_url=args.base_url, screen=not args.no_audit and args.backend != "offline")
    if args.grounded:
        if set(families) == {"conditional_count"}:
            raise ValueError("--grounded needs at least one family other than conditional_count")
        cfg["grounded"] = True
    if args.visual_events:
        if "temporal_order" not in families or cfg["sampling"]["segments"] < 3:
            raise ValueError("--visual-events requires temporal_order and at least three segments")
        if cfg["sampling"]["frames_per_segment"] != 3:
            raise ValueError("--visual-events expects three frames per segment")
        cfg.update(
            visual_events=True,
            group_views=args.group_views,
            locate_evidence=args.locate_evidence,
            event_sampling=args.event_sampling or "contrast",
            event_size=args.event_size or 4,
        )
        if args.reviewed_cues:
            cfg["reviewed_cues_digest"] = digest(read_json(args.reviewed_cues))
    return cfg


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
                path = ROOT / path if not relative.exists() and (ROOT / path).exists() else relative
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
    if "mode" in cfg or not calls.replay or trace.exists():
        counters = ctx.finalize(trace)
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
    default = ROOT / "artifacts/synthesis"
    if cfg["mode"] != "workflow":
        default = default / cfg["mode"]
    out = (args.out_dir or default).resolve()
    engine = backend or Backend(cfg)
    versions = {str(p.relative_to(ROOT)): file_hash(p) for pattern in
                ("prompts/*.txt", "runtime/**/*.py", "workflows/*.py")
                for p in sorted(ROOT.glob(pattern))}
    run_info = {"config": cfg, "versions": versions}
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
            key = digest([source_id, run_info, str(path)])[:24]
            work = out / "items" / key
            calls = ModelCalls(work / "calls", engine, cfg, args.replay)
            entry["item"] = key
            if not args.replay:
                save_json(work / "source.json", dict(entry, **identity, **run_info))
            if cue_bank is not None and path.stem not in cue_bank:
                raise ValueError(f"No reviewed cues for {path.stem}")
            ann = prepare(source, media, work, calls, cfg, cue_bank[path.stem] if cue_bank is not None else None)
            rows = process(ann, work, source_id, calls, cfg, report=entry)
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


def main(argv=None):
    args = parse_args(argv)
    try:
        info = run(args)
    except (ValueError, OSError) as exc:
        print(f"Synthesis error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return int(info["errors"] > 0)


if __name__ == "__main__":
    sys.exit(main())
