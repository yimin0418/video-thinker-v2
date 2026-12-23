"""CLI options and validated synthesis configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from runtime.models.model_calls import digest, read_json
from runtime.reasoning.relations import FAMILIES
from workflows.base import DEFAULT_AGENT_STEPS, MAX_AGENT_STEPS, validate_steps
from workflows.registry import get_mode, list_modes

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/workflow.json"
# Old project-relative paths work for existing CLI commands. Do not redirect
# user-supplied files that actually exist.
MOVED_FILES = {
    "configs/synthesis.json": "configs/workflow.json",
    "source/seeds_manifest.jsonl": "examples/seeds_manifest.jsonl",
    "source/dense_annotated/demo_cooking_001.json": "examples/annotations/demo_cooking_001.json",
    "source/dense_annotated/relations_fixture.json": "examples/annotations/relations_fixture.json",
}


def input_path(path):
    if path is None or path.exists():
        return path
    absolute = path.resolve()
    for old, new in MOVED_FILES.items():
        if absolute == ROOT / old:
            return ROOT / new
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate video questions using a registered synthesis controller.", formatter_class=argparse.RawDescriptionHelpFormatter)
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
    args.annotation = input_path(args.annotation)
    args.manifest = input_path(args.manifest)
    args.config = input_path(args.config)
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
    # A mode-only preset can reuse the full, validated workflow defaults.
    if isinstance(cfg, dict) and "mode" in cfg and set(cfg) <= optional:
        cfg = {**valid, **cfg}
    if (not isinstance(cfg, dict) or set(cfg) - optional != set(valid) - optional
            or any(not isinstance(cfg[k], dict) or set(cfg[k]) != set(valid[k]) for k in ("sampling", "audit"))):
        raise ValueError("Config must have the fields shown in configs/workflow.json")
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
