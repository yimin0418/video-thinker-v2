"""Derive evidence and materialize isolated Harbor packages for review."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from runtime.model_calls import digest, read_json, save_json
from runtime.tools.graph_builder import certified_evidence_spans, induced_temporal_signature
from runtime.tools.harbor_exporter import export_harbor_task


ZOOM = Path(__file__).resolve().parents[1] / "runtime/tools/zoom_clip.py"


def make_task(candidate, graph, source_id, video_uri):
    slots = candidate["slot_ids"]
    nodes = {n["id"]: n for n in graph["canonical_nodes"]}
    spans = certified_evidence_spans(graph, slots)
    evidence = []
    for slot in slots:
        # The exporter expects one prediction per fact, even with equivalent intervals.
        start, end = next(iv for iv in spans[slot] if iv[0] <= nodes[slot]["intervals"][0][0] < iv[1])
        evidence.append({"start": start, "end": end, "caption": nodes[slot]["caption"]})
    return {
        **candidate,
        "task_id": "vt2_" + digest([source_id, candidate])[:20],
        "video_id": graph["video_id"], "video_uri": video_uri,
        "duration_sec": graph["duration_sec"], "route": "unrouted",
        "capability_tags": [candidate["family"], "multi_segment"],
        "temporal_signature": induced_temporal_signature(graph, slots),
        # Existing Harbor field name denotes target spans, not an audit verdict.
        "certified_evidence_spans": spans,
        "evidence_captions": {s: nodes[s]["caption"] for s in slots},
        "oracle_solution": {"evidence": evidence, "answer": candidate["answer"],
                            "reasoning": candidate["rationale"]},
    }


def package_task(task: dict, directory: Path, frames):
    """Exercise the generated scripts with a dry-run oracle, without publishing tasks."""
    count = min(len(frames), 16)
    samples = [frames[int(i * len(frames) / count)] for i in range(count)]
    spec = dict(task, num_overview_frames=count)
    video_path = Path(task["video_uri"])
    if video_path.is_absolute():
        spec["video_uri"] = "/mnt/videos_ro/" + video_path.name
    package = export_harbor_task(spec, directory, ZOOM)
    workspace = package / "environment/workspace"
    overview = workspace / "overview"
    manifest = read_json(overview / "manifest.json")
    manifest["frame_timestamps_sec"] = [ts for ts, _ in samples]
    manifest["files"] = []
    for i, (_, path) in enumerate(samples):
        name = f"frame_{i:03d}.jpg"
        shutil.copyfile(path, overview / name)
        manifest["files"].append(name)
    save_json(overview / "manifest.json", manifest)
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "workspace"
        rewards = Path(tmp) / "rewards"
        shutil.copytree(workspace, ws)
        env = dict(os.environ, VT2_WORKSPACE=str(ws), VT2_REWARD_DIR=str(rewards),
                   VT2_DRY_RUN="1", VT2_VERIFIER_JUDGE_URL="")
        for script in ("solution/solve.sh", "tests/test.sh"):
            subprocess.run(["bash", str(package / script)], env=env, check=True,
                           stdout=subprocess.DEVNULL, timeout=120)
        reward = read_json(rewards / "reward.json")
        if any(reward.get(k) != 1 for k in ("format_ok", "answer_acc", "span_f1", "vis_ok")):
            raise ValueError(f"Oracle packaging check failed for {task['task_id']}: {reward}")
    return package
