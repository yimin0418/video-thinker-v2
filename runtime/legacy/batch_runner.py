#!/usr/bin/env python3
"""Legacy pre-annotated graph-only utility.

Use python3 -m workflows.synthesis for question generation from a manifest,
one video, a directory of videos, or a segment annotation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Dict, List

from runtime.reasoning.graph_builder import (
    build_video_reasoning_graph,
    certified_evidence_spans,
    induced_temporal_signature,
    sample_non_redundant_subsets,
)


async def process_seed(
    seed: Dict,
    repo_root: Path,
    out_dir: Path,
    sem: asyncio.Semaphore,
    k: int = 3,
) -> Dict:
    async with sem:
        seed_id = seed["seed_id"]
        src_type = seed["source_type"]
        ann_rel = seed.get("annotation_path")
        if src_type != "dense_annotated" or not ann_rel:
            return {
                "seed_id": seed_id,
                "status": "skipped_needs_pre_extraction",
                "source_type": src_type,
            }

        ann_path = repo_root / ann_rel
        if not ann_path.exists():
            return {"seed_id": seed_id, "status": "missing_annotation", "path": str(ann_path)}

        raw = json.loads(ann_path.read_text(encoding="utf-8"))
        ent_edges = raw.get("entailment_edges") or raw.get("demo_entailment_edges") or []
        graph = build_video_reasoning_graph(
            video_id=raw["video_id"],
            segments=raw["segments"],
            entailment_edges=ent_edges,
            duration_sec=float(raw.get("duration_sec", 0.0)),
        )
        subsets = sample_non_redundant_subsets(graph, k=k)
        graph["candidate_non_redundant_subsets"] = subsets
        if subsets:
            graph["sample_certified_spans"] = certified_evidence_spans(graph, subsets[0])
            graph["sample_temporal_signature"] = induced_temporal_signature(graph, subsets[0])

        out_path = out_dir / f"{seed_id}_graph.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "seed_id": seed_id,
            "status": "graph_built",
            "canonical_nodes": len(graph["canonical_nodes"]),
            "valid_k_subsets": len(subsets),
            "graph_path": str(out_path),
        }


async def run_batch(manifest_path: Path, repo_root: Path, out_dir: Path, concurrency: int, k: int) -> List[Dict]:
    seeds = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for seed in seeds:
        name = seed.get("annotation_path")
        if name and (manifest_path.parent / name).is_file():
            seed["annotation_path"] = str((manifest_path.parent / name).resolve())
    sem = asyncio.Semaphore(concurrency)
    tasks = [process_seed(seed, repo_root, out_dir, sem, k=k) for seed in seeds]
    return await asyncio.gather(*tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Video-Thinker v2 async batch graph/seed runner.")
    parser.add_argument("--manifest", default="examples/seeds_manifest.jsonl")
    parser.add_argument("--out-dir", default="artifacts/graphs")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if args.manifest == "source/seeds_manifest.jsonl" and not (repo_root / args.manifest).exists():
        args.manifest = "examples/seeds_manifest.jsonl"
    results = asyncio.run(
        run_batch(repo_root / args.manifest, repo_root, repo_root / args.out_dir, args.concurrency, args.k)
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
