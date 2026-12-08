---
name: video-graph-builder
description: Build a canonicalized Video Reasoning Graph (Allen 13 interval relations + single-step atomic factual entailment DAG) from a video seed and sample non-redundant evidence subsets.
---

# Skill: `video-graph-builder`

## Purpose
Transform flat video event segments into a cycle-free **Video Reasoning Graph** `G = (V_hat, E_temp, E_ent)` that acts as a structured proposal generator for multi-hop video reasoning tasks.

## Inputs
- A seed entry from `source/seeds_manifest.jsonl` (either pre-annotated segments JSON or scene-cut/VLM-extracted segment list).
- Target evidence slot count `k` (default `k = 2` or `3`).

## Step-by-Step Procedure
1. **Pre-check & De-duplication**: Confirm `content_hash` is unique in `source/seeds_manifest.jsonl`. For `raw_long_videos`, run scene segmentation + local VLM dense captioning first to emit `{id, start, end, caption}` segments.
2. **Atomic Factual Entailment Labelling (Single Call)**:
   Evaluate candidate event pairs in a single unified JSON call using the strict atomic checklist:
   - Report `{"specific": u, "general": v}` **only** if observing `u` logically guarantees every atomic fact of `v` (who, action, object, attribute) in at most one unambiguous step.
   - **Exclude** causal likelihood (`holds knife` !=> `cuts vegetables`), temporal precedence, or separate physical occurrences at different timestamps.
   - Report **both** directions when two captions describe the same physical occurrence in different words (the deterministic tool will merge them into one canonical node).
3. **Deterministic Graph Construction & Antichain Sampling**:
   Run the deterministic Python builder (never compute Allen relations or DAG cycles manually):
   ```bash
   python3 -m runtime.tools.graph_builder \
     --input <segment_with_entailment.json> \
     --output <artifacts/video_id_graph.json> \
     --k 3
   ```
4. **Verify Output**: Confirm `canonical_nodes`, `entailment_edges` (direct edges only, no transitive closure), `candidate_non_redundant_subsets`, and `sample_certified_spans` are populated.

## Guardrails
- Do **not** claim pairwise non-entailment alone proves question-level necessity; downstream `three-blind-auditor` must certify visual causal necessity.
- Never apply multi-hop transitive closure on `E_ent` when building `I(s_j)`.
