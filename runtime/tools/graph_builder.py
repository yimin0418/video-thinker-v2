#!/usr/bin/env python3
"""Video Reasoning Graph builder: deterministic Allen's 13 interval relations,
mutual-entailment canonicalization (cycle-free DAG), antichain evidence sampling,
and certified equivalent-span closure.

Pure Python 3.9+ standard library implementation.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple


ALLEN_RELATIONS = (
    "before",
    "after",
    "meets",
    "met-by",
    "overlaps",
    "overlapped-by",
    "during",
    "contains",
    "starts",
    "started-by",
    "finishes",
    "finished-by",
    "equals",
)


def allen_relation(
    u: Tuple[float, float], v: Tuple[float, float], eps: float = 1e-6
) -> str:
    """Return one of Allen's 13 mutually exclusive qualitative interval relations."""
    su, eu = float(u[0]), float(u[1])
    sv, ev = float(v[0]), float(v[1])
    if su >= eu or sv >= ev:
        raise ValueError(f"Invalid intervals (require start < end): u={u}, v={v}")

    def eq(a: float, b: float) -> bool:
        return abs(a - b) <= eps

    if eq(su, sv) and eq(eu, ev):
        return "equals"
    if eu < sv - eps:
        return "before"
    if su > ev + eps:
        return "after"
    if eq(eu, sv):
        return "meets"
    if eq(su, ev):
        return "met-by"
    if eq(su, sv) and eu < ev - eps:
        return "starts"
    if eq(su, sv) and eu > ev + eps:
        return "started-by"
    if su > sv + eps and eq(eu, ev):
        return "finishes"
    if su < sv - eps and eq(eu, ev):
        return "finished-by"
    if su > sv + eps and eu < ev - eps:
        return "during"
    if su < sv - eps and eu > ev + eps:
        return "contains"
    if su < sv - eps and sv < eu - eps and eu < ev - eps:
        return "overlaps"
    if sv < su - eps and su < ev - eps and ev < eu - eps:
        return "overlapped-by"
    raise RuntimeError(f"Unclassified interval pair: u={u}, v={v}")


def merge_intervals(intervals: Sequence[Tuple[float, float]], eps: float = 1e-6) -> List[List[float]]:
    """Merge overlapping or touching intervals into sorted disjoint spans."""
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals)
    merged: List[List[float]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + eps:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _tarjan_scc(nodes: Sequence[str], adj: Dict[str, Set[str]]) -> List[List[str]]:
    """Tarjan's strongly connected components algorithm to guarantee a cycle-free DAG."""
    index = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    stack: List[str] = []
    on_stack: Set[str] = set()
    sccs: List[List[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj.get(v, set())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(sorted(comp))

    for node in nodes:
        if node not in indices:
            strongconnect(node)
    return sccs


def build_video_reasoning_graph(
    video_id: str,
    segments: Sequence[Dict],
    entailment_edges: Sequence[Dict],
    duration_sec: float = 0.0,
) -> Dict:
    """Build canonicalized Video Reasoning Graph G = (V_hat, E_temp, E_ent).

    - Collapses mutually entailing events (and any entailment cycles) into canonical nodes.
    - Computes deterministic Allen temporal relations over canonical bounding intervals.
    - Retains direct (non-transitive) propositional entailment edges on canonical nodes.
    """
    seg_map: Dict[str, Dict] = {s["id"]: s for s in segments}
    node_ids = [s["id"] for s in segments]

    raw_adj: Dict[str, Set[str]] = {nid: set() for nid in node_ids}
    for edge in entailment_edges:
        u, v = edge["specific"], edge["general"]
        if u in seg_map and v in seg_map and u != v:
            raw_adj[u].add(v)

    sccs = _tarjan_scc(node_ids, raw_adj)
    # Deterministic ordering by earliest start timestamp
    sccs.sort(key=lambda comp: (min(seg_map[x]["start"] for x in comp), comp[0]))

    raw_to_canon: Dict[str, str] = {}
    canonical_nodes: List[Dict] = []
    for idx, comp in enumerate(sccs, start=1):
        cid = f"ev_{idx}"
        for raw_id in comp:
            raw_to_canon[raw_id] = cid
        phys_intervals = merge_intervals([(seg_map[x]["start"], seg_map[x]["end"]) for x in comp])
        span_start = min(iv[0] for iv in phys_intervals)
        span_end = max(iv[1] for iv in phys_intervals)
        # Keep the longest (most specific) caption as primary representative
        rep_caption = max((seg_map[x]["caption"] for x in comp), key=len)
        canonical_nodes.append(
            {
                "id": cid,
                "member_segments": comp,
                "intervals": phys_intervals,
                "bounding_interval": [span_start, span_end],
                "caption": rep_caption,
                "member_captions": [seg_map[x]["caption"] for x in comp],
            }
        )

    # Canonical directed entailment DAG (direct edges only, no transitive closure)
    canon_ent_edges_set: Set[Tuple[str, str]] = set()
    for edge in entailment_edges:
        u_raw, v_raw = edge["specific"], edge["general"]
        if u_raw in raw_to_canon and v_raw in raw_to_canon:
            u_c, v_c = raw_to_canon[u_raw], raw_to_canon[v_raw]
            if u_c != v_c:
                canon_ent_edges_set.add((u_c, v_c))

    canon_ent_edges = [
        {"specific": u, "general": v} for u, v in sorted(canon_ent_edges_set)
    ]

    # Deterministic pairwise Allen temporal edges
    temp_edges: List[Dict] = []
    for a, b in itertools.combinations(canonical_nodes, 2):
        rel = allen_relation(tuple(a["bounding_interval"]), tuple(b["bounding_interval"]))
        temp_edges.append({"source": a["id"], "target": b["id"], "relation": rel})

    return {
        "video_id": video_id,
        "duration_sec": duration_sec,
        "canonical_nodes": canonical_nodes,
        "entailment_edges": canon_ent_edges,
        "temporal_edges": temp_edges,
    }


def sample_non_redundant_subsets(graph: Dict, k: int) -> List[List[str]]:
    """Return all k-node antichain subsets A where no two nodes entail each other."""
    node_ids = [n["id"] for n in graph["canonical_nodes"]]
    ent_pairs: Set[Tuple[str, str]] = {
        (e["specific"], e["general"]) for e in graph["entailment_edges"]
    }
    valid_subsets: List[List[str]] = []
    for comb in itertools.combinations(node_ids, k):
        redundant = False
        for u, v in itertools.combinations(comb, 2):
            if (u, v) in ent_pairs or (v, u) in ent_pairs:
                redundant = True
                break
        if not redundant:
            valid_subsets.append(list(comb))
    return valid_subsets


def certified_evidence_spans(graph: Dict, evidence_node_ids: Sequence[str]) -> Dict[str, List[List[float]]]:
    """Compute reflexive equivalent-span closure I(s_j) = U_{u => s_j or u = s_j} T(u).

    Does not apply multi-hop transitive closure on E_ent to prevent false-positive drift.
    """
    node_map = {n["id"]: n for n in graph["canonical_nodes"]}
    ent_by_general: Dict[str, List[str]] = {}
    for e in graph["entailment_edges"]:
        ent_by_general.setdefault(e["general"], []).append(e["specific"])

    certified: Dict[str, List[List[float]]] = {}
    for sid in evidence_node_ids:
        intervals: List[Tuple[float, float]] = [
            (iv[0], iv[1]) for iv in node_map[sid]["intervals"]
        ]
        for spec_id in ent_by_general.get(sid, []):
            for iv in node_map[spec_id]["intervals"]:
                intervals.append((iv[0], iv[1]))
        certified[sid] = merge_intervals(intervals)
    return certified


def induced_temporal_signature(graph: Dict, evidence_node_ids: Sequence[str]) -> List[Dict]:
    """Extract pairwise Allen temporal relations among the selected evidence subset."""
    ev_set = set(evidence_node_ids)
    return [
        e
        for e in graph["temporal_edges"]
        if e["source"] in ev_set and e["target"] in ev_set
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Video-Thinker v2 Video Reasoning Graph.")
    parser.add_argument("--input", required=True, help="Path to segment annotation JSON.")
    parser.add_argument("--output", required=True, help="Output path for graph JSON.")
    parser.add_argument("--k", type=int, default=3, help="Evidence subset size k for antichain sampling.")
    args = parser.parse_args()

    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    ent_edges = raw.get("entailment_edges") or raw.get("demo_entailment_edges") or []
    graph = build_video_reasoning_graph(
        video_id=raw["video_id"],
        segments=raw["segments"],
        entailment_edges=ent_edges,
        duration_sec=float(raw.get("duration_sec", 0.0)),
    )
    subsets = sample_non_redundant_subsets(graph, k=args.k)
    graph["candidate_non_redundant_subsets"] = subsets
    if subsets:
        first_subset = subsets[0]
        graph["sample_certified_spans"] = certified_evidence_spans(graph, first_subset)
        graph["sample_temporal_signature"] = induced_temporal_signature(graph, first_subset)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "video_id": graph["video_id"],
                "raw_segments": len(raw["segments"]),
                "canonical_nodes": len(graph["canonical_nodes"]),
                "entailment_edges": len(graph["entailment_edges"]),
                "valid_k_subsets": len(subsets),
                "output": str(out_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
