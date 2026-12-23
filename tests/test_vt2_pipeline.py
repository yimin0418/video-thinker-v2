#!/usr/bin/env python3
"""End-to-end verification suite for Video-Thinker v2 (source + runtime + Harbor).

Verifies all 4 methodological invariants:
1. Graph Builder: all 13 Allen relations, SCC canonicalization, antichain sampling, certified closure.
2. Anti-Spamming Span-F1: defeats both sliding-window spammer and duplicate-span spammer.
3. Observability Contract: catches out-of-view hallucinated timestamps via .viewed_log.json.
4. Causal Leave-One-Slot-Out + Three-Blind Audit + pass@k Router.
5. Lexicographic Advantage: sign preservation in mixed groups, non-negative all-correct tie-breaker,
   strict muting in all-incorrect groups, and safety bound enforcement.
6. Self-Bootstrapping SFT collector (zero closed-source CoT distillation).
7. Full Harbor Task Export + Oracle CI (solve.sh -> test.sh) + Adversarial rollout rejection.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from runtime.legacy.h200_smoke_runner import balanced_option_permutations, build_symmetric_2x2_mcq
from runtime.legacy.causal_audit import build_ffmpeg_mask_command, evaluate_causal_audit
from runtime.reasoning.graph_builder import (
    ALLEN_RELATIONS,
    allen_relation,
    build_video_reasoning_graph,
    certified_evidence_spans,
    sample_non_redundant_subsets,
)
from runtime.export.harbor_exporter import export_harbor_task
from runtime.training.metrics import (
    check_visibility_contract,
    compute_lexicographic_advantage,
    compute_span_f1,
)
from runtime.training.multimodal_adapter import select_self_bootstrapped_sft_traces


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestVideoThinkerV2Pipeline(unittest.TestCase):
    def test_all_13_allen_relations(self) -> None:
        cases = [
            ((1, 3), (5, 7), "before"),
            ((5, 7), (1, 3), "after"),
            ((1, 3), (3, 6), "meets"),
            ((3, 6), (1, 3), "met-by"),
            ((1, 5), (3, 7), "overlaps"),
            ((3, 7), (1, 5), "overlapped-by"),
            ((2, 4), (1, 6), "during"),
            ((1, 6), (2, 4), "contains"),
            ((1, 3), (1, 6), "starts"),
            ((1, 6), (1, 3), "started-by"),
            ((3, 6), (1, 6), "finishes"),
            ((1, 6), (3, 6), "finished-by"),
            ((2, 5), (2, 5), "equals"),
        ]
        seen = set()
        for u, v, expected in cases:
            got = allen_relation(u, v)
            self.assertEqual(got, expected)
            seen.add(got)
        self.assertEqual(seen, set(ALLEN_RELATIONS))

    def test_graph_canonicalization_and_antichain(self) -> None:
        seed = json.loads((REPO_ROOT / "examples/annotations/demo_cooking_001.json").read_text())
        graph = build_video_reasoning_graph(
            video_id=seed["video_id"],
            segments=seed["segments"],
            entailment_edges=seed["demo_entailment_edges"],
            duration_sec=seed["duration_sec"],
        )
        # 7 raw segments -> 6 canonical nodes (seg_1 & seg_2 merged into ev_1)
        self.assertEqual(len(graph["canonical_nodes"]), 6)
        self.assertEqual(graph["canonical_nodes"][0]["member_segments"], ["seg_1", "seg_2"])
        # Direct entailment ev_3 => ev_4 preserved
        self.assertEqual(graph["entailment_edges"], [{"specific": "ev_3", "general": "ev_4"}])

        # Non-redundant k=3 subsets must exclude any subset containing both ev_3 and ev_4
        subsets = sample_non_redundant_subsets(graph, k=3)
        self.assertEqual(len(subsets), 16)
        for s in subsets:
            self.assertFalse("ev_3" in s and "ev_4" in s)

        # Reflexive certified span closure for general node ev_4 expands to include specific ev_3
        spans = certified_evidence_spans(graph, ["ev_1", "ev_4"])
        self.assertEqual(spans["ev_4"], [[24.0, 34.0]])

    def test_span_f1_defeats_span_spamming(self) -> None:
        certified = [[(10.0, 15.0)], [(40.0, 45.0)]]

        # 1. Honest solver outputs exact 2 spans
        honest = compute_span_f1([(10.0, 15.0), (40.0, 45.0)], certified)
        self.assertEqual(honest["span_f1"], 1.0)
        self.assertEqual(honest["legacy_v1_score"], 1.0)

        # 2. Sliding-window spammer (12 windows across 60s) hacks v1 to 1.0, but collapses under Span-F1!
        spam_windows = [(float(i * 5), float((i + 1) * 5)) for i in range(12)]
        spammer = compute_span_f1(spam_windows, certified)
        self.assertEqual(spammer["legacy_v1_score"], 1.0)
        self.assertLess(spammer["span_f1"], 0.30)
        self.assertAlmostEqual(spammer["e_precision"], 2.0 / 12.0, places=4)

        # 3. Duplicate-span spammer (10 copies of the 2 spans) also defeated by 1-to-1 Hungarian matching!
        dup_spans = [(10.0, 15.0)] * 5 + [(40.0, 45.0)] * 5
        duper = compute_span_f1(dup_spans, certified)
        self.assertEqual(duper["legacy_v1_score"], 1.0)
        self.assertLess(duper["span_f1"], 0.35)

        # 4. Missing 1 required slot -> conjunction min collapses score to 0.0
        missing = compute_span_f1([(10.0, 15.0)], certified)
        self.assertEqual(missing["span_f1"], 0.0)

    def test_visibility_contract_catches_out_of_view_hallucination(self) -> None:
        # Sparse overview frames every 30s (e.g., 0, 30, 60, 90, 120)
        overview_ts = [0.0, 30.0, 60.0, 90.0, 120.0]
        # Agent only inspected [40.0, 46.0] via zoom_clip.py
        viewed_intervals = [(40.0, 46.0)]

        # Valid prediction: cites 41-45 (zoomed) and 59-62 (contains overview frame at 60s)
        valid = check_visibility_contract([(41.0, 45.0), (59.0, 62.0)], viewed_intervals, overview_ts)
        self.assertEqual(valid["vis_ok"], 1.0)
        self.assertEqual(valid["hallucinated_spans"], [])

        # Hallucinated prediction: cites [10.0, 14.0] which sits in unseen blind gap (no overview frame, no zoom)
        halluc = check_visibility_contract([(41.0, 45.0), (10.0, 14.0)], viewed_intervals, overview_ts)
        self.assertEqual(halluc["vis_ok"], 0.0)
        self.assertEqual(halluc["hallucinated_spans"], [[10.0, 14.0]])

    def test_causal_audit_and_routing(self) -> None:
        # Certified medium-difficulty task -> route_rl
        good = evaluate_causal_audit(
            {
                "task_id": "t_rl",
                "full_video_acc": 0.75,
                "text_only_acc": 0.25,
                "single_frame_acc": 0.25,
                "shuffled_frame_acc": 0.30,
                "leave_one_slot_out_acc": {"s1": 0.25, "s2": 0.30},
                "student_pass_rate": 0.50,
            }
        )
        self.assertTrue(good["certified"])
        self.assertEqual(good["route"], "route_rl")

        # Shortcut task where masking slot s2 barely drops accuracy -> reject!
        leaky = evaluate_causal_audit(
            {
                "task_id": "t_leaky",
                "full_video_acc": 0.80,
                "text_only_acc": 0.20,
                "single_frame_acc": 0.25,
                "shuffled_frame_acc": 0.30,
                "leave_one_slot_out_acc": {"s1": 0.25, "s2": 0.75},
                "student_pass_rate": 0.50,
            }
        )
        self.assertFalse(leaky["certified"])
        self.assertEqual(leaky["route"], "reject")

        # Hard certified task (student_pass_rate=0.0) -> route_sft_bootstrap
        hard = evaluate_causal_audit(
            {
                "task_id": "t_hard",
                "full_video_acc": 0.65,
                "text_only_acc": 0.25,
                "single_frame_acc": 0.20,
                "shuffled_frame_acc": 0.25,
                "leave_one_slot_out_acc": {"s1": 0.20, "s2": 0.25},
                "student_pass_rate": 0.0,
            }
        )
        self.assertEqual(hard["route"], "route_sft_bootstrap")

        # Verify ffmpeg masking command synthesis
        cmd = build_ffmpeg_mask_command("in.mp4", "out.mp4", [[2.0, 12.0], [24.0, 34.0]])
        self.assertIn("drawbox=", " ".join(cmd))

    def test_lexicographic_advantage_guarantees(self) -> None:
        # 1. Mixed group (G=8, worst case 7 correct & 1 wrong): sign strictly preserved under lam=0.25
        accs = [1, 1, 1, 1, 1, 1, 1, 0]
        evs = [0.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 1.0]
        res_mixed = compute_lexicographic_advantage(accs, evs, lam=0.25)
        self.assertEqual(res_mixed["regime"], "mixed_sign_preserved")
        for i in range(7):
            self.assertGreater(res_mixed["advantages"][i], 0.0)
        self.assertLess(res_mixed["advantages"][7], 0.0)
        # Better-grounded correct rollout outranks poorly-grounded correct rollout
        self.assertGreater(res_mixed["advantages"][1], res_mixed["advantages"][0])

        # 2. All-correct group: non-negative tie-breaker (fixes ESZK W2!)
        res_all_ok = compute_lexicographic_advantage([1] * 8, [0.2, 0.2, 0.5, 0.5, 0.9, 0.9, 1.0, 1.0], lam=0.25)
        self.assertEqual(res_all_ok["regime"], "all_correct_nonneg_tiebreaker")
        self.assertTrue(all(a >= 0.0 for a in res_all_ok["advantages"]))
        self.assertGreater(res_all_ok["advantages"][-1], res_all_ok["advantages"][0])

        # 3. All-incorrect group: strictly muted to 0.0
        res_all_bad = compute_lexicographic_advantage([0] * 8, [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2], lam=0.25)
        self.assertEqual(res_all_bad["advantages"], [0.0] * 8)

        # 4. Violating lam >= 1/sqrt(G-1) raises ValueError
        with self.assertRaises(ValueError):
            compute_lexicographic_advantage(accs, evs, lam=0.40)

    def test_self_bootstrapping_sft_selector(self) -> None:
        rollouts = [
            {
                "task_id": "t1",
                "trajectory": {"answer": "A"},
                "verifier_reward": {"answer_acc": 1.0, "format_ok": 1.0, "vis_ok": 1.0, "span_f1": 0.92, "e_sem": 0.95},
            },
            {
                "task_id": "t1",
                "trajectory": {"answer": "A"},
                "verifier_reward": {"answer_acc": 1.0, "format_ok": 1.0, "vis_ok": 0.0, "span_f1": 0.95, "e_sem": 0.95},
            },
            {
                "task_id": "t1",
                "trajectory": {"answer": "B"},
                "verifier_reward": {"answer_acc": 0.0, "format_ok": 1.0, "vis_ok": 1.0, "span_f1": 0.95, "e_sem": 0.95},
            },
        ]
        selected = select_self_bootstrapped_sft_traces(rollouts)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["source"], "student_self_bootstrapped")

    def test_end_to_end_harbor_export_and_ci_verification(self) -> None:
        task_spec = json.loads((REPO_ROOT / "examples/fixtures/vt2_demo_cooking_001_q01.json").read_text())
        dataset = tempfile.TemporaryDirectory()
        self.addCleanup(dataset.cleanup)
        dataset_root = Path(dataset.name)
        zoom_src = REPO_ROOT / "runtime/export/zoom_clip.py"
        task_dir = export_harbor_task(task_spec, dataset_root, zoom_src)

        # Verify standard Harbor files exist
        for rel in [
            "task.toml",
            "instruction.md",
            "environment/Dockerfile",
            "environment/workspace/overview/manifest.json",
            "environment/workspace/tools/zoom_clip.py",
            "solution/solve.sh",
            "tests/test.sh",
            "tests/verify.py",
            "tests/ground_truth.json",
        ]:
            self.assertTrue((task_dir / rel).exists(), f"Missing Harbor file: {rel}")

        # 1. Run Oracle CI in isolated temp workspace copy
        with tempfile.TemporaryDirectory() as tmp:
            tmp_ws = Path(tmp) / "workspace"
            tmp_rew = Path(tmp) / "verifier"
            shutil.copytree(task_dir / "environment/workspace", tmp_ws)

            env = os.environ.copy()
            env["VT2_WORKSPACE"] = str(tmp_ws)
            env["VT2_REWARD_DIR"] = str(tmp_rew)
            env["VT2_DRY_RUN"] = "1"

            subprocess.run(["bash", str(task_dir / "solution/solve.sh")], env=env, check=True)
            subprocess.run(["bash", str(task_dir / "tests/test.sh")], env=env, check=True)

            reward_txt = (tmp_rew / "reward.txt").read_text().strip()
            reward_json = json.loads((tmp_rew / "reward.json").read_text())
            self.assertEqual(reward_txt, "1.0")
            self.assertEqual(reward_json["answer_acc"], 1.0)
            self.assertEqual(reward_json["span_f1"], 1.0)
            self.assertEqual(reward_json["vis_ok"], 1.0)
            self.assertEqual(reward_json["e_combined"], 1.0)
            self.assertEqual(reward_json["zoom_calls"], 3)

        # 2. Adversarial check directly against exported Harbor test.sh:
        #    Agent answers right, but fabricates an UNSEEN interval [56.0, 58.0] (overview frames are at 55.0 & 60.0)!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_ws = Path(tmp) / "workspace"
            tmp_rew = Path(tmp) / "verifier"
            shutil.copytree(task_dir / "environment/workspace", tmp_ws)

            bad_out = {
                "evidence": [
                    {"start": 2.0, "end": 12.0, "caption": "Eggs and flour whisked."},
                    {"start": 24.0, "end": 34.0, "caption": "Butter folded into batter."},
                    {"start": 56.0, "end": 58.0, "caption": "Hallucinated unseen moment in blind gap!"},
                ],
                "reasoning": "Guessed option A while fabricating an unseen interval.",
                "answer": "A",
            }
            (tmp_ws / "output.json").write_text(json.dumps(bad_out), encoding="utf-8")

            env = os.environ.copy()
            env["VT2_WORKSPACE"] = str(tmp_ws)
            env["VT2_REWARD_DIR"] = str(tmp_rew)
            subprocess.run(["bash", str(task_dir / "tests/test.sh")], env=env, check=True)

            bad_reward = json.loads((tmp_rew / "reward.json").read_text())
            self.assertEqual(bad_reward["answer_acc"], 1.0)
            self.assertEqual(bad_reward["vis_ok"], 0.0)
            self.assertEqual(bad_reward["hallucinated_spans"], [[56.0, 58.0]])
            self.assertEqual(bad_reward["e_combined"], 0.0)

    def test_symmetric_2x2_mcq_and_balanced_permutations(self) -> None:
        q, opts, gt = build_symmetric_2x2_mcq(
            fact_1="a yellow lemon is held near a wok",
            foil_1="a green lime is held near a pot",
            fact_2="cooked noodles move into a black plate",
            foil_2="cooked rice moves into a white bowl",
            question="Which option matches two details visible in the video?",
            seed_key="unit_test_vid",
        )
        self.assertEqual(set(opts.keys()), {"A", "B", "C", "D"})
        self.assertIn("yellow lemon", opts[gt])
        self.assertIn("black plate", opts[gt])
        # Strict 2:2 clause frequency balance eliminates text-only plurality voting
        all_vals = list(opts.values())
        self.assertEqual(sum("yellow lemon" in v for v in all_vals), 2)
        self.assertEqual(sum("green lime" in v for v in all_vals), 2)
        self.assertEqual(sum("black plate" in v for v in all_vals), 2)
        self.assertEqual(sum("white bowl" in v for v in all_vals), 2)

        # Balanced permutations place GT on A, B, C, D exactly twice each across 8 trials
        trials = balanced_option_permutations(opts, gt, num_trials=8, seed=7)
        self.assertEqual(len(trials), 8)
        counts = {letter: sum(exp == letter for _, exp in trials) for letter in ("A", "B", "C", "D")}
        self.assertEqual(counts, {"A": 2, "B": 2, "C": 2, "D": 2})


if __name__ == "__main__":
    unittest.main()
