"""Paired audit protocol tests with scripted responses, without model calls."""

import json
import tempfile
import unittest
from pathlib import Path

from runtime.evaluation.audit import audit_candidate


class TestAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.frames = []
        for i in range(6):
            path = Path(tmp.name) / f"private_frame_{i}.jpg"
            path.write_bytes(bytes([i]))
            self.frames.append((i + 0.5, path))
        self.task = {
            "task_id": "private_id", "task_type": "mcq", "family": "state_change",
            "question": "Which states are observed in order?",
            "options": {"A": "on/off", "B": "off/on", "C": "on/on", "D": "off/off"},
            "answer": "B", "rationale": "private explanation",
            "certified_evidence_spans": {"left": [[0, 1], [1, 2]], "right": [[4, 6]]},
        }

    def test_paired_trials_and_views(self):
        prompts, keys = {}, set()

        def ask(key, prompt, paths, validate):
            self.assertNotIn(key, keys)
            keys.add(key)
            self.assertTrue(key.startswith("audit_private_id_"))
            trial = int(key.rsplit("_", 1)[1])
            self.assertEqual(prompts.setdefault(trial, prompt), prompt)
            self.assertNotIn("private", prompt)
            data = json.loads(prompt.split("\n\n")[-1])
            self.assertEqual(set(data), {"question", "options"})
            # This toy solver needs a frame from both slots in chronological order.
            ids = [p.read_bytes()[0] for p in paths]
            solved = 1 in ids and 5 in ids and ids.index(1) < ids.index(5)
            choice = "off/on" if solved else "on/off"
            result = {"answer": next(k for k, v in data["options"].items() if v == choice)}
            validate(result)
            return result

        report = audit_candidate(self.task, self.frames, ask, {})
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(keys), 8 * 4)
        views = report["conditions"]
        self.assertCountEqual([r["expected"] for r in views["full"]["trials"]], "ABCD")
        for name, expected in {
            "text": [], "evidence": [0, 1, 4, 5], "single_1": [1], "single_5": [5],
            "without_left": [2, 3, 4, 5], "without_right": [0, 1, 2, 3],
        }.items():
            self.assertTrue(all(r["frame_indices"] == expected for r in views[name]["trials"]))
        self.assertEqual(report["slot_drops"], {"left": 1.0, "right": 1.0})
        self.assertNotIn("route", report)

    def test_ordering_strict_and_shortcuts(self):
        self.task.update(task_type="ordering", family="temporal_order", options={}, answer="C,B,A")
        self.task["certified_evidence_spans"]["middle"] = [[2, 3]]

        def ask(key, prompt, paths, validate):
            for invalid in ("ABC", "A,A,C", "A,B", "A,B,X", ["A", 2, "C"]):
                with self.assertRaises(ValueError):
                    validate({"answer": invalid})
            result = {"answer": "A,C,B" if "_evidence_" in key else ["C", "B", "A"]}
            validate(result)
            return result

        report = audit_candidate(self.task, self.frames, ask, {})
        self.assertFalse(report["passed"])
        self.assertEqual(report["full_acc"], 1.0)
        self.assertEqual(report["evidence_acc"], 0.0)
        self.assertIn("order_shortcut", report["failures"])
        self.assertIn("insufficient_evidence", report["failures"])
        self.assertIn("text_shortcut", report["failures"])
        self.assertIn("single_frame_shortcut", report["failures"])
        self.assertIn("unnecessary_slot:middle", report["failures"])

    def test_counting_is_exact_and_order_invariant(self):
        self.task.update(task_type="counting", family="conditional_count", options={}, answer=2)

        def ask(key, prompt, paths, validate):
            for invalid in (2.1, 2.0, "2 or 3", "2.1", -1, True, ["2"]):
                with self.assertRaises(ValueError):
                    validate({"answer": invalid})
            # Only the first two trials guess correctly with no images.
            hits = len({p.read_bytes()[0] for p in paths} & {1, 5})
            result = {"answer": "2" if not paths and key.endswith(("_0", "_1")) else hits}
            validate(result)
            return result

        report = audit_candidate(self.task, self.frames, ask, {})
        self.assertTrue(report["passed"])
        self.assertEqual(report["text_only_acc"], 0.5)
        self.assertEqual(report["shuffle_drop"], 0.0)
        self.assertFalse(report["shuffle_required"])

    def test_fail_closed_before_inference(self):
        for slots in ({}, {"a": [[0, 1]], "b": [[7, 9]]}, {"a": [[0, 2]], "b": [[1, 3]]}):
            self.task["certified_evidence_spans"] = slots
            report = audit_candidate(self.task, self.frames, self.fail, {})
            self.assertFalse(report["passed"])
            self.assertTrue(report["failures"])
        self.frames[0][1].unlink()
        self.assertEqual(audit_candidate(self.task, self.frames, self.fail, {})["failures"], ["missing_frames"])
        with self.assertRaises(ValueError):
            audit_candidate(self.task, self.frames, self.fail, {"trials": 3})
