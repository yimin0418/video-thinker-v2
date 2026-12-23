"""Exercise the standalone verifier emitted for each supported Harbor task type."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from runtime.export.harbor_exporter import export_harbor_task


ZOOM = Path(__file__).resolve().parents[1] / "runtime/export/zoom_clip.py"


class HarborAnswerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video_uri = "/videos/chef's $HOME (trial).mp4"
        self.evidence = [{"start": 1.25, "end": 3.75, "caption": "Private evidence text."}]

    def export(self, kind, answer, options=None):
        spec = {
            "task_id": "fixture",
            "video_id": "clip",
            "video_uri": self.video_uri,
            "duration_sec": 20.0,
            "task_type": kind,
            "question": "Review the recorded actions.",
            "options": options,
            "answer": answer,
            "certified_evidence_spans": {"s": [[1.25, 3.75]]},
            "oracle_solution": {
                "answer": answer,
                "reasoning": "Private solution text.",
                "evidence": self.evidence,
            },
        }
        self.task = export_harbor_task(spec, self.root, ZOOM)
        self.ws = self.task / "environment/workspace"
        self.reward_dir = self.root / "reward"
        self.env = dict(
            os.environ,
            VT2_WORKSPACE=str(self.ws),
            VT2_REWARD_DIR=str(self.reward_dir),
            VT2_DRY_RUN="1",
            VT2_VERIFIER_JUDGE_URL="",
        )
        prompt = (self.task / "instruction.md").read_text()
        for leaked in ('"answer":', '"start":', "1.25", "3.75", "Private"):
            self.assertNotIn(leaked, prompt)
        self.assertIn(kind, prompt)
        self.run_script("solution/solve.sh")
        viewed = json.loads((self.ws / ".viewed_log.json").read_text())
        self.assertEqual(viewed[0]["video_path"], self.video_uri)
        self.assertEqual(self.score()["e_combined"], 1.0)
        self.assertEqual((self.reward_dir / "reward.txt").read_text().strip(), "1.0")
        return prompt

    def run_script(self, script):
        subprocess.run(["bash", str(self.task / script)], env=self.env, check=True, stdout=subprocess.PIPE)

    def score(self):
        self.run_script("tests/test.sh")
        return json.loads((self.reward_dir / "reward.json").read_text())

    def check_answer(self, answer, correct, valid=True):
        with self.subTest(answer=answer):
            output = {"evidence": self.evidence, "reasoning": "Observed actions.", "answer": answer}
            (self.ws / "output.json").write_text(json.dumps(output))
            metrics = self.score()
            self.assertNotIn("error", metrics)
            self.assertEqual(metrics["format_ok"], float(valid))
            self.assertEqual(metrics["answer_acc"], float(correct))
            self.assertEqual(metrics["reward"], float(correct))

    def test_mcq(self):
        prompt = self.export("mcq", "A", {"A": "Mix", "B": "Pour"})
        self.assertIn("exactly one option letter", prompt)
        self.check_answer(" a ", True)
        self.check_answer("B", False)
        for invalid in ("A or B", "A.", "C", ["A"]):
            self.check_answer(invalid, False, valid=False)

    def test_ordering(self):
        prompt = self.export("ordering", "B,A,C", {"B": "Mix", "A": "Pour", "C": "Bake"})
        self.assertIn("chronological order", prompt)
        self.assertNotIn("B,A,C", prompt)
        self.assertLess(prompt.index("**A**"), prompt.index("**B**"))
        self.check_answer(["B", "A", "C"], True)
        self.check_answer(" b, A, c ", True)
        self.check_answer("A,B,C", False)
        for invalid in ("BAC", "B,A,C or A,B,C", ["B", "A"], ["B", "B", "C"], ["B", 1, "C"]):
            self.check_answer(invalid, False, valid=False)

    def test_counting(self):
        prompt = self.export("counting", 3)
        self.assertIn("non-negative JSON integer", prompt)
        self.assertNotIn("Candidate Options", prompt)
        self.check_answer("3", True)
        self.check_answer(2, False)
        for invalid in (3.0, 3.5, True, -3, "3.0", "3 or 4", "3 times", ["3"]):
            self.check_answer(invalid, False, valid=False)

    def test_zero_is_a_valid_count(self):
        self.export("counting", 0)
        self.check_answer(0, True)
        self.check_answer(False, False, valid=False)
