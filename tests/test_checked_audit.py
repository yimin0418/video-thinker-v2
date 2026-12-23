"""An exhausted answer is a rejection. Network faults and corrupt traces are errors."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from runtime.models.model_calls import ModelCalls, read_json, save_json
from runtime.evaluation.checked_audit import checked_audit


class CheckedAuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = dict(seed=42, retries=2, audit_temperature=0.4, backend="http")
        self.frames = []
        for idx in (0, 1):
            f = self.root / f"{idx}.jpg"
            f.write_bytes(str(idx).encode())
            self.frames.append((idx + 0.5, f))
        self.task = dict(
            task_id="t",
            task_type="ordering",
            answer="A,B",
            question="Which comes first?",
            certified_evidence_spans={"a": [[0, 1]], "b": [[1, 2]]},
        )
        self.backend = Mock()
        self.client = ModelCalls(self.root / "calls", self.backend, self.cfg, False)

    def screen(self, replay=False):
        client = self.client if not replay else ModelCalls(self.client.directory, None, self.cfg, True)
        return checked_audit(self.task, self.frames, client, dict(trials=4))

    def test_repeated_bad_answers_reject_question_and_replay(self):
        self.backend.generate.side_effect = ['{"answer":"X,Y"}', '{"answer":"B,B"}', "bad reply"]
        verdict = self.screen()
        self.assertFalse(verdict["passed"])
        self.assertFalse(verdict["complete"])
        self.assertEqual(verdict["conditions"], {})
        self.assertEqual(verdict["invalid_trial"], "audit_t_full_0")
        self.assertEqual(self.screen(), verdict)
        self.assertEqual(self.screen(replay=True), verdict)
        self.assertEqual(self.client.requests, 3)
        self.task["question"] = "A different question"
        with self.assertRaises(FileNotFoundError):
            self.screen(replay=True)

    def test_tampered_exhaustion_log_fails_replay(self):
        self.backend.generate.return_value = "[]"
        self.assertFalse(self.screen()["passed"])
        p = next((self.client.directory / "failed").glob("*.json"))
        record = read_json(p)
        record["attempts"][0]["response"] = '{"answer":"B,A"}'
        save_json(p, record)
        with self.assertRaisesRegex(ValueError, "valid response"):
            self.screen(replay=True)
        record["attempts"].pop()
        save_json(p, record)
        with self.assertRaisesRegex(ValueError, "failure record"):
            self.screen(replay=True)

    def test_outage_is_not_an_answer(self):
        self.backend.generate.side_effect = RuntimeError("provider unavailable")
        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            self.screen()
        with self.assertRaises(FileNotFoundError):
            self.screen(replay=True)

    def test_valid_retry_uses_the_real_answer(self):
        self.backend.generate.side_effect = ["not json"] + ['{"answer":"A,B"}'] * 32
        result = self.screen()
        self.assertFalse(result["passed"])
        self.assertEqual(result["full_acc"], 1)
        self.assertIn("text_shortcut", result["failures"])
        self.assertEqual(self.screen(replay=True), result)
