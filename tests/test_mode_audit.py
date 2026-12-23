"""Exercise the shared visual audit and replay with scripted controller decisions."""

import json
import unittest
from unittest.mock import Mock

from runtime.models.model_calls import ModelCalls
from workflows.synthesis import process

if __package__:
    from . import test_visual_workflow as visual
else:
    import test_visual_workflow as visual


class ModeAuditTests(unittest.TestCase):
    setUp = visual.ReviewTests.setUp

    def evaluate(self, mode, decide, confirmation_shortcut=False):
        self.cfg.update(mode=mode, agent_steps=8)
        actions, questions = [], set()

        def respond(prompt, images, sampling):
            data = json.loads(prompt.rsplit("\n\n", 1)[1])
            if "question" in data:
                self.assertEqual(set(data), {"question", "options"})
                self.assertNotIn("ev_1", prompt)
                questions.add(data["question"])
                # Answer the text-only control correctly after label rotation.
                if confirmation_shortcut and len(questions) > 1 and not images:
                    images = [path for _, path in self.frames]
            elif "clues" not in data:
                self.assertEqual(data["mode"], mode)
                action = decide(data, images)
                actions.append(action["action"])
                return json.dumps(action)
            return visual.ReviewTests.response(prompt, images, sampling)

        backend = Mock()
        backend.generate.side_effect = respond
        calls = ModelCalls(self.work / "calls", backend, self.cfg, replay=False)
        task, = process(self.ann, self.work, "source_id", calls, self.cfg)
        self.assertTrue(task["causal_audit"]["passed"])
        self.assertEqual(questions, {task["question"], task["confirmation"]["question"]})
        self.assertEqual(len(questions), 2)

        replay = ModelCalls(self.work / "calls", None, self.cfg, replay=True)
        self.assertEqual(process(self.ann, self.work, "source_id", replay, self.cfg), [task])
        self.assertEqual(replay.requests, 0)
        self.assertEqual(replay.hits, calls.requests)
        return task, actions

    def test_hybrid_inspects_then_selects_for_review(self):
        def decide(state, images):
            candidate, = state["candidates"]
            if not state["inspections"]:
                self.assertFalse(images)
                return dict(action="inspect", event_id="ev_1")
            self.assertEqual([p.read_text() for p in images], ["1", "2"])
            return dict(action="select", ids=[candidate["id"]])

        task, actions = self.evaluate("hybrid", decide)
        self.assertIn("inspect", actions)
        self.assertIn("select", actions)
        self.assertTrue(task["confirmation"]["audit"]["passed"])
        self.assertEqual(task["status"], "review")
        self.assertEqual(task["source_review"], "pending")
        self.assertTrue((self.work.parent.parent / task["package"] / "task.toml").is_file())

    def test_agent_submission_cannot_bypass_confirmation(self):
        def decide(state, images):
            if state["feedback"]:
                result = state["feedback"][-1]
                self.assertEqual(result["status"], "rejected")
                self.assertIn("text_shortcut", result["failures"])
                return dict(action="finish")
            if not state["candidates"]:
                return dict(action="generate", family="temporal_order")
            return dict(action="submit", id=state["candidates"][0]["id"])

        task, actions = self.evaluate("agent", decide, confirmation_shortcut=True)
        self.assertIn("generate", actions)
        self.assertIn("submit", actions)
        audit = task["confirmation"]["audit"]
        self.assertFalse(audit["passed"])
        self.assertIn("text_shortcut", audit["failures"])
        self.assertEqual(task["status"], "rejected")
        self.assertNotIn("source_review", task)
        self.assertNotIn("package", task)
        self.assertFalse(list(self.work.rglob("task.toml")))
