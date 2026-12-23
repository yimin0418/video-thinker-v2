"""Exercise the synthesis controllers, task export and offline replay together."""
from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

from runtime.models.model_calls import read_json, save_json
from runtime.reasoning.relations import FAMILIES
from workflows.synthesis import DEFAULT_CONFIG, ROOT, parse_args, run


FIXTURE = ROOT / "examples/annotations/relations_fixture.json"
INSPECT = {"action": "inspect", "event_id": "ev_1"}
GENERATE = {"action": "generate", "family": "state_change"}
SUBMIT = {"action": "submit", "id": "c1"}
SELECT = {"action": "select", "ids": ["c3", "c1"]}
FINISH = {"action": "finish"}


class ExecutionModeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.source = FIXTURE
        self.config = self.root / "config.json"
        save_json(self.config, dict(read_json(DEFAULT_CONFIG), retries=0))

    def run_job(self, *args, actions=()):
        client = Mock()
        client.generate.side_effect = [json.dumps(a) for a in actions]
        options = parse_args(["--annotation", str(self.source), "--backend", "http",
                              "--config", str(self.config), "--out-dir", str(self.out), *args])
        # The runner also prints per-input validation errors to stderr.
        with redirect_stderr(StringIO()):
            result = run(options, backend=client)
        self.assertEqual(client.generate.call_count, len(actions), result)
        self.assertEqual(result["model_requests"], len(actions))
        self.prompts = [json.loads(call.args[0].rsplit("\n\n", 1)[-1])
                        for call in client.generate.call_args_list]
        return result

    def rows(self):
        return [json.loads(line) for line in (self.out / "candidates.jsonl").read_text().splitlines()]

    def item(self, result):
        self.assertEqual(result["errors"], 0, result)
        return self.out / "items" / result["inputs"][0]["item"]

    def test_default_workflow_and_hybrid_selection_share_tasks_but_not_cache(self):
        workflow = self.run_job()
        self.assertEqual(workflow["mode"], "workflow")
        self.assertEqual((workflow["generated"], workflow["agent_steps"]), (5, 0))
        self.assertEqual(workflow["by_family"], dict.fromkeys(FAMILIES, 1))
        originals = {row["family"]: row for row in self.rows()}
        explicit = self.run_job("--mode", "workflow", "--replay")
        self.assertEqual(self.item(explicit), self.item(workflow))
        self.assertEqual(explicit["by_family"], workflow["by_family"])

        args = ("--mode", "hybrid", "--agent-steps", "4")
        hybrid = self.run_job(*args, actions=[INSPECT, SELECT])
        self.assertEqual(hybrid["mode"], "hybrid")
        self.assertEqual((hybrid["generated"], hybrid["agent_steps"]), (5, 2))
        self.assertNotEqual(self.item(hybrid), self.item(workflow))
        self.assertEqual(read_json(self.item(hybrid) / "control.json")["decisions"], [INSPECT, SELECT])
        before, after = self.prompts
        choices = {c["id"]: c["family"] for c in before["candidates"]}
        self.assertCountEqual(choices.values(), FAMILIES)
        self.assertEqual(after["inspections"][0]["id"], "ev_1")
        self.assertEqual(after["candidates"], before["candidates"])
        self.assertEqual(hybrid["by_status"], {"draft": 2})
        self.assertEqual([row["task_id"] for row in self.rows()],
                         [originals[choices[i]]["task_id"] for i in SELECT["ids"]])
        for row in self.rows():
            self.assertEqual(row["answer"], originals[row["family"]]["answer"])
            self.assertIsNone(row["causal_audit"]["passed"])
            self.assertTrue((self.out / row["package"] / "task.toml").is_file())

        agent = self.run_job("--mode", "agent", "--agent-steps", "4", actions=[FINISH])
        self.assertNotEqual(self.item(agent), self.item(hybrid))
        self.assertEqual(agent["candidates"], 0)
        self.assertEqual(agent["inputs"][0]["status"], "not_attempted")
        self.assertEqual(agent["inputs"][0]["attempted_families"], [])
        self.assertFalse(self.rows())
        replay = self.run_job(*args, "--replay")
        self.assertEqual(self.item(replay), self.item(hybrid))
        self.assertEqual(replay["recorded_responses_used"], 2)
        self.assertEqual(replay["by_family"], hybrid["by_family"])
        self.assertEqual(read_json(self.out / "summary.json"), agent)

    def test_hybrid_can_decline_all_and_skips_decisions_for_empty_pools(self):
        args = ("--mode", "hybrid")
        declined = self.run_job(*args, actions=[dict(SELECT, ids=[])])
        self.assertEqual(declined["inputs"][0]["status"], "no_selection")
        self.assertEqual(read_json(self.item(declined) / "control.json")["stop_reason"], "selected")
        self.assertFalse(self.rows())
        self.source = self.root / "empty.json"
        save_json(self.source, dict(read_json(FIXTURE), observations=[]))
        empty = self.run_job(*args)
        self.assertEqual(empty["inputs"][0]["status"], "no_relations")
        self.assertEqual(read_json(self.item(empty) / "control.json")["stop_reason"], "no_candidates")
        self.assertFalse(self.rows())

    def test_agent_gets_submission_feedback_and_can_abandon_the_next_draft(self):
        actions = [GENERATE, SUBMIT, {"action": "generate", "family": "conditional_count"}, FINISH]
        args = ("--mode", "agent", "--agent-steps", "6")
        result = self.run_job(*args, actions=actions)
        self.assertEqual(result["mode"], "agent")
        self.assertEqual((result["generated"], result["agent_steps"]), (2, 4))
        control = read_json(self.item(result) / "control.json")
        self.assertEqual(control["stop_reason"], "finished")
        self.assertEqual(control["decisions"], actions)
        initial, generated, submitted, last = self.prompts
        self.assertEqual(initial["candidates"], [])
        candidate, = generated["candidates"]
        self.assertEqual((candidate["id"], candidate["family"]), ("c1", "state_change"))
        self.assertNotIn("answer", candidate)
        self.assertNotIn("rationale", candidate)
        self.assertEqual(submitted["candidates"], [])
        feedback, = submitted["feedback"]
        self.assertEqual((feedback["id"], feedback["status"]), ("c1", "draft"))
        self.assertNotIn("state_change", submitted["remaining_families"])
        self.assertEqual(last["candidates"][0]["family"], "conditional_count")
        # Include the missed attempt too. Showing just scoring attempts discloses the count.
        self.assertEqual(len(last["candidates"][0]["slot_ids"]), 3)
        self.assertEqual(result["by_family"], {"state_change": 1})
        row, = self.rows()
        self.assertEqual(row["options"][row["answer"]], "amber, then green")
        replay = self.run_job(*args, "--replay")
        self.assertEqual(replay["errors"], 0)
        self.assertEqual(replay["recorded_responses_used"], len(actions))
        self.assertEqual(replay["by_family"], result["by_family"])

    def test_step_limit_does_not_submit_and_budget_changes_isolate_cache(self):
        for mode, action in (("hybrid", INSPECT), ("agent", GENERATE)):
            with self.subTest(mode=mode):
                result = self.run_job("--mode", mode, "--agent-steps", "1", actions=[action])
                item = self.item(result)
                self.assertEqual(read_json(item / "control.json")["stop_reason"], "step_limit")
                self.assertEqual(read_json(item / "task_ids.json"), [])
                self.assertFalse(self.rows())
                self.assertFalse(list(item.glob("*/tasks/*/task.toml")))
                miss = self.run_job("--mode", mode, "--agent-steps", "2", "--replay")
                self.assertEqual(miss["errors"], 1)
                self.assertNotEqual(miss["inputs"][0]["item"], item.name)
        submitted = self.run_job("--mode", "agent", "--agent-steps", "2", actions=[GENERATE, SUBMIT])
        self.assertEqual(read_json(self.item(submitted) / "control.json")["stop_reason"], "step_limit")
        self.assertEqual(submitted["by_family"], {"state_change": 1})

    def test_invalid_actions_cannot_author_or_publish_questions(self):
        cases = [
            ("hybrid", [GENERATE]),
            ("hybrid", [INSPECT, INSPECT]),
            ("hybrid", [dict(SELECT, ids=["c1", "c1"])]),
            ("hybrid", [dict(SELECT, ids=["c1", "c999"])]),
            ("hybrid", [dict(SELECT, answer="A")]),
            ("agent", [{"action": "approve"}]),
            ("agent", [SUBMIT]),
            ("agent", [GENERATE, GENERATE]),
            ("agent", [GENERATE, dict(SUBMIT, answer="A")]),
            ("agent", [GENERATE, SUBMIT, SUBMIT]),
            ("agent", [GENERATE, dict(SELECT, ids=["c1"])]),
        ]
        for i, (mode, actions) in enumerate(cases):
            with self.subTest(mode=mode, actions=actions):
                self.out = self.root / str(i)
                result = self.run_job("--mode", mode, "--agent-steps", str(len(actions)), actions=actions)
                self.assertEqual(result["errors"], 1, result)
                self.assertFalse(self.rows())
                self.assertFalse(list(self.out.rglob("task.toml")))
                item = self.out / "items" / result["inputs"][0]["item"]
                trace = read_json(item / "control.json")
                self.assertEqual(trace["stop_reason"], "error")
                self.assertEqual(trace["decisions"], actions[:-1])
                self.assertEqual(result["agent_steps"], len(actions) - 1)
                self.assertEqual(result["submitted"], actions[:-1].count(SUBMIT))
                failed, = self.out.glob("items/*/calls/failed/*.json")
                attempt, = read_json(failed)["attempts"]
                self.assertEqual(json.loads(attempt["response"]), actions[-1])
                self.assertIn("error", attempt)

    def test_resume_finishes_failed_input_before_export(self):
        args = ("--mode", "agent")
        failed = self.run_job(*args, actions=[GENERATE, SUBMIT, SUBMIT])
        self.assertEqual((failed["errors"], failed["submitted"], failed["candidates"]), (1, 1, 0))
        self.assertFalse(list(self.out.rglob("task.toml")))
        resumed = self.run_job(*args, actions=[FINISH])
        self.assertEqual(resumed["recorded_responses_used"], 2)
        self.assertEqual(resumed["by_status"], {"draft": 1})
        trace = read_json(self.item(resumed) / "control.json")
        self.assertEqual(trace["stop_reason"], "finished")
        self.assertEqual(trace["decisions"], [GENERATE, SUBMIT, FINISH])
        self.assertEqual(self.run_job(*args, "--replay")["errors"], 0)

    def test_replay_rejects_edited_control_and_valid_but_different_model_decision(self):
        args = ("--mode", "hybrid", "--agent-steps", "2")
        result = self.run_job(*args, actions=[SELECT])
        item = self.item(result)
        path = item / "control.json"
        control = read_json(path)
        save_json(path, dict(control, decisions=[]))
        self.assertEqual(self.run_job(*args, "--replay")["errors"], 1)
        save_json(path, control)
        self.assertEqual(self.run_job(*args, "--replay")["errors"], 0)
        trace, = (item / "calls").glob("*.json")
        record = read_json(trace)
        record["attempts"][-1]["response"] = json.dumps(dict(SELECT, ids=["c1"]))
        save_json(trace, record)
        self.assertEqual(self.run_job(*args, "--replay")["errors"], 1)
        trace.unlink()
        self.assertEqual(self.run_job(*args, "--replay")["errors"], 1)
        self.assertFalse(trace.exists())
        self.assertEqual(read_json(path), control)
        self.assertEqual(read_json(self.out / "summary.json"), result)
