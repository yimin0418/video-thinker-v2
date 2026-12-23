"""Exercise the opt-in raw video path, standalone replays and model isolation."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from runtime.models.model_calls import read_json, save_json
from workflows.synthesis import DEFAULT_CONFIG, parse_args, run


class GroundedWorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.out = root / "out"
        self.video = root / "cup.mp4"
        self.video.write_bytes(b"video fixture")
        cfg = root / "config.json"
        save_json(cfg, dict(read_json(DEFAULT_CONFIG), sampling={"segments": 2, "frames_per_segment": 1}))
        self.argv = ["--video", str(self.video), "--backend", "http", "--config", str(cfg),
                     "--out-dir", str(self.out), "--grounded"]

    @staticmethod
    def frames(media, timestamps, destination):
        destination.mkdir(parents=True, exist_ok=True)
        image = destination / "sample.jpg"
        image.write_bytes(destination.name.encode("ascii"))
        return [(timestamps[0], image)]

    @staticmethod
    def respond(prompt, frames, sampling):
        payload = json.loads(prompt.rsplit("\n\n", 1)[1])
        if "timestamps_sec" in payload:
            result = {"caption": "A cup is on the table."}
        elif "segments" in payload:
            result = {"entities": [{"id": "e1", "name": "cup", "aliases": ["glass"],
                                    "identity_evidence": "striped handle"}],
                      "tracks": [{"entity_id": "e1", "attribute": "state", "aspect": "contents",
                                  "events": [{"frame": 1, "anchor": "spoon visible", "value": "water"},
                                             {"frame": 2, "anchor": "dish visible", "value": "juice"}]}]}
        elif "tracks" in payload:
            result = {"checks": [{"track": 1, "same_entity": True, "change": "visible",
                                  "values": ["water", "juice"], "reason": "Same handle, new drink."}]}
        elif "groups" in payload:
            result = dict(grounded=True, distinct=True, faithful=True, reason="Two cues.")
        elif "records" in payload:
            result = {"question": "What is in the cup at the spoon and dish cues, in video order?",
                      "foils": ["juice", "water"]}
        else:
            assert set(payload) == {"question", "options"}
            correct = [p.read_bytes() for p in frames] == [b"seg_1", b"seg_2"]
            target = "water → juice" if correct else "juice → water"
            result = {"answer": next(k for k, v in payload["options"].items() if v == target)}
        return json.dumps(result)

    def test_requires_multimodal_backend_and_raw_source(self):
        with redirect_stderr(StringIO()):
            for args in [["--annotation", "x", "--backend", "http"], ["--video", "x"]]:
                with self.assertRaises(SystemExit):
                    parse_args([*args, "--grounded"])
            manifest = self.video.with_suffix(".jsonl")
            annotation = self.video.with_suffix(".json")
            save_json(annotation, {})
            save_json(manifest, [{"annotation_path": str(annotation)}], lines=True)
            result = run(parse_args(["--manifest", str(manifest), *self.argv[2:]]))
            self.assertEqual(result["errors"], 1)
            self.assertIn("requires raw video", result["inputs"][0]["error"])
            self.assertEqual(result["model_requests"], 0)

    def test_agent_authors_only_on_demand_and_replays_each_family(self):
        choices = iter([
            dict(action="generate", family="object_tracking"),
            dict(action="generate", family="state_change"),
            dict(action="submit", id="c1"),
            dict(action="finish"),
        ])
        stages = []

        def reply(prompt, frames, sampling):
            state = json.loads(prompt.rsplit("\n\n", 1)[1])
            if state.get("mode") == "agent":
                self.assertNotIn("conditional_count", state["remaining_families"])
                action = next(choices)
                stages.append(action.get("family", action["action"]))
                if action["action"] == "finish":
                    self.assertEqual(state["feedback"][0]["status"], "review")
                return json.dumps(action)
            if "records" in state and "groups" not in state:
                stages.append("author")
            return self.respond(prompt, frames, sampling)

        backend = Mock()
        backend.generate.side_effect = reply
        args = [*self.argv, "--mode", "agent"]
        with patch("runtime.video.extraction.probe_duration", return_value=4), \
                patch("runtime.video.extraction.extract_frames_at_timestamps", side_effect=self.frames):
            result = run(parse_args(args), backend=backend)
        self.assertEqual(result["errors"], 0, result)
        self.assertEqual(stages, ["object_tracking", "state_change", "author", "submit", "finish"])
        self.assertEqual(result["by_status"], {"review": 1})
        logs = self.out / "items" / result["inputs"][0]["item"] / "authoring"
        self.assertEqual(read_json(logs / "object_tracking.json"), [])
        self.assertEqual(len(read_json(logs / "state_change.json")), 1)
        replay = run(parse_args([*args, "--replay"]), backend=backend)
        self.assertEqual((replay["errors"], replay["model_requests"]), (0, 0))

    def test_complete_run_and_offline_replay_rejects_edited_draft(self):
        backend = Mock()
        backend.generate.side_effect = self.respond
        with patch("runtime.video.extraction.probe_duration", return_value=4), \
                patch("runtime.video.extraction.extract_frames_at_timestamps", side_effect=self.frames):
            summary = run(parse_args(self.argv), backend=backend)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["by_status"], {"review": 1})
        self.assertEqual(summary["model_requests"], 38)
        task = json.loads((self.out / "candidates.jsonl").read_text())
        self.assertEqual(task["relation"]["source_frames"], [1, 2])
        self.assertEqual(task["options"][task["answer"]], "water → juice")
        self.assertEqual(task["route"], "unrouted")
        backend.generate.side_effect = AssertionError("offline replay used the network")
        replay_args = parse_args([*self.argv, "--replay"])
        replay = run(replay_args, backend=backend)
        self.assertEqual(replay["errors"], 0)
        self.assertEqual(replay["model_requests"], 0)
        self.assertEqual(replay["recorded_responses_used"], 34)
        log = next(self.out.glob("items/*/authoring.json"))
        self.assertEqual(read_json(log)[0]["reason"], "sent_to_audit")
        save_json(log, [])
        with redirect_stderr(StringIO()):
            replay = run(replay_args, backend=backend)
        self.assertEqual(replay["errors"], 1)
        self.assertIn("different drafts", replay["inputs"][0]["error"])
