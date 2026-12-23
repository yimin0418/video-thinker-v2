"""End-to-end workflow tests with controlled model replies and no network."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from runtime.models.model_calls import read_json, save_json
from runtime.legacy.causal_audit import evaluate_causal_audit
from runtime.reasoning.relations import FAMILIES
from runtime.export.zoom_clip import inspect_clip
from workflows.synthesis import DEFAULT_CONFIG, ROOT, parse_args, run


FIXTURE = ROOT / "examples/annotations/relations_fixture.json"


class SynthesisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.demo = self.root / "input.json"
        self.config = self.root / "config.json"
        save_json(self.config, dict(read_json(DEFAULT_CONFIG), sampling={"segments": 2, "frames_per_segment": 1}))
        save_json(self.demo, read_json(FIXTURE))

    def run_job(self, *args, backend=None):
        args = parse_args(["--config", str(self.config), "--out-dir", str(self.out), *args])
        return run(args, backend=backend)

    def rows(self):
        return [json.loads(line) for line in (self.out / "candidates.jsonl").read_text().splitlines()]

    def test_offline_harbor_all_families_and_replay(self):
        args = ("--annotation", str(self.demo))
        with patch("runtime.models.model_calls.Backend.generate", side_effect=AssertionError):
            result = self.run_job(*args)
            self.assertEqual(result["by_status"], {"draft": 5})
            self.assertEqual(result["by_family"], dict.fromkeys(FAMILIES, 1))
            for row in self.rows():
                package = self.out / row["package"]
                self.assertTrue(row["synthetic"])
                self.assertIsNone(row["causal_audit"]["passed"])
                self.assertEqual(row["route"], "unrouted")
                self.assertEqual(row["oracle_dry_run"], "passed")
                self.assertNotIn(row["rationale"], (package / "instruction.md").read_text())
                self.assertEqual(read_json(package / "tests/ground_truth.json")["answer"], row["answer"])
                self.assertFalse((package / "environment/workspace/.viewed_log.json").exists())
            self.assertEqual(self.run_job(*args, "--replay")["candidates"], 5)
            self.assertEqual(self.run_job(*args, "--revision", "new", "--replay")["errors"], 1)
            self.assertEqual(read_json(self.out / "summary.json"), result)
            self.assertEqual(len(self.rows()), 5)

    def test_bad_manifest_entry_does_not_stop_next_input(self):
        source = dict(read_json(FIXTURE), observations=[])
        save_json(self.demo, source)
        manifest = self.root / "inputs.jsonl"
        save_json(manifest, [{"annotation_path": name} for name in ("missing", "input.json", "input.json")],
                  lines=True)
        info = self.run_job("--manifest", str(manifest))
        self.assertEqual([row["status"] for row in info["inputs"]], ["error", "no_relations", "duplicate"])
        self.assertEqual(info["errors"], 1)
        self.assertFalse(self.rows())

    def test_bad_response_retries_and_cache_isolation(self):
        source = read_json(FIXTURE)
        source.pop("observations")
        save_json(self.demo, source)
        args = ("--annotation", str(self.demo), "--backend", "http")
        client = Mock()
        client.generate.side_effect = ["bad", '{"observations":[null]}', '{"observations":[]}']
        first = self.run_job(*args, backend=client)
        self.assertEqual(first["model_requests"], 3)
        self.assertEqual(first["errors"], 0)
        self.assertEqual(self.run_job(*args, backend=client)["model_requests"], 0)
        record = read_json(next(self.out.glob("items/*/calls/*.json")))
        self.assertEqual(len(record["attempts"]), 3)
        client.generate.side_effect = RuntimeError("model unavailable")
        source["segments"][0]["caption"] = "A different visible object."
        save_json(self.demo, source)
        error = self.run_job(*args, backend=client)
        self.assertEqual(error["errors"], 1)
        self.assertNotEqual(first["inputs"][0]["item"], error["inputs"][0]["item"])
        self.assertEqual(error["model_requests"], 3)
        self.assertTrue(list(self.out.glob("items/*/calls/failed/*.json")))

    def test_missing_video_does_not_silently_simulate(self):
        with self.assertRaises(FileNotFoundError):
            inspect_clip(str(self.root / "missing.mp4"), 0, 2, out_dir=str(self.root),
                         audit_log=str(self.root / "log.json"))
        self.assertFalse((self.root / "log.json").exists())

    def test_no_student_score_means_no_training_route(self):
        record = dict(full_video_acc=1.0, text_only_acc=0.0, single_frame_acc=0.0,
                      shuffled_frame_acc=0.0, leave_one_slot_out_acc={"a": 0, "b": 0})
        self.assertEqual(evaluate_causal_audit(record)["route"], "unrouted")
        self.assertEqual(evaluate_causal_audit(dict(record, student_pass_rate=0.1))["route"],
                         "route_sft_bootstrap")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
    def test_media_resume_audit_and_replay(self):
        # Two actual JPEG colors, with a scripted solver for the expected change.
        video = self.root / "colors.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=red:s=64x64:d=2",
                        "-f", "lavfi", "-i", "color=blue:s=64x64:d=2", "-filter_complex",
                        "[0:v][1:v]concat=n=2:v=1:a=0", "-c:v", "mpeg4", str(video)], check=True)
        args = ("--video", str(video), "--backend", "http")
        client = Mock()
        client.generate.side_effect = ['{"caption":"The background is red."}'] + ["invalid"] * 3
        self.assertEqual(self.run_job(*args, backend=client)["errors"], 1)
        by_color = {}

        def generate(prompt, frames, sampling):
            if '"timestamps_sec"' in prompt:
                self.assertIn("seg_2", prompt)
                by_color["blue"] = frames[0].read_bytes()
                return '{"caption":"The background is blue."}'
            if '"observations"' in prompt:
                return json.dumps({"observations": [
                    {"segment_id": "seg_" + str(i), "subject": "background", "aspect": "color",
                     "attribute": "state", "value": color}
                    for i, color in enumerate(("red", "blue"), start=1)], "entailment_edges": []})
            opts = json.loads(prompt.split("\n\n")[-1])["options"]
            correct = len(frames) == 2 and frames[-1].read_bytes() == by_color["blue"]
            choice = "red, then blue" if correct else "blue, then red"
            return json.dumps({"answer": next(k for k, v in opts.items() if v == choice)})

        client.generate.side_effect = generate
        info = self.run_job(*args, backend=client)
        self.assertEqual(info["recorded_responses_used"], 1)
        self.assertEqual(info["by_status"], {"review": 1})
        row, = self.rows()
        self.assertEqual(row["route"], "unrouted")
        self.assertEqual(row["causal_audit"]["slot_drops"], {"ev_1": 1, "ev_2": 1})
        package = self.out / row["package"]
        self.assertIn("/mnt/videos_ro/colors.mp4", (package / "instruction.md").read_text())
        self.assertEqual(len(list(package.glob("environment/workspace/overview/*.jpg"))), 2)
        client.generate.side_effect = AssertionError("replay must not call the model")
        replay = self.run_job(*args, "--replay", backend=client)
        self.assertEqual(replay["errors"], 0)
        self.assertEqual(replay["model_requests"], 0)
        self.assertEqual(replay["recorded_responses_used"], 32)
        # Missing audit transcripts may never be replaced during replay.
        trace = next(p for p in self.out.glob("items/*/calls/*.json")
                     if read_json(p)["request"]["key"].startswith("audit_"))
        trace.unlink()
        self.assertEqual(self.run_job(*args, "--replay", backend=client)["errors"], 1)
