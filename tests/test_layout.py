"""Protect the public entry points and replay boundaries across directory changes."""
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from runtime.models.model_calls import digest, read_json, save_json
from workflows.checkpoints import item_key, versions
from workflows.synthesis import ROOT, configuration, parse_args, run


class LayoutTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.annotation = ROOT / "examples/annotations/relations_fixture.json"
        self.argv = ["--annotation", str(self.annotation), "--out-dir", str(self.tmp)]

    def test_presets_and_old_cli(self):
        default = configuration(parse_args(self.argv))
        for mode in ("workflow", "hybrid", "agent"):
            backend = [] if mode == "workflow" else ["--backend", "http"]
            args = parse_args([*self.argv, "--config", str(ROOT / f"configs/{mode}.json"), *backend])
            cfg = configuration(args)
            self.assertEqual(cfg["mode"], mode)
            self.assertEqual(cfg["audit"], default["audit"])
            self.assertEqual(cfg["families"], default["families"])
        old = parse_args(["--annotation", str(ROOT / "source/dense_annotated/relations_fixture.json"),
                          "--config", str(ROOT / "configs/synthesis.json")])
        self.assertEqual(old.annotation, self.annotation)
        self.assertEqual(configuration(old), default)
        manifest = parse_args(["--manifest", str(ROOT / "source/seeds_manifest.jsonl")])
        self.assertEqual(manifest.manifest, ROOT / "examples/seeds_manifest.jsonl")

    def test_standalone_legacy_commands(self):
        for name in ("graph_builder", "causal_audit", "harbor_exporter", "zoom_clip"):
            path = ROOT / f"runtime/tools/{name}.py"
            with self.subTest(tool=name):
                result = subprocess.run([sys.executable, "-I", str(path), "--help"], cwd=self.tmp,
                                        capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_imports_from_archived_experiments(self):
        from runtime.tools.keyframes import adaptive_observations
        from workflows.checked_audit import checked_audit

        from runtime.evaluation import checked_audit as current
        from runtime.model_calls import ModelCalls as previous_calls
        from runtime.models.model_calls import ModelCalls
        from runtime.video import keyframes
        self.assertIs(previous_calls, ModelCalls)
        self.assertIs(adaptive_observations, keyframes.adaptive_observations)
        self.assertIs(checked_audit, current.checked_audit)

    def test_only_active_code_and_prompts_invalidate_checkpoints(self):
        current = versions()
        self.assertIn("workflows/pipelines/agent.py", current)
        self.assertIn("runtime/export/zoom_clip.py", current)
        self.assertIn("prompts/controllers/hybrid_control.txt", current)
        self.assertNotIn("runtime/legacy/h200_smoke_runner.py", current)
        for name in ("runtime/legacy/utility.py", "prompts/perception/subject.txt"):
            path = self.tmp / name
            path.parent.mkdir(parents=True)
            path.write_text("original")
        before = versions(self.tmp)
        (self.tmp / "runtime/legacy/utility.py").rename(self.tmp / "other.py")
        self.assertEqual(before, versions(self.tmp))
        (self.tmp / "prompts/perception/subject.txt").write_text("new")
        self.assertNotEqual(before, versions(self.tmp))

    def test_old_replay_requires_exact_build_settings_and_input(self):
        # Model an empty, valid recording: changing its build must change its item key.
        source = self.tmp / "input.json"
        save_json(source, dict(read_json(self.annotation), observations=[]))
        args = ["--annotation", str(source), "--out-dir", str(self.tmp), "--backend", "http"]
        backend = Mock()
        backend.generate.side_effect = AssertionError("unexpected network request")
        initial = run(parse_args(args), backend=backend)
        item = self.tmp / "items" / initial["inputs"][0]["item"]
        record = read_json(item / "source.json")
        build = {"workflows/synthesis.py": "old"}
        record["versions"] = build
        identity = {k: record[k] for k in ("annotation", "video")}
        key = item_key(digest(identity), dict(versions=build, config=record["config"]), source.resolve())
        record["item"] = key
        save_json(item / "source.json", record)
        item.rename(item.parent / key)

        def replay(*flags):
            with redirect_stderr(StringIO()):
                return run(parse_args([*args, "--replay", *flags]), backend=backend)

        self.assertEqual(replay()["errors"], 1)  # Unrecognized archive
        with patch("workflows.checkpoints._PREVIOUS", {digest(build): "73bfc14"}):
            result = replay()
            self.assertEqual(result["errors"], 0, result)
            self.assertEqual(result["inputs"][0]["replayed_from"], "73bfc14")
            self.assertEqual(replay("--revision", "changed")["errors"], 1)
            save_json(source, dict(read_json(source), video_id="changed"))
            self.assertEqual(replay()["errors"], 1)
        backend.generate.assert_not_called()
        self.assertEqual(read_json(self.tmp / "summary.json"), initial)
