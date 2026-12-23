"""Reproduce the published offline examples with the public CLI."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
MANIFEST = Path("examples/seeds_manifest.jsonl")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class ExampleTests(unittest.TestCase):
    def test_manifest_points_to_bundled_synthetic_annotation(self):
        entry, = rows(ROOT / MANIFEST)
        self.assertEqual(entry["annotation_path"], "annotations/relations_fixture.json")
        annotation = json.loads((EXAMPLES / entry["annotation_path"]).read_text(encoding="utf-8"))
        self.assertTrue(annotation["synthetic"])
        for key in ("seed_id", "video_id"):
            self.assertEqual(entry[key], annotation[key])

    def run_cli(self, out, *flags):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "workflows.synthesis", "--manifest", str(MANIFEST),
             "--out-dir", str(out), *flags],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_cli_reproduces_candidates_and_harbor_excerpt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = self.run_cli(out)
            self.assertEqual(summary["by_status"], {"draft": 5})
            self.assertEqual(summary["model_requests"], 0)
            self.assertEqual(summary["errors"], 0)
            source, = summary["inputs"]
            dataset = Path("items") / source["item"] / "draft"
            candidates = out / "candidates.jsonl"
            generated = rows(candidates)
            frozen = {candidates: candidates.read_bytes()}
            for row in generated:
                package = dataset / "tasks" / row["task_id"]
                self.assertEqual(Path(row.pop("package")), package)
                self.assertTrue((out / package / "tests/verify.py").is_file())
                answers = out / package / "tests/ground_truth.json"
                frozen[answers] = answers.read_bytes()
            self.assertEqual(generated, rows(EXAMPLES / "questions/candidates.jsonl"))

            ordering, = [row for row in generated if row["family"] == "temporal_order"]
            task = Path("tasks") / ordering["task_id"]
            for path in (
                Path("dataset.toml"), task / "task.toml", task / "instruction.md",
                task / "environment/workspace/overview/manifest.json", task / "tests/ground_truth.json",
            ):
                with self.subTest(path=path):
                    example = EXAMPLES / "harbor" / path
                    self.assertEqual((out / dataset / path).read_bytes(), example.read_bytes())

            self.assertEqual(self.run_cli(out, "--replay"), summary)
            self.assertTrue((out / "replay.json").is_file())
            for path, original in frozen.items():
                self.assertEqual(path.read_bytes(), original, str(path))
