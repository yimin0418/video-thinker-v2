"""Exercise the video and annotated-input paths without calling a model."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from runtime.tools.extraction import enrich_annotation, extract_annotation


DEMO = Path(__file__).resolve().parents[1] / "source/dense_annotated/demo_cooking_001.json"


class TestExtraction(unittest.TestCase):
    def setUp(self):
        self.demo = json.loads(DEMO.read_text(encoding="utf-8"))
        self.obs = {"segment_id": "seg_1", "subject": "chef", "attribute": "action",
                    "aspect": "baking", "value": "the chef cracks two eggs"}

    def test_curated_observations_skip_inference(self):
        ask = Mock()
        row = dict(self.obs, attribute="attempt", complete=True, value="succeeded")
        for rows in ([], [row]):
            result = enrich_annotation(dict(self.demo, observations=rows), ask)
            self.assertEqual(result["observations"], rows)
            self.assertEqual(result["entailment_edges"], self.demo["demo_entailment_edges"])
        ask.assert_not_called()

    def test_caption_enrichment_preserves_demo_edges_and_rejects_bad_outputs(self):
        def ask(key, prompt, frames, validate):
            self.assertEqual(key, "observations")
            self.assertFalse(frames)
            self.assertNotIn(self.demo["video_uri"], prompt)
            self.assertIn(self.demo["segments"][-1]["caption"], prompt)
            for bad in [
                None, {}, {"observations": [dict(self.obs, segment_id="ev_1")]},
                {"observations": [dict(self.obs, value="")]},
                {"observations": [], "entailment_edges": [{"specific": "seg_1", "general": "missing"}]},
            ]:
                with self.assertRaises(ValueError):
                    validate(bad)
            result = {"observations": [dict(self.obs, complete=True)], "entailment_edges": []}
            validate(result)
            return result

        result = enrich_annotation(self.demo, ask)
        self.assertFalse(result["observations"][0]["complete"])
        self.assertEqual(result["entailment_edges"], self.demo["demo_entailment_edges"])
        self.assertNotIn("observations", self.demo)

    def test_invalid_annotations_fail_before_inference(self):
        ask = Mock()
        seg = self.demo["segments"][0]
        for fields in [
            {"segments": [seg, seg]}, {"segments": [dict(seg, caption=" ")]},
            {"segments": [dict(seg, end=76)]}, {"duration_sec": float("nan")},
            {"entailment_edges": [{"specific": "seg_1", "general": "seg_1"}]},
        ]:
            with self.assertRaises(ValueError):
                enrich_annotation({**self.demo, **fields}, ask)
        ask.assert_not_called()

    @patch("runtime.tools.extraction.probe_duration", return_value=4)
    @patch("runtime.tools.extraction.extract_frames_at_timestamps")
    def test_bad_sampling_config_and_missing_frames(self, extract, probe):
        ask = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            video = work / "test.mp4"
            video.touch()
            for bad in (0, -1, True, 1.5):
                with self.assertRaises(ValueError):
                    extract_annotation(video, work, ask, {"segments": bad})
            probe.assert_not_called()
            for samples in ([], [(1.0, video)]):
                extract.return_value = samples
                with self.assertRaisesRegex(RuntimeError, "seg_1"):
                    extract_annotation(video, work, ask, {"frames_per_segment": 1})
        ask.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
    def test_video_to_annotation_keeps_sampled_frames(self):
        calls = []

        def ask(key, prompt, frames, validate):
            calls.append(key)
            if key.startswith("caption_"):
                self.assertEqual(len(frames), 2)
                for path in frames:
                    self.assertTrue(path.read_bytes().startswith(b"\xff\xd8"))
                with self.assertRaises(ValueError):
                    validate({"caption": " "})
                result = {"caption": "A solid red background fills the frame."}
            else:
                self.assertEqual(frames, [])
                with self.assertRaises(ValueError):
                    validate({"observations": []})
                result = {
                    "observations": [{"segment_id": "seg_1", "subject": "background",
                                      "attribute": "state", "aspect": "color", "value": "red"}],
                    "entailment_edges": [{"specific": "seg_1", "general": "seg_2"}],
                }
            validate(result)
            return result

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            video = work / "plain red.mp4"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=c=red:s=64x64:d=4:r=20", "-c:v", "mpeg4", str(video)], check=True)
            cfg = {"segments": 2, "frames_per_segment": 2}
            result = extract_annotation(video, work, ask, cfg)
            self.assertEqual(calls, ["caption_seg_1", "caption_seg_2", "observations"])
            self.assertEqual(result["video_id"], video.stem)
            self.assertEqual(result["duration_sec"], 4.0)
            self.assertEqual(result["entailment_edges"][0]["specific"], "seg_1")
            frames = [frame for seg in result["segments"] for frame in seg["frames"]]
            self.assertEqual([f["timestamp_sec"] for f in frames], [0.5, 1.5, 2.5, 3.5])
            self.assertTrue(all(Path(f["path"]).is_file() for f in frames))
            self.assertEqual(result, json.loads(json.dumps(result)))
