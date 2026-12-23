"""Exercise the two audit stages, the optional source check, and a network-free replay."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from runtime.models.model_calls import ModelCalls, file_hash, read_json
from runtime.reasoning.changes import render_order
from runtime.video.locate import _inspect, _score_schema, _single_schema, locate
from runtime.evaluation.confirmation import confirm
from workflows.synthesis import DEFAULT_CONFIG, configuration, parse_args, process


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "run" / "items" / "clip"
        self.work.mkdir(parents=True)
        self.video = self.root / "clip.mp4"
        self.video.write_bytes(b"clip fixture")
        self.cfg = dict(
            read_json(DEFAULT_CONFIG),
            visual_events=True,
            event_size=4,
            backend="http",
            group_views=True,
            screen=True,
        )
        frames = []
        for i in range(1, 10):
            path = self.root / f"central_{i}.jpg"
            path.write_bytes(str(i).encode())
            frames.append(dict(path=str(path), timestamp_sec=i, sha256=file_hash(path)))
        self.frames = [(f["timestamp_sec"], Path(f["path"])) for f in frames]
        periods = []
        for x, y in [(1, 2), (7, 8)]:
            steps = [dict(source_frame=i, clue=f"feature {i}", later_hits=[]) for i in (x, y)]
            periods.append(
                dict(
                    id=f"change_{x}",
                    start=x - 0.5,
                    end=y + 0.5,
                    steps=steps,
                    caption=" → ".join(s["clue"] for s in steps),
                )
            )
        self.ann = dict(
            video_id="clip",
            video_uri=str(self.video),
            duration_sec=10,
            entailment_edges=[],
            event_segments=periods,
            fact_source="automatic",
            segments=[dict(frames=frames)],
        )

    @staticmethod
    def response(prompt, images, sampling):
        data = json.loads(prompt.rsplit("\n\n", 1)[1])
        indices = [int(p.read_text()) for p in images]
        if "clues" in data:
            positions = [indices.index(int(s.split()[1])) + 1 for s in data["clues"]]
            return json.dumps(dict(positions=positions, reason="unique"))
        if set(data) != {"question", "options"}:
            raise AssertionError("audit must not receive evidence metadata")
        match = re.findall(r"\(([A-D])\) Feature (\d)", data["question"])
        labels = {int(i): k for k, i in match}
        if set(labels) != {1, 2, 7, 8}:
            raise AssertionError("incomplete labels")
        ordered = indices in [list(range(1, 10)), [1, 2, 7, 8]]
        return json.dumps(dict(answer=",".join(labels[j] for j in sorted(labels, reverse=not ordered))))

    def evaluate(self, backend, replay=False):
        client = ModelCalls(self.work / "calls", backend, self.cfg, replay)
        result = process(self.ann, self.work, "source_id", client, self.cfg)
        self.assertEqual(len(result), 1)
        return result[0], client

    def test_confirm_and_replay(self):
        backend = Mock()
        backend.generate.side_effect = self.response
        q, client = self.evaluate(backend)
        self.assertEqual(q["status"], "review")
        self.assertEqual(q["source_review"], "pending")
        self.assertEqual(q["causal_audit"]["trials"], 4)
        self.assertEqual(q["confirmation"]["audit"]["trials"], 8)
        self.assertTrue(q["confirmation"]["audit"]["passed"])
        self.assertEqual(q["route"], "unrouted")
        self.assertEqual(client.requests, 1 + 8 * (4 + 8))
        self.assertNotEqual(q["answer"], q["confirmation"]["answer"])
        self.assertEqual(q["question"], render_order(q["relation"]))
        self.assertEqual(q["confirmation"]["question"], render_order(q["confirmation"]["relation"]))
        swapped = deepcopy(q["relation"])
        swapped["label_slots"] = {
            k: f"renamed-{n}" for k, n in reversed(list(swapped["label_slots"].items()))
        }
        self.assertEqual(render_order(swapped), q["question"])
        replayed, reader = self.evaluate(None, True)
        self.assertEqual(q, replayed)
        self.assertEqual(reader.requests, 0)
        self.assertEqual(reader.hits, client.requests)
        next((self.work / "confirmation").glob("*/calls/*.json")).unlink()
        with self.assertRaises(FileNotFoundError):
            self.evaluate(None, True)

    def test_rejected_confirmation_is_not_exported(self):
        backend = Mock()

        def answer(prompt, images, sampling):
            raw = self.response(prompt, images, sampling)
            # Force a text-only response independent of the pictures for all fresh trials.
            return raw if backend.generate.call_count <= 33 else '{"answer":"A,B,C,D"}'

        backend.generate.side_effect = answer
        q, _ = self.evaluate(backend)
        self.assertTrue(q["causal_audit"]["passed"])
        self.assertFalse(q["confirmation"]["audit"]["passed"])
        self.assertEqual(q["status"], "rejected")
        self.assertNotIn("package", q)
        self.assertNotIn("source_review", q)
        self.assertEqual(q, self.evaluate(None, True)[0])

    def test_failed_primary_does_not_request_confirmation(self):
        backend = Mock()

        def answer(prompt, images, sampling):
            if "clues" in json.loads(prompt.rsplit("\n\n", 1)[1]):
                return self.response(prompt, images, sampling)
            return '{"answer":"A,B,C,D"}'

        backend.generate.side_effect = answer
        q, client = self.evaluate(backend)
        self.assertEqual(client.requests, 33)
        self.assertNotIn("confirmation", q)
        self.assertEqual(q["status"], "rejected")
        with self.assertRaises(ValueError):
            confirm(q, self.frames, client)

    def test_draft_does_not_make_blind_calls(self):
        backend = Mock()
        backend.generate.side_effect = self.response
        self.cfg.update(screen=False)
        q, client = self.evaluate(backend)
        self.assertEqual(client.requests, 1)
        self.assertEqual(q["status"], "draft")
        self.assertNotIn("confirmation", q)

    def test_inconsistent_view_count_or_control_group(self):
        args = ["--backend", "http", "--video", "fake.mp4", "--visual-events"]
        with patch("sys.stderr"):
            for extra in [["--event-size", "3", "--group-views"], ["--no-audit", "--locate-evidence"]]:
                with self.assertRaises(SystemExit):
                    parse_args(args + extra)
        config = read_json(DEFAULT_CONFIG)
        config["sampling"]["frames_per_segment"] = 2
        p = self.root / "settings.json"
        p.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "three frames"):
            configuration(parse_args(args + ["--config", str(p)]))

    def test_dense_search_detects_reverse_order_without_changing_answers(self):
        q = dict(
            task_id="t",
            video_id="clip",
            answer="A,B",
            relation=dict(label_slots={"A": "x", "B": "x"}, label_values={"A": "late", "B": "early"}),
            duration_sec=8,
            video_uri=str(self.video),
            certified_evidence_spans={"x": [[1, 5]]},
        )
        old = deepcopy(q)

        def capture(video, times, folder):
            folder.mkdir(parents=True, exist_ok=True)
            rows = []
            for i, t in enumerate(times):
                p = folder / f"f{i}.jpg"
                p.write_text("early" if t < 3 else "late")
                rows.append(dict(path=str(p), timestamp_sec=t, sha256=file_hash(p)))
            return rows

        def ask(key, prompt, images, validate):
            payload = json.loads(prompt.rsplit("\n\n", 1)[1])
            self.assertFalse({"answer", "timestamp_sec", "slot_ids"} & payload.keys())
            if "descriptions" in payload:
                r = dict(
                    scores=[[2 * int(f.read_text() == k) for f in images] for k in payload["descriptions"]]
                )
            else:
                r = dict(choice=1, reason="visible")
            validate(r)
            return r

        with patch("runtime.video.locate._capture", side_effect=capture):
            output = locate(q, self.work, ask)
        self.assertFalse(output["agrees"])
        self.assertEqual(output["detected_order"], "B,A")
        self.assertEqual(q, old)
        self.assertEqual(locate(q, self.work, ask, True), output)
        Path(output["slots"]["x"]["images"][0]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "modified"):
            locate(q, self.work, ask, True)

    def test_locator_single_photo_tail_uses_flat_scores(self):
        for invalid in ([[2], [1]], [1], [True, 0], [-1, 2], [3, 0]):
            with self.assertRaises(ValueError):
                _single_schema(dict(ratings=invalid), 2)
        photos = [dict(path=str(f), timestamp_sec=t) for t, f in self.frames[:7]]
        sizes = []

        def answer(key, prompt, images, validate):
            data = json.loads(prompt.rsplit("\n\n", 1)[1])
            if "descriptions" in data:
                sizes.append(len(images))
                scores = [[2 * int(p.read_text() == v) for p in images] for v in data["descriptions"]]
                if len(images) == 1:
                    self.assertTrue(key.startswith("localizesingle_"))
                    result = dict(ratings=[row[0] for row in scores])
                else:
                    result = dict(scores=scores)
            else:
                result = dict(choice=1, reason="clear")
            validate(result)
            return result

        m = _inspect({"A": "1", "B": "7"}, photos, "sample", answer)
        self.assertEqual(sizes, [6, 1])
        self.assertEqual([m[k]["selected_sec"] for k in "AB"], [1, 7])

    def test_locator_rejects_invalid_scores(self):
        for scores in ([[True]], [[3]], [[-1]], [[]], [[1, 0]]):
            with self.assertRaises(ValueError):
                _score_schema(dict(scores=scores), 1, 1)
