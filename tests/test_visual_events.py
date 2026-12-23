"""Checks for temporal anchoring, recurrence, independent clue verification and answer integrity."""

import json
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from runtime.models.model_calls import file_hash
from runtime.reasoning import changes
from runtime.video import landmarks, moments, onset
from runtime.video.keyframes import _select
from runtime.evaluation.confirmation import rotate
from workflows.synthesis import ROOT, configuration, parse_args, prepare


def example():
    images = [dict(timestamp_sec=1 + 2 * i, path=f"central_{i + 1}.jpg") for i in range(9)]
    near = [
        dict(timestamp_sec=f["timestamp_sec"] + dt, path=f"{k}_{i}.jpg")
        for i, f in enumerate(images)
        for k, dt in [("left", -0.3), ("right", 0.3)]
    ]
    segments = [
        dict(
            id=f"s{i}", start=i * 6, end=(i + 1) * 6, frames=images[3 * i : 3 * i + 3], caption=f"scene {i}"
        )
        for i in range(3)
    ]
    return dict(
        video_id="clip",
        video_uri="clip.mp4",
        duration_sec=18,
        segments=segments,
        probes=dict(sweep=[], neighbors=near),
    )


class MomentTests(TestCase):
    def setUp(self):
        self.ann = example()

    def test_adaptive_sampling_contrast_and_minimum_gaps(self):
        views = [(i * 0.25 + 0.125, bytes([80 * (i // 10)]) * 24) for i in range(30)]
        chosen = _select(views, 0, 7.5)
        self.assertEqual(len(chosen), 3)
        self.assertEqual([int(t / 2.5) for t in chosen], [0, 1, 2])
        self.assertGreaterEqual(min(b - a for a, b in zip(chosen, chosen[1:])), 7.5 / 7)
        self.assertEqual(chosen, _select(views, 0, 7.5))
        self.assertEqual(_select([], 0, 3), [0.5, 1.5, 2.5])

    def test_blind_grid_and_extra_probes_are_separate(self):
        def fake_capture(video, times, folder):
            return [{"timestamp_sec": t} for t in times]

        with patch.object(moments, "_capture", fake_capture):
            probes = moments.sample_probes(self.ann, Path("fake"))
        base = {f["timestamp_sec"] for f in moments._grid(self.ann)}
        self.assertEqual(len(base), 9)
        for group in probes.values():
            self.assertEqual(len(group), 2 * len(base))
            self.assertTrue(
                all(0 < f["timestamp_sec"] < 18 and f["timestamp_sec"] not in base for f in group)
            )

    def test_positive_center_and_a_neighbor_required(self):
        def run(seen, misleading=False):
            def ask(key, prompt, frames, validate):
                result = dict(visible=[f.name in seen for f in frames], misleading=misleading, reason="cup")
                validate(result)
                return result

            return moments.verify_one(self.ann, self.ann["probes"], dict(frame=1, cue="a cup"), ask)

        self.assertFalse(run({"left_0.jpg", "right_0.jpg"})["passed"])
        self.assertFalse(run({"central_1.jpg"})["passed"])
        self.assertFalse(run({"central_1.jpg", "left_0.jpg"}, True)["passed"])
        accepted = run({"central_1.jpg", "left_0.jpg"})
        self.assertEqual(accepted["visible"], [True, True, False])
        self.assertTrue(accepted["passed"])

    def test_scan_and_schema_do_not_accept_invalid_indices(self):
        for seen, possible in [([True], []), ([0], []), ([1], [1]), ([1, 1], []), ([], [4])]:
            data = dict(seen=seen, possible=possible)
            with self.assertRaises(ValueError):
                changes._matches_schema(dict(matches=[seen + possible, []], distinct=True, reason="ok"), 3)
            with self.assertRaises(ValueError):
                landmarks._lookup_schema({"results": [data]}, 1, 3)
        with self.assertRaises(ValueError):
            changes._assign_schema(dict(positions=[1, 2, 3, False], reason="wrong type"), 4)

    def test_randomized_assignment_has_no_time_or_index_hint(self):
        group = [dict(clue=f"cup {k}", source_frame=k) for k in (1, 3, 5, 7)]

        def ask(key, prompt, images, validate):
            payload = json.loads(prompt.split("\n\n")[-1])
            self.assertEqual(set(payload), {"clues", "count"})
            mapping = {int(f.stem.split("_")[-1]): i for i, f in enumerate(images, 1)}
            result = dict(
                positions=[mapping[int(c.split()[-1])] for c in payload["clues"]], reason="visible"
            )
            validate(result)
            return result

        self.assertTrue(changes._assign(group, "shuffle", moments._grid(self.ann), ask)["passed"])

    def test_prior_and_later_occurrences_are_not_silently_removed(self):
        def examine(answer):
            rows = [
                dict(
                    segment="s1",
                    reason="recurrence",
                    source_frame=4,
                    clue="red cup by a book",
                    seen=[1, 7, 15],
                    possible=[],
                    check=dict(times=[6.7, 7, 7.3], visible=[True] * 3),
                )
            ]

            def ask(key, prompt, images, validate):
                label = ("one", "two")[images.index(Path("central_4.jpg"))]
                result = dict(one="crop", two="wide", match=answer or label)
                validate(result)
                return result

            landmarks._first_support(self.ann, rows, ask)
            return rows[0]

        self.assertEqual(examine("both")["reason"], "earlier_match")
        self.assertEqual(examine("unclear")["reason"], "earlier_match")
        accepted = examine(None)
        self.assertEqual(accepted["reason"], "first_supported")
        self.assertEqual(accepted["later_hits"], [15])

    def test_answer_is_derived_from_the_frozen_order(self):
        group = [
            {
                "slot": f"v{k}",
                "segment": f"s{k}",
                "steps": [dict(clue=f"visible {i}", source_frame=i) for i in frames],
            }
            for k, frames in enumerate(((1, 2), (7, 9)))
        ]
        task = changes._reconstruct(group, "repeatable")
        self.assertEqual(task, changes._reconstruct(group, "repeatable"))
        order = task["answer"].split(",")
        self.assertEqual(set(order), set("ABCD"))
        relation = task["relation"]
        self.assertEqual([relation["label_slots"][k] for k in order], ["v0", "v0", "v1", "v1"])
        self.assertEqual(
            [relation["label_values"][k] for k in order],
            ["visible 1", "visible 2", "visible 7", "visible 9"],
        )

    def test_explicit_event_mode_and_no_raw_annotation_bypass(self):
        args = ["--video", "sample.mp4", "--backend", "http", "--event-size", "3"]
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(args)
        cfg = configuration(
            parse_args([*args, "--visual-events", "--config", str(ROOT / "configs/visual_events.json")])
        )
        self.assertEqual(cfg["event_size"], 3)
        with TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, "requires raw video"):
            prepare(self.ann, None, Path(d), None, cfg)

    def test_onset_rejects_earlier_lookalikes_and_missing_target(self):
        photos = moments._grid(self.ann)
        pool = {p["timestamp_sec"]: p for p in photos}
        previews = {t: bytes([i]) for i, t in enumerate(pool)}
        row = dict(source_frame=6, clue="blue glove over a bowl")

        def check(extra, miss=False):
            def ask(key, prompt, images, validate):
                data = json.loads(prompt.split("\n\n")[-1])
                self.assertEqual(set(data), {"descriptions", "count"})
                self.assertIn(Path("central_5.jpg"), images)
                self.assertNotIn(Path("central_7.jpg"), images)
                seen = [] if miss else [images.index(Path("central_6.jpg")) + 1]
                labels = dict(seen=seen, possible=[])
                if extra:
                    labels[extra].append(images.index(Path("central_5.jpg")) + 1)
                result = dict(results=[labels])
                validate(result)
                return result

            return onset._check_onset(self.ann, row, pool, previews, ask)["passed"]

        self.assertTrue(check(None))
        self.assertFalse(check(None, True))
        for name in ("seen", "possible"):
            self.assertFalse(check(name))

    def test_reviewed_cues_are_bound_to_images_and_do_not_accept_answers(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "clip.mp4"
            p.write_bytes(b"test")
            self.ann.update(video_uri=str(p))
            for i, r in enumerate(moments._grid(self.ann)):
                r["sha256"] = str(i)
            binding = dict(
                video_sha256=file_hash(p),
                frames=list(map(str, range(9))),
                cues={"2": "A glass next to a pot", "1": "A tilted steel kettle"},
            )
            rows = onset.read_cues(self.ann, binding)
            self.assertEqual([r["source_frame"] for r in rows], [1, 2])
            for update in [
                dict(video_sha256="wrong"),
                dict(frames=[]),
                dict(answer="B,A"),
                dict(cues={"0": "a red cup"}),
                dict(cues={"1": "the first red cup"}),
            ]:
                with self.assertRaises(ValueError):
                    onset.read_cues(self.ann, dict(binding, **update))

    def test_each_local_window_contains_only_its_own_images(self):
        pictures = moments._grid(self.ann)
        for first, last in ((1, 1), (1, 3), (2, 3), (5, 5), (8, 9)):
            a, b = changes._interval(pictures, first, last, 18)
            ids = [i for i, f in enumerate(pictures, 1) if a <= f["timestamp_sec"] < b]
            self.assertEqual(ids, list(range(first, last + 1)))
            self.assertLessEqual(pictures[first - 1]["timestamp_sec"] - a, 0.60001)
            self.assertLessEqual(b - pictures[last - 1]["timestamp_sec"], 0.60001)

    def test_reject_invalid_intervals_and_misplaced_neighbors(self):
        pictures = moments._grid(self.ann)
        for a, b in [(0, 1), (3, 2), (1, 10), (True, 2)]:
            with self.assertRaisesRegex(ValueError, "invalid frame interval"):
                changes._interval(pictures, a, b, 18)
        for bad in (list(reversed(pictures)), pictures + [pictures[-1]]):
            with self.assertRaisesRegex(ValueError, "increasing frame"):
                changes._interval(bad, 1, 2, 18)
        with self.assertRaisesRegex(ValueError, "invalid source"):
            moments.verify_one(self.ann, self.ann["probes"], dict(frame=0), None)
        self.ann["probes"]["neighbors"].reverse()
        with self.assertRaisesRegex(ValueError, "bracket"):
            moments.verify_one(self.ann, self.ann["probes"], dict(frame=1), None)

    def test_guess_both_display_orders_and_only_pass_descriptions(self):
        groups = [dict(id="change_3_5", steps=[dict(clue="left"), dict(clue="right")])]
        seen = []

        def answer(key, prompt, images, validate):
            payload = json.loads(prompt.rsplit("\n\n", 1)[-1])
            self.assertFalse(images)
            self.assertEqual(list(payload), ["pairs"])
            pair = payload["pairs"][0]
            seen.append(pair)
            result = dict(guesses=[pair.index("left") + 1])
            validate(result)
            return result

        state = onset.language_baseline(dict(self.ann, event_segments=groups), answer)
        self.assertEqual(seen[0], list(reversed(seen[1])))
        self.assertEqual(state["predictability"]["change_3_5"], [2, 2])

    def test_rotation_preserves_sources_and_rejects_wrong_owners(self):
        for counts in [(2, 2), (1, 2), (2, 1)]:
            group = []
            for i, n in enumerate(counts):
                steps = [
                    dict(clue=f"the view {k}", source_frame=k) for k in range(i * 5 + 1, i * 5 + 1 + n)
                ]
                group.append(
                    dict(slot=f"ev_{i}", segment=f"seg{i}", id=f"c{i}", caption=f"passage {i}", steps=steps)
                )
            factory = changes._reconstruct
            task = dict(
                factory(group, "seed"),
                task_id="abc",
                certified_evidence_spans={"ev_0": [[0, 3]], "ev_1": [[8, 15]]},
            )
            revised = rotate(task, 1701)
            self.assertNotEqual(task["answer"], revised["answer"])
            self.assertNotEqual(task["task_id"], revised["task_id"])
            self.assertEqual(task["certified_evidence_spans"], revised["certified_evidence_spans"])

            def ordered(q):
                return [q["relation"]["label_values"][k] for k in q["answer"].split(",")]

            self.assertEqual(ordered(task), ordered(revised))
            task["relation"]["label_slots"][task["answer"][0]] = "wrong"
            with self.assertRaises(ValueError):
                rotate(task, 1701)
