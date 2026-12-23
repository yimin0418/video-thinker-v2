"""Synthetic annotation checks. No models, media or network are involved."""
import json
import unittest
from pathlib import Path

from runtime.reasoning.graph_builder import build_video_reasoning_graph
from runtime.reasoning.relations import FAMILIES, build_candidates, validate_observations


FIXTURE = Path(__file__).resolve().parents[1] / "examples/annotations/relations_fixture.json"


class TestRelations(unittest.TestCase):
    def setUp(self):
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertIs(data["synthetic"], True)
        self.segments = data["segments"]
        self.obs = data["observations"]
        self.graph = build_video_reasoning_graph(
            data["video_id"], self.segments, data["entailment_edges"], data["duration_sec"]
        )

    def test_five_families_and_answer_keys(self):
        candidates = build_candidates(self.graph, self.obs)
        self.assertEqual([q["family"] for q in candidates], list(FAMILIES))
        self.assertEqual(candidates, build_candidates(self.graph, self.obs[::-1]))
        order, state, track, count, attempts = candidates
        self.assertEqual(order["task_type"], "ordering")
        self.assertEqual(order["slot_ids"], ["ev_3", "ev_5", "ev_7"])
        self.assertEqual(sorted(order["answer"].split(",")), list("ABC"))
        for letter, index in zip(order["answer"].split(","), (2, 4, 6)):
            self.assertIn(f"({letter}) {self.obs[index]['value']}.", order["question"])
        for q, left, right, slots in [
            (state, "amber", "green", ["ev_2", "ev_9"]),
            (track, "on the bench", "under the table", ["ev_1", "ev_10"]),
            (attempts, "same", "different", ["ev_4", "ev_6", "ev_8"]),
        ]:
            self.assertEqual(q["task_type"], "mcq")
            self.assertEqual(q["slot_ids"], slots)
            self.assertEqual(q["options"][q["answer"]], f"{left}, then {right}")
            self.assertEqual(set(q["options"]), set("ABCD"))
            self.assertEqual(set(q["options"].values()), {
                f"{a}, then {b}" for a in (left, right) for b in (left, right)
            })
        self.assertEqual(count["task_type"], "counting")
        self.assertEqual(count["answer"], 2)
        self.assertEqual(count["slot_ids"], ["ev_4", "ev_6"])
        self.assertEqual(count["coverage_slot_ids"], ["ev_4", "ev_6", "ev_8"])
        self.assertEqual(count["relation"], {
            "subject": "player in blue", "attribute": "attempt", "aspect": "free throw",
            "slot_values": {"ev_4": "scored", "ev_6": "scored", "ev_8": "missed"},
        })
        for candidate in candidates:
            self.assertEqual(build_candidates(self.graph, self.obs, families=[candidate["family"]]),
                             [candidate])
            for slot in candidate["slot_ids"]:
                self.assertIn(slot, candidate["relation"]["slot_values"])

    def test_validate_boundary(self):
        self.assertEqual(validate_observations(self.segments, []), [])
        sample = self.obs[0]
        result = validate_observations(self.segments, [dict(sample, attribute=" LOCATION ")])[0]
        self.assertEqual(result["attribute"], "location")
        self.assertEqual(result["aspect"], "")
        self.assertIs(result["complete"], False)
        self.assertNotIn("complete", sample)
        for invalid in (
            {}, None, [None], [dict(sample, segment_id="ev_1")],
            [dict(sample, subject="")], [dict(sample, value="unknown")],
            [dict(sample, attribute="reasoning")], [dict(sample, aspect=1)],
            [dict(sample, complete="true")],
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    validate_observations(self.segments, invalid)
                self.assertEqual(build_candidates(self.graph, invalid), [])

    def test_unrelated_and_ambiguous_pairs(self):
        start, end = self.obs[1], self.obs[8]
        for modification in (
            {"subject": "clock"}, {"aspect": "screen"}, {"value": "Amber."},
            {"segment_id": "absent"}, {"segment_id": "s2"},
        ):
            self.assertEqual(build_candidates(self.graph, [start, dict(end, **modification)]), [])
        self.assertEqual(build_candidates(self.graph, [start, start, end]), [])
        self.assertEqual(build_candidates(self.graph, [start, dict(start, value="blue"), end]), [])

    def test_no_order_from_repeated_or_explicitly_sequenced_actions(self):
        a, b, c = self.obs[2:7:2]
        for value in (a["value"], "First she waves", "She waves at 0:12"):
            self.assertEqual(build_candidates(self.graph, [a, b, dict(c, value=value)]), [])

    def test_attempt_requires_shared_task_and_count_requires_coverage(self):
        a, b, c = self.obs[3:8:2]
        self.assertEqual(build_candidates(self.graph, [a, dict(c, aspect="layup")]), [])
        self.assertEqual(build_candidates(self.graph, [dict(x, aspect="") for x in (a, b, c)]), [])
        for incomplete in ([a, dict(b, complete=False), c], [a, c]):
            result = build_candidates(self.graph, incomplete)
            self.assertEqual([q["family"] for q in result], ["attempt_comparison"])
        repeated = build_candidates(self.graph, [a, b])
        self.assertEqual(len(repeated), 1)
        self.assertEqual(repeated[0]["options"][repeated[0]["answer"]], "scored, then scored")

    def test_repeated_and_changed_outcomes_are_all_possible(self):
        a, b, c = self.obs[3:8:2]
        for second in ("scored", "missed"):
            for last in ("scored", "missed"):
                rows = [a, dict(b, value=second), dict(c, value=last)]
                q = next(q for q in build_candidates(self.graph, rows) if q["family"] == "attempt_comparison")
                expected = ["same" if v == a["value"] else "different" for v in (second, last)]
                self.assertEqual(q["options"][q["answer"]], ", then ".join(expected))

    def test_return_and_third_location_require_intermediate_evidence(self):
        a, c = self.obs[0], self.obs[-1]
        b = dict(a, value="inside the locker", segment_id="s5")
        for final, expected in ((a["value"], "different, then same"), (c["value"], "different, then different")):
            q, = build_candidates(self.graph, [a, b, dict(c, value=final)])
            self.assertEqual(q["slot_ids"], ["ev_1", "ev_5", "ev_10"])
            self.assertEqual(q["options"][q["answer"]], expected)

    def test_order_answer_can_be_any_permutation(self):
        actions = self.obs[2:7:2]
        answers = {build_candidates(self.graph, actions, seed=seed)[0]["answer"] for seed in range(100)}
        self.assertEqual(len(answers), 6)

    def test_track_by_origin_uses_two_scenes_and_hides_identity(self):
        subjects = [
            ("red bag", "on the bench", "in the locker"),
            ("blue bag", "on the floor", "on the chair"),
            ("green bag", "beside the door", "on the hook"),
            ("black bag", "under the chair", "in the basket"),
        ]
        obs = []
        for index, (subject, origin, destination) in enumerate(subjects):
            obs.extend([dict(self.obs[0], subject=subject, value=origin),
                        dict(self.obs[-1], subject=subject, value=destination)])
            if index == 0:
                continue
            q, = build_candidates(self.graph, obs)
            self.assertEqual(q["slot_ids"], ["ev_1", "ev_10"])
            self.assertEqual(len(set(q["options"].values())), 4)
            selected = next(t for t in subjects if t[1] in q["question"])
            self.assertNotIn(selected[0], q["question"])
            answer = selected[2] if index == 3 else f"{selected[0]} → {selected[2]}"
            self.assertEqual(q["options"][q["answer"]], answer)
            self.assertEqual(q["relation"]["subject"], selected[0])
            self.assertEqual(len(q["relation"]["scene_tracks"]), index + 1)
        # Even an untracked extra subject at the origin can make the anchor ambiguous.
        obs.append(dict(obs[0], subject="white bag"))
        self.assertTrue(all("scene_tracks" not in q["relation"] for q in build_candidates(self.graph, obs)))

    def test_overlapping_entailing_and_equivalent_nodes(self):
        obs = [self.obs[1], self.obs[8]]
        forward = {"specific": "s2", "general": "s9"}
        reverse = {"specific": "s9", "general": "s2"}
        for edges in ([forward], [reverse], [forward, reverse]):
            graph = build_video_reasoning_graph("test", self.segments, edges)
            self.assertEqual(build_candidates(graph, obs), [])
        self.segments[1]["end"] = 48.0
        graph = build_video_reasoning_graph("test", self.segments, [])
        self.assertEqual(build_candidates(graph, obs), [])
