"""Offline checks for fact selection, question editing and pre-audit rejection."""
import json
import random
import unittest
from pathlib import Path
from unittest.mock import Mock

from runtime.reasoning.authoring import _compile, _facts, author_candidates
from runtime.reasoning.graph_builder import build_video_reasoning_graph


class TestAuthoring(unittest.TestCase):
    def setUp(self):
        self.images = [Path(f"sample-{i}.jpg") for i in range(1, 9)]
        self.segments = [
            dict(id=f"s{i + 1}", start=i * 2, end=i * 2 + 2, caption="A cup on a worktop.",
                 frames=[{"path": str(p)} for p in self.images[2 * i:2 * i + 2]])
            for i in range(4)
        ]
        self.graph = build_video_reasoning_graph("cup", self.segments, [], 8)
        self.rows = [
            dict(subject="red cup", entity_id="cup1", track=1, attribute="state", aspect="contents",
                 segment_id="s1", frame=2, value="black tea", anchor="a spoon touches the rim"),
            dict(subject="red cup", entity_id="cup1", track=1, attribute="state", aspect="contents",
                 segment_id="s3", frame=5, value="cold milk", anchor="a towel covers the tray"),
        ]
        self.draft = dict(question="What is in the red cup at the spoon and towel cues, in video order?",
                          foils=["coffee", "juice"])
        self.review = dict(grounded=True, distinct=True, faithful=True, reason="Both cues are clear.")
        self.cfg = dict(families=["state_change"], max_per_family=2, seed=17)

    def author(self, rows, *replies):
        responses = iter(replies)

        def answer(stage, prompt, images, validate):
            result = next(responses)
            validate(result)
            return result

        self.ask = Mock(side_effect=answer)
        return author_candidates(dict(segments=self.segments, observations=rows),
                                 self.graph, self.ask, self.cfg)

    def actions(self):
        return [dict(self.rows[0], attribute="action", aspect="handling", track=2,
                     segment_id=f"s{i + 1}", frame=2 * i + 1, value=value)
                for i, value in enumerate(["lift cup", "wash cup", "dry cup"])]

    def test_empty_or_unrelated_observations_never_reach_writer(self):
        a, b = self.rows
        for rows in ([], [a], [a, dict(b, entity_id="cup2")], [a, dict(b, track=2)],
                     [a, dict(b, aspect="color")], [a, dict(b, value="Black TEA.")],
                     [a, dict(a, value="coffee"), b], self.actions()):
            with self.subTest(rows=rows):
                self.assertEqual(self.author(rows), ([], []))
                self.ask.assert_not_called()

    def test_shared_or_collapsed_evidence_cannot_form_a_pair(self):
        forward = dict(specific="s1", general="s3")
        reverse = dict(specific="s3", general="s1")
        for edges in ([forward], [forward, reverse]):
            graph = build_video_reasoning_graph("cup", self.segments, edges, 8)
            self.assertEqual(list(_facts(graph, self.rows)), [])

    def test_repeated_action_outside_selected_triple_is_ambiguous(self):
        actions = self.actions()
        repeat = dict(actions[0], segment_id="s4", frame=7, value="Lift cup!")
        self.assertEqual(list(_facts(self.graph, actions + [repeat])), [])

    def test_pair_key_and_evidence_survive_shuffling(self):
        middle = dict(self.rows[0], segment_id="s2", frame=3, value="water")
        pick, = _facts(self.graph, [self.rows[1], middle, self.rows[0]])
        keys = set()
        for seed in range(12):
            task = _compile(pick, self.draft, random.Random(seed))
            self.assertEqual(task["task_type"], "mcq")
            self.assertEqual(set(task["options"]), set("ABCD"))
            self.assertEqual(set(task["options"].values()), {
                "black tea → cold milk", "black tea → juice", "coffee → cold milk", "coffee → juice",
            })
            self.assertEqual(task["options"][task["answer"]], "black tea → cold milk")
            self.assertEqual(task["slot_ids"], ["ev_1", "ev_3"])
            self.assertEqual(task["relation"]["slot_values"], {"ev_1": "black tea", "ev_3": "cold milk"})
            self.assertEqual(task["relation"]["source_frames"], [2, 5])
            keys.add(task["answer"])
        self.assertGreater(len(keys), 1)

    def test_order_key_reconstructs_chronology_from_displayed_labels(self):
        actions = self.actions()
        pick, = _facts(self.graph, actions[::-1])
        draft = dict(question="In what order is the cup handled?", foils=[])
        self.assertIsNone(_compile(pick, dict(draft, foils=["drink"]), random.Random(0)))
        keys = set()
        for seed in range(12):
            task = _compile(pick, draft, random.Random(seed))
            self.assertEqual(task["task_type"], "ordering")
            self.assertEqual(task["options"], {})
            letters = task["answer"].split(",")
            self.assertEqual(sorted(letters), list("ABC"))
            for letter, row in zip(letters, actions):
                self.assertIn(f"({letter}) {row['value']}.", task["question"])
            self.assertEqual(task["relation"]["source_frames"], [1, 3, 5])
            keys.add(task["answer"])
        self.assertGreater(len(keys), 1)

    def test_abstentions_and_invalid_drafts_are_logged_before_review(self):
        for change in (dict(question="", foils=[]), dict(question="What appears in frame 5?"),
                       dict(question="What was shown last?"), dict(question="Is it black tea?"),
                       dict(question="Is option A correct?"), dict(foils=["coffee"]),
                       dict(foils=["BLACK tea.", "juice"]), dict(foils=["coffee", "0:15"])):
            with self.subTest(change=change):
                draft = dict(self.draft, **change)
                tasks, log = self.author(self.rows, draft)
                self.assertEqual(tasks, [])
                self.ask.assert_called_once()
                entry, = log
                self.assertEqual(entry["draft"], draft)
                expected = "invalid_wording_or_options" if draft["question"] else "abstained"
                self.assertEqual(entry["reason"], expected)

    def test_model_cannot_supply_keys_evidence_or_ill_typed_verdicts(self):
        for draft in ({}, dict(self.draft, answer="C"), dict(self.draft, slot_ids=["ev_4"]),
                      dict(self.draft, foils=["water", None])):
            with self.subTest(draft=draft), self.assertRaises(ValueError):
                self.author(self.rows, draft)
        for review in ({}, dict(self.review, answer="D"), dict(self.review, faithful=1)):
            with self.subTest(review=review), self.assertRaises(ValueError):
                self.author(self.rows, self.draft, review)

    def test_each_failed_visual_check_blocks_audit_and_preserves_reason(self):
        for flag in ("grounded", "distinct", "faithful"):
            with self.subTest(flag=flag):
                review = dict(self.review, **{flag: False}, reason="The cue is unclear.")
                tasks, log = self.author(self.rows, self.draft, review)
                self.assertEqual(tasks, [])
                entry, = log
                self.assertEqual(entry["reason"], "visual_review")
                self.assertEqual(entry["review"], review)

    def test_reference_frames_and_review_context_are_distinct_and_key_free(self):
        tasks, log = self.author(self.rows[::-1], self.draft, self.review)
        task, = tasks
        entry, = log
        self.assertEqual(entry["reason"], "sent_to_audit")
        writer, reviewer = self.ask.call_args_list
        self.assertEqual(writer.args[0], "author_" + entry["id"])
        self.assertEqual(reviewer.args[0], "verify_" + entry["id"])
        self.assertEqual(writer.args[2], [self.images[1], self.images[4]])
        self.assertEqual(reviewer.args[2], self.images[:2] + self.images[4:6])
        draft_input, review_input = [json.loads(c.args[1].splitlines()[-1]) for c in (writer, reviewer)]
        for packet in (draft_input, review_input):
            self.assertNotIn("answer", packet)
            self.assertNotIn("options", packet)
            self.assertNotIn("slot_ids", packet)
            self.assertEqual([r["value"] for r in packet["records"]], ["black tea", "cold milk"])
        self.assertEqual(review_input["groups"], [dict(length=2, reference=2), dict(length=2, reference=1)])
        self.assertEqual(task["options"][task["answer"]], "black tea → cold milk")
        self.assertEqual(self.author(self.rows, self.draft, self.review), (tasks, log))

    def test_duplicates_and_rejections_do_not_consume_family_quota(self):
        rows = [dict(row, track=i) for i in range(1, 6) for row in self.rows]
        other = dict(self.draft, question="Which drinks were visible at the spoon and towel cues?")
        tasks, log = self.author(rows, dict(question="", foils=[]), self.draft, self.review,
                                 dict(self.draft, question=self.draft["question"].upper()), self.review,
                                 other, self.review)
        self.assertEqual([t["relation"]["track"] for t in tasks], [2, 4])
        self.assertEqual([e["reason"] for e in log],
                         ["abstained", "sent_to_audit", "duplicate_question", "sent_to_audit"])
        self.assertEqual(self.ask.call_count, 7)


if __name__ == "__main__":
    unittest.main()
