"""Exercise visual identity and semantic review with local stand-ins for model calls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from runtime.video.grounding import ground_annotation, resolve_events


class TestGrounding(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.images = [Path(tmp.name) / f"{i}.jpg" for i in range(1, 5)]
        for image in self.images:
            image.write_bytes(b"mock frame")
        frames = [{"path": str(p), "timestamp_sec": i + 0.5} for i, p in enumerate(self.images)]
        self.segments = [
            dict(id="prep", start=0, end=2, caption="A pot is on the stove.", frames=frames[:2]),
            dict(id="cook", start=2, end=3, caption="A stainless steel pot boils.", frames=frames[2:3]),
            dict(id="serve", start=3, end=4, caption="Soup is ladled from the pot.", frames=frames[3:]),
        ]
        self.annotation = dict(video_id="kitchen", duration_sec=4, segments=self.segments)
        self.pot = dict(id="p1", name="steel pot", aliases=["pot", "stainless steel pot"],
                        identity_evidence="A chipped blue handle is visible in both shots.")
        self.track = dict(entity_id="p1", attribute="state", aspect="contents", events=[
            dict(frame=2, value="nothing inside", anchor="a hand touches the handle"),
            dict(frame=3, value="boiling water", anchor="a spoon rests by the stove"),
        ])
        self.inventory = dict(entities=[self.pot], tracks=[self.track])
        self.check = dict(track=1, same_entity=True, change="visible", values=["empty", "water"],
                          reason="The same chipped handle is visible as the contents change.")

    def resolve(self, **changes):
        return resolve_events(self.segments, self.inventory, {"checks": [dict(self.check, **changes)]})

    def assertRejected(self, **changes):
        rows, decisions = self.resolve(**changes)
        self.assertEqual(rows, [])
        self.assertTrue(decisions[0]["rejected"])

    def test_visual_review_preserves_identity_and_frame_provenance_across_captions(self):
        def answer(stage, prompt, images, validate):
            self.assertEqual(images, self.images)
            result = {"entities": self.inventory, "semantics": {"checks": [self.check]}}[stage]
            validate(result)
            return result

        ask = Mock(side_effect=answer)
        result = ground_annotation(self.annotation, ask)
        self.assertEqual([c.args[0] for c in ask.call_args_list], ["entities", "semantics"])
        rows = result["observations"]
        self.assertEqual({(r["entity_id"], r["subject"]) for r in rows}, {("p1", "steel pot")})
        self.assertEqual([(r["segment_id"], r["frame"], r["raw_value"], r["value"]) for r in rows],
                         [("prep", 2, "nothing inside", "empty"), ("cook", 3, "boiling water", "water")])

    def test_aliases_do_not_override_an_uncertain_visual_identity(self):
        self.assertRejected(same_entity=False)

    def test_indistinguishable_labels_are_ambiguous_even_with_different_ids(self):
        self.inventory["entities"].append(dict(self.pot, id="p2", name="Steel Pot",
                                               identity_evidence="A second pot has a red handle."))
        self.assertRejected()

    def test_location_requires_physical_motion(self):
        self.track.update(attribute="location", aspect="kitchen")
        places = ["on the stove", "by the sink"]
        for event, place in zip(self.track["events"], places):
            event["value"] = place
        for change in ("static", "uncertain", "visible"):
            with self.subTest(change=change):
                self.assertRejected(change=change, values=places)
        rows, _ = self.resolve(change="moved", values=places)
        self.assertEqual([r["value"] for r in rows], places)

    def test_equivalent_descriptions_do_not_establish_change(self):
        self.track["events"][1]["value"] = "empty"
        self.assertRejected(values=["empty", "empty"])

    def test_conflict_excludes_only_the_affected_segment(self):
        self.track["events"].insert(0, dict(frame=1, value="oil", anchor="a bottle is visible"))
        self.assertRejected(values=["oil", "empty", "water"])
        self.track["events"].append(dict(frame=4, value="soup", anchor="a ladle is visible"))
        rows, decisions = self.resolve(values=["oil", "empty", "water", "soup"])
        self.assertEqual(decisions[0]["excluded_segments"], ["prep"])
        self.assertEqual([(r["segment_id"], r["value"]) for r in rows], [("cook", "water"), ("serve", "soup")])

    def test_null_review_drops_only_the_unsupported_event(self):
        self.track["events"].insert(0, dict(frame=1, value="oil", anchor="a bottle is visible"))
        self.assertRejected(values=[None, "empty", None])
        rows, _ = self.resolve(values=[None, "empty", "water"])
        self.assertEqual([(r["frame"], r["value"]) for r in rows], [(2, "empty"), (3, "water")])

    def test_missing_images_fail_before_model_calls(self):
        ask = Mock()
        for frames in ([], [{}]):
            self.segments[-1]["frames"] = frames
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                ground_annotation(self.annotation, ask)
        ask.assert_not_called()

    def test_invalid_references_cannot_silently_reassign_evidence(self):
        for checks in ([], [dict(self.check, track=2)], [dict(self.check, values=["water"])]):
            with self.subTest(checks=checks), self.assertRaises(ValueError):
                resolve_events(self.segments, self.inventory, {"checks": checks})
        first, second = self.track["events"]
        for track in (dict(self.track, entity_id="missing"),
                      dict(self.track, events=[first, dict(second, frame=5)])):
            with self.subTest(track=track), self.assertRaises(ValueError):
                resolve_events(self.segments, dict(self.inventory, tracks=[track]), {"checks": [self.check]})

    def test_model_cannot_certify_exhaustive_attempts(self):
        self.track.update(attribute="attempt", aspect="filling the pot", complete=True)
        for event, outcome in zip(self.track["events"], ["failed", "succeeded"]):
            event.update(value=outcome, complete=True)
        rows, _ = self.resolve(values=["failed", "succeeded"], complete=True)
        self.assertEqual([r["complete"] for r in rows], [False, False])
