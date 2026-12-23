"""Check the prompt inventory and exact-name lookup without model calls."""

import tempfile
import unittest
from pathlib import Path

import prompts


GROUPS = {
    "perception": ("caption", "observations"),
    "grounding": (
        "entities", "semantics", "landmark_find", "onset_match",
        "locate_evidence", "locate_single", "locate_best",
    ),
    "generation": ("author", "contrasts", "landmark_short", "specific_view"),
    "verification": (
        "verify_question", "landmark_check", "moment_verify", "matched_clue",
        "moment_conflict", "episode_check", "detail_assign", "order_guess", "audit",
    ),
    "controllers": ("agent_control", "hybrid_control"),
}


class TestPromptCatalog(unittest.TestCase):
    def test_templates_by_group(self):
        root = Path(prompts.__file__).resolve().parent
        expected = [root / group / f"{name}.txt" for group, names in GROUPS.items() for name in names]
        self.assertCountEqual(root.rglob("*.txt"), expected)
        for path in expected:
            with self.subTest(name=path.stem):
                self.assertEqual(prompts.prompt_path(path.stem), path)
                template = prompts.load_prompt(path.stem)
                self.assertTrue(template.strip())
                self.assertEqual(template, path.read_text(encoding="utf-8"))

    def test_duplicate_stems_are_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in ("first", "second"):
                (root / group).mkdir()
                (root / group / "caption.txt").touch()
            with self.assertRaisesRegex(ValueError, "duplicate prompt name 'caption'"):
                prompts._catalog(root)

    def test_only_exact_stems_are_accepted(self):
        for name in ("", "unknown", "CAPTION", "caption ", "caption.txt", "*", "../caption",
                     "perception/caption", "/caption", None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                prompts.load_prompt(name)
