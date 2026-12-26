import unittest
from unittest.mock import patch

from fastapi import HTTPException

from app.activity import PROGRESS_UNITS, begin, fail, snapshot, update
from app.main import _resolve_seed
from app.video_models import compile_prompt


class SeedAndActivityTest(unittest.TestCase):
    def test_random_seed_is_resolved_and_explicit_seed_is_unchanged(self):
        with patch("app.main.secrets.randbits", return_value=18446744073709551614):
            requested, resolved = _resolve_seed("-1")
        self.assertEqual(requested, "-1")
        self.assertEqual(resolved, 18446744073709551614)
        self.assertEqual(_resolve_seed("42"), ("42", 42))
        with self.assertRaises(HTTPException):
            _resolve_seed("-2")

    def test_prompt_enhancement_can_be_disabled(self):
        action = "The character scratches their head."
        enhanced = compile_prompt(action, "loop", True)
        exact = compile_prompt(f"  {action}  ", "loop", False)
        self.assertGreater(len(enhanced), len(action))
        self.assertIn("A static orthographic shot", enhanced)
        self.assertEqual(exact, action)

    def test_activity_entries_are_structured_and_severity_aware(self):
        begin("abc123")
        update("generating", "Sampling locally.")
        fail("Sampler failed.")
        value = snapshot()
        self.assertEqual(value["progress_total"], PROGRESS_UNITS)
        self.assertFalse(value["active"])
        self.assertEqual(value["stage"], "error")
        app_entries = [entry for entry in value["entries"] if entry["source"] == "sprite-studio"]
        self.assertEqual(app_entries[-1]["level"], "error")
        self.assertTrue(all({"id", "timestamp", "level", "source", "message"} <= entry.keys() for entry in app_entries))


if __name__ == "__main__":
    unittest.main()
