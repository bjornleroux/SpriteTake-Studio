import tempfile
import unittest
from pathlib import Path

from app import presets


class PresetTest(unittest.TestCase):
    def test_has_built_ins_for_every_ending(self):
        self.assertEqual(sum(item["subject"] == "character" for item in presets.BUILT_IN_PRESETS), 20)
        self.assertEqual({item["ending_behavior"] for item in presets.BUILT_IN_PRESETS}, {"loop", "return", "hold", "vanish"})
        self.assertTrue(all(item["built_in"] for item in presets.BUILT_IN_PRESETS))

    def test_custom_preset_crud_is_persistent(self):
        original_path = presets.CUSTOM_PRESETS_PATH
        with tempfile.TemporaryDirectory() as directory:
            presets.CUSTOM_PRESETS_PATH = Path(directory) / "custom.json"
            try:
                value = {
                    "name": "Wave",
                    "group": "My presets",
                    "prompt": "The character waves once.",
                    "ending_behavior": "return",
                    "orientation": "Any",
                    "recommendations": {"video_frames": 124, "frame_count": 12, "fps": 12},
                }
                created = presets.create_custom_preset(value)
                self.assertFalse(created["built_in"])
                self.assertEqual(len(presets.list_presets()), len(presets.BUILT_IN_PRESETS) + 1)
                value["name"] = "Friendly wave"
                updated = presets.update_custom_preset(created["id"], value)
                self.assertEqual(updated["name"], "Friendly wave")
                presets.delete_custom_preset(created["id"])
                self.assertEqual(len(presets.list_presets()), len(presets.BUILT_IN_PRESETS))
            finally:
                presets.CUSTOM_PRESETS_PATH = original_path


if __name__ == "__main__":
    unittest.main()
