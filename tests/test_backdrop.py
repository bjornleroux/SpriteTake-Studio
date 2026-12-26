import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.quality import normalize_reference
from app.video_models import H3_BACKDROP, compile_prompt


class BackdropTest(unittest.TestCase):
    def test_grey_prompts_are_unchanged_and_green_is_named(self):
        grey = compile_prompt("walks", "loop", True, "reference", 124)
        self.assertIn(H3_BACKDROP, grey)
        self.assertEqual(grey, compile_prompt("walks", "loop", True, "reference", 124, background_hex="#808080"))
        for mode in ("reference", "first_frame"):
            green = compile_prompt("walks", "loop", True, mode, 124, background_hex="#00ff00")
            self.assertIn("bright green (#00ff00) backdrop", green)
            self.assertNotIn("#808080", green)

    def test_reference_canvas_takes_the_backdrop_colour(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = Image.new("RGBA", (64, 128), (0, 0, 0, 0))
            source.paste((200, 60, 60, 255), (16, 16, 48, 120))
            source.save(root / "hero.png")
            normalize_reference(root / "hero.png", root / "grey.png", 256)
            normalize_reference(root / "hero.png", root / "green.png", 256, background=(0, 255, 0))
            self.assertEqual(Image.open(root / "grey.png").getpixel((2, 2)), (128, 128, 128))
            green = np.asarray(Image.open(root / "green.png"))
            self.assertEqual(tuple(green[2, 2]), (0, 255, 0))


if __name__ == "__main__":
    unittest.main()
