import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from app.pipeline import export_layout, fit_export_frame, load_curation, rebuild_exports


class RectangularExportTest(unittest.TestCase):
    def make_job(self, root: Path, count=5):
        master_dir = root / "master_frames"
        master_dir.mkdir()
        for i in range(count):
            image = Image.new("RGBA", (64, 64))
            for x in range(24, 40):
                for y in range(10, 60):
                    image.putpixel((x, y), (200, i * 30, 50, 255))
            image.save(master_dir / f"frame_{i:03d}.png")

    def test_exact_odd_canvas_and_non_square_frames_and_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_job(root)
            before = hashlib.sha256((root / "master_frames/frame_000.png").read_bytes()).hexdigest()
            export = rebuild_exports(root, load_curation(root), columns=3, fps=12,
                                      sheet_width=101, sheet_height=83, downscale_mode="nearest")
            self.assertEqual((export.frame_width, export.frame_height), (33, 41))
            with Image.open(root / "sprite_sheet.png") as image:
                self.assertEqual(image.size, (101, 83))
                self.assertIsNone(image.crop((99, 0, 101, 83)).getbbox())
                self.assertIsNone(image.crop((0, 82, 101, 83)).getbbox())
            with Image.open(root / "frames/frame_000.png") as image:
                self.assertEqual(image.size, (33, 41))
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["frame_rects"][4], {"x": 33, "y": 41, "width": 33, "height": 41})
            self.assertEqual(manifest["export_resolution"], {"width": 33, "height": 41})
            self.assertEqual(before, hashlib.sha256((root / "master_frames/frame_000.png").read_bytes()).hexdigest())

    def test_explicit_cells_canvas_padding_and_updated_generation_dimensions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_job(root, 2)
            (root / "generation.json").write_text(json.dumps({"export_width": 256, "export_height": 256, "downscale_mode": "crisp"}))
            export = rebuild_exports(root, load_curation(root), 4, 12, frame_width=16, frame_height=24,
                                      sheet_width=80, sheet_height=40, downscale_mode="nearest")
            self.assertEqual((export.columns, export.rows), (4, 1))
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual((manifest["export_width"], manifest["export_height"]), (16, 24))
            self.assertEqual(manifest["downscale_mode"], "nearest")
            with Image.open(root / "animation.webp") as image:
                self.assertEqual(image.size, (16, 24))

    def test_contains_without_stretching_and_keeps_bottom_anchor(self):
        result = fit_export_frame(Image.new("RGBA", (20, 40), (255, 0, 0, 255)), 40, 40, "nearest")
        self.assertEqual(result.getbbox(), (10, 0, 30, 40))
        result = fit_export_frame(Image.new("RGBA", (40, 20), (255, 0, 0, 255)), 40, 40, "smooth")
        self.assertEqual(result.getbbox(), (0, 20, 40, 40))

    def test_rejects_overflow_and_too_small_grids_without_replacing_assets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_job(root, 2)
            curation = load_curation(root)
            rebuild_exports(root, curation, 2, 12, cell_size=64)
            before = (root / "sprite_sheet.png").read_bytes()
            for kwargs in ({"frame_width": 32, "sheet_width": 63},
                           {"frame_width": 16384}, {"sheet_width": 64000001}):
                with self.assertRaises(ValueError):
                    rebuild_exports(root, curation, 2, 12, **kwargs)
                self.assertEqual(before, (root / "sprite_sheet.png").read_bytes())
            self.assertFalse(list(root.glob(".export-*")))
        self.assertEqual(export_layout(2, 2, 256, 1, 1), (1, 1, 2, 1, 1))


if __name__ == "__main__":
    unittest.main()
