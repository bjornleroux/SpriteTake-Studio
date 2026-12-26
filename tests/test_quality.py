import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.quality import (build_qwen_pose_workflow, normalize_reference, orientation_from_preset, prepare_h3_endpoint_pair,
                         qwen_preparation_prompt)


class QualityTest(unittest.TestCase):
    def test_h3_endpoint_pair_preserves_shared_scale_and_ground(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, height in [("stand", 200), ("crouch", 100)]:
                rgba = np.zeros((384, 256, 4), dtype=np.uint8)
                rgba[300-height:300, 100:150] = (240, 40, 20, 255)
                Image.fromarray(rgba).save(root / f"{name}.png")
            details = prepare_h3_endpoint_pair(root / "stand.png", root / "crouch.png", root / "a.png", root / "b.png")
            self.assertEqual(details["scale"], 2)
            bounds = []
            for name in ("a", "b"):
                with Image.open(root / f"{name}.png") as image:
                    rgb = np.asarray(image)
                ys, xs = np.where(rgb[:, :, 0] > 200)
                bounds.append((xs.min(), ys.min(), xs.max(), ys.max()))
            self.assertEqual(bounds[0][3], bounds[1][3])
            self.assertEqual(bounds[0][0], bounds[1][0])
            self.assertAlmostEqual((bounds[0][3]-bounds[0][1]+1)/(bounds[1][3]-bounds[1][1]+1), 2, delta=.03)

    def test_builds_local_qwen_2511_preparation_graph(self):
        workflow = build_qwen_pose_workflow(
            "reference.png", qwen_preparation_prompt("left"), 99, orientation="left"
        )

        self.assertEqual(workflow["1"]["inputs"]["unet_name"], "qwen_image_edit_2511_int8_convrot.safetensors")
        self.assertEqual(workflow["2"]["inputs"]["lora_name"], "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors")
        self.assertEqual(workflow["6"]["class_type"], "TextEncodeQwenImageEdit")
        self.assertEqual(workflow["8"]["class_type"], "VAEEncode")
        self.assertEqual(workflow["10"]["inputs"]["steps"], 4)
        self.assertEqual(workflow["10"]["inputs"]["seed"], 99)
        self.assertEqual(workflow["10"]["inputs"]["denoise"], 1.0)
        self.assertEqual(workflow["12"]["class_type"], "SaveImage")
        self.assertIn("left-facing side profile", workflow["6"]["inputs"]["prompt"])

        preserve = build_qwen_pose_workflow(
            "reference.png", qwen_preparation_prompt("preserve"), 99, orientation="preserve"
        )
        self.assertEqual(preserve["10"]["inputs"]["denoise"], 0.35)

    def test_qwen_preserve_orientation_is_a_hard_constraint(self):
        prompt = qwen_preparation_prompt("preserve")

        self.assertIn("HARD ORIENTATION CONSTRAINT", prompt)
        self.assertIn("exact camera-relative facing angle", prompt)
        self.assertIn("Do not rotate", prompt)
        self.assertIn("Add no bag, pouch, belt", prompt)

    def test_reference_normalization_preserves_full_character_and_reports_small_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            destination = Path(directory) / "prepared.png"
            rgba = np.zeros((400, 300, 4), dtype=np.uint8)
            rgba[80:360, 110:190] = (235, 110, 50, 255)
            Image.fromarray(rgba, mode="RGBA").save(source)

            details = normalize_reference(source, destination, 1024)

            self.assertTrue(details["small_source_warning"])
            self.assertEqual(details["prepared_width"], 1024)
            with Image.open(destination) as prepared:
                self.assertEqual(prepared.size, (1024, 1024))
                pixels = np.asarray(prepared.convert("RGB"))
            foreground = np.linalg.norm(pixels.astype(np.float32) - 128.0, axis=2) > 20
            ys, xs = np.where(foreground)
            self.assertGreater(int(ys.max() - ys.min()), 760)
            self.assertAlmostEqual(float(xs.mean()), 511.5, delta=2.0)

    def test_guided_reference_has_motion_safe_vertical_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            destination = Path(directory) / "guided.png"
            rgba = np.zeros((400, 300, 4), dtype=np.uint8)
            rgba[40:380, 110:190] = (235, 110, 50, 255)
            Image.fromarray(rgba, mode="RGBA").save(source)

            details = normalize_reference(
                source,
                destination,
                (1024, 576),
                foreground_height_fraction=0.68,
                ground_line_fraction=0.88,
            )

            self.assertEqual((details["prepared_width"], details["prepared_height"]), (1024, 576))
            with Image.open(destination) as prepared:
                pixels = np.asarray(prepared.convert("RGB"))
            foreground = np.linalg.norm(pixels.astype(np.float32) - 128.0, axis=2) > 20
            ys, _xs = np.where(foreground)
            self.assertGreater(int(ys.min()), 100)
            self.assertLess(int(ys.max()), 520)

    def test_auto_orientation_uses_preset_guidance(self):
        presets = [{"id": "walk_left", "orientation": "Start with a left-facing side-profile image"}]
        self.assertEqual(orientation_from_preset("auto", "walk_left", presets), "left")
        self.assertEqual(orientation_from_preset("right", "walk_left", presets), "right")


if __name__ == "__main__":
    unittest.main()
