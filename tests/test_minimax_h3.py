from __future__ import annotations

import tempfile
import json
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app import packs
from app.activity import h3_phase_progress, h3_sampling_progress
from app.main import status
from app.minimax_workflow import (
    H3_I2V_LORA,
    H3_REF_LORA,
    build_h3_first_frame_workflow,
    build_h3_reference_workflow,
)
from app.presets import list_presets
from app.video_models import compile_prompt, h3_grid_frames, prepare_h3_driving_video, validate_video_frames


class MiniMaxH3Test(unittest.TestCase):
    def test_h3_inbetween_retains_native_video_and_generated_timestamps(self):
        import app.main as main
        from app.pipeline import load_curation
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            masters = root / "master_frames"
            masters.mkdir()
            for n, color in enumerate(("red", "blue")):
                Image.new("RGBA", (160, 90), color).save(masters / f"frame_{n:03d}.png")
            items = load_curation(root)
            graph = {}
            def queue(workflow):
                graph.update(workflow)
                return "test-prompt"
            def download(history, path):
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (160, 90))
                for n in range(124):
                    frame = np.full((90, 160, 3), 128, dtype=np.uint8)
                    frame[15:75, 50:110] = (50+n, 30, 230)
                    writer.write(frame)
                writer.release()
                return path
            with patch.object(main, "_require_h3_endpoints"), patch.object(main, "ensure_comfy_running"), patch.object(main, "free_memory"), \
                 patch.object(main, "upload_image", side_effect=lambda path: path.name), patch.object(main, "queue_prompt", side_effect=queue), \
                 patch.object(main, "wait_for_prompt", return_value={}), patch.object(main, "download_generated_video", side_effect=download):
                saved, generated = main._generate_inbetween(root, masters / "frame_000.png", masters / "frame_001.png",
                    items[0]["item_id"], "crouch", 7, 3, "none", 28, 20)
            self.assertEqual(len(generated), 3)
            self.assertEqual([saved[0]["item_id"], saved[-1]["item_id"]], [items[0]["item_id"], items[1]["item_id"]])
            self.assertEqual(graph["13"]["inputs"]["last_frame"], ["16", 0])
            metadata = [json.loads((root / "generated_frames" / f"{source['source_id']}.json").read_text()) for source in generated]
            self.assertEqual([m["source_index"] for m in metadata], [31, 62, 92])
            self.assertTrue((root / metadata[0]["source_video"]).is_file())
            self.assertEqual(metadata[0]["source_frame_count"], 124)
            self.assertEqual(generated[0]["generation_source"], metadata[0])
            self.assertAlmostEqual(metadata[0]["source_duration_seconds"], 124/24, places=5)
            self.assertAlmostEqual(metadata[0]["source_timestamp"], 31/24, places=5)
            self.assertFalse(list(root.glob(".h3-transition-*")))

    def test_ref2v_graph_uses_fast_local_stack(self):
        graph = build_h3_reference_workflow("character.png", "prompt", 42, 124)
        self.assertEqual(graph["1"]["class_type"], "UNETLoader")
        self.assertFalse([node["class_type"] for node in graph.values() if "KJ" in node["class_type"] or "VHS" in node["class_type"]])
        self.assertEqual(graph["2"]["inputs"]["reuse_threshold"], 0.3)
        self.assertEqual(graph["3"]["inputs"]["lora_name"], H3_REF_LORA)
        self.assertEqual(graph["4"]["inputs"]["shift_video"], 12.0)
        self.assertEqual(graph["8"]["inputs"]["sampler_name"], "euler")
        self.assertEqual(graph["9"]["inputs"]["scheduler"], "beta")
        self.assertEqual(graph["9"]["inputs"]["steps"], 4)
        self.assertEqual(graph["13"]["inputs"]["width"], 768)
        self.assertEqual(graph["13"]["inputs"]["length"], 124)

    def test_guided_ref2v_graph_assigns_picture_and_video_roles(self):
        graph = build_h3_reference_workflow("character.png", "prompt", 42, 192, "guide.mp4")
        inputs = graph["13"]["inputs"]
        self.assertEqual(inputs["ref_images.ref_image_0"], ["15", 0])
        self.assertEqual(inputs["ref_videos.ref_video_0"], ["16", 0])
        self.assertEqual((graph["160"]["class_type"], graph["160"]["inputs"]["file"]), ("LoadVideo", "guide.mp4"))
        self.assertEqual(graph["16"]["inputs"]["length"], 192)

    def test_first_frame_graph_anchors_last_frame_only_when_requested(self):
        loop_graph = build_h3_first_frame_workflow("character.png", "prompt", 7, 192, True)
        hold_graph = build_h3_first_frame_workflow("character.png", "prompt", 7, 124, False)
        self.assertEqual(loop_graph["3"]["inputs"]["lora_name"], H3_I2V_LORA)
        self.assertEqual(loop_graph["4"]["inputs"]["shift_video"], 6.0)
        self.assertEqual(loop_graph["13"]["inputs"]["last_frame"], ["15", 0])
        self.assertNotIn("last_frame", hold_graph["13"]["inputs"])

    def test_distinct_first_last_images_have_separate_native_inputs(self):
        graph = build_h3_first_frame_workflow("stand.png", "crouch", 7, last_image_name="crouch.png")
        self.assertEqual(graph["13"]["class_type"], "MiniMaxH3ImageToVideo")
        self.assertEqual(graph["13"]["inputs"]["first_frame"], ["15", 0])
        self.assertEqual(graph["13"]["inputs"]["last_frame"], ["16", 0])
        self.assertEqual(graph["16"]["inputs"]["image"], "crouch.png")
        with self.assertRaises(ValueError):
            build_h3_first_frame_workflow("stand.png", "crouch", 7, anchor_last_frame=True, last_image_name="crouch.png")
        prompt = compile_prompt("Crouch down", "hold", True, "first_last", 124)
        self.assertTrue(prompt.startswith("How the reference pictures align"))
        self.assertIn("aligns with the 5.17-second mark", prompt)
        self.assertNotIn("returns exactly to the opening", prompt)

    def test_provider_prompt_compilers_and_raw_passthrough(self):
        raw = "  Tap the left foot twice.  "
        self.assertEqual(compile_prompt(raw, "loop", False, "reference", 124), raw.strip())
        ref = compile_prompt(raw, "loop", True, "reference", 124)
        self.assertIn("<Subject 1>", ref)
        self.assertIn("<Picture 1>", ref)
        self.assertIn("5.17-second", ref)
        i2v = compile_prompt(raw, "hold", True, "first_frame", 192)
        self.assertTrue(i2v.startswith("For the target video, at 0.00 seconds"))
        self.assertIn("integrated_multimodal_description", i2v)
        guided = compile_prompt(raw, "loop", True, "reference", 124, guided=True)
        self.assertIn("<Video 1>", guided)
        self.assertIn("attribute_transfer", guided)
        for prompt in (ref, i2v, guided):
            for negative in (" no ", "do not", "never", "without"):
                self.assertNotIn(negative, prompt.lower())  # H3 has no negative conditioning

    def test_frame_rules_follow_the_h3_grid(self):
        self.assertEqual(validate_video_frames(124), 124)
        self.assertEqual(validate_video_frames(192), 192)
        self.assertEqual(validate_video_frames(141, guided=True), 141)
        self.assertEqual(h3_grid_frames(150), 158)
        for frames in (49, 141):
            with self.assertRaisesRegex(ValueError, "124 or 192"):
                validate_video_frames(frames)
        with self.assertRaisesRegex(ValueError, "17n"):
            validate_video_frames(150, guided=True)

    def test_h3_progress_reads_four_step_sampler(self):
        self.assertEqual(h3_sampling_progress("Sampling 0/4\nSampling 3/4"), 3)
        self.assertEqual(h3_sampling_progress("Sampling 4/4"), 4)
        self.assertEqual(h3_phase_progress("preparing_reference", 0), 1)
        self.assertEqual(h3_phase_progress("generating", 3), 4)
        self.assertEqual(h3_phase_progress("processing", 4), 6)

    def test_status_describes_h3(self):
        with patch.object(packs, "active", return_value=packs.get(packs.H3)):  # whichever model this computer uses
            providers = status()["video_models"]
        self.assertEqual(set(providers), {"minimax_h3"})
        self.assertEqual(providers["minimax_h3"]["frame_rule"], "17n+5")
        self.assertEqual(providers["minimax_h3"]["resolution"], [768, 768])
        self.assertTrue(providers["minimax_h3"]["conditioning_modes"]["first_last"]["requires_last_image"])

    def test_presets_recommend_h3_lengths(self):
        presets = {preset["id"]: preset for preset in list_presets()}
        self.assertEqual(presets["idle"]["recommendations"]["video_frames"], 124)
        self.assertEqual(presets["death_left"]["recommendations"]["video_frames"], 192)
        self.assertEqual({preset["recommendations"]["video_frames"] for preset in presets.values()}, {124, 192})

    def test_guided_preprocessing_letterboxes_and_pads_short_clip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "guide.mp4"
            target = root / "prepared.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (160, 90))
            for index in range(24):
                frame = np.full((90, 160, 3), 40 + index, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            metadata = prepare_h3_driving_video(source, target, seamless_loop=False)
            self.assertTrue(target.is_file())
            self.assertEqual(metadata["effective_frame_count"], 124)
            self.assertEqual(metadata["driving_reference_treatment"], "held_final_pose_to_minimum")
            capture = cv2.VideoCapture(str(target))
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 768)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), 768)
            capture.release()


if __name__ == "__main__":
    unittest.main()
