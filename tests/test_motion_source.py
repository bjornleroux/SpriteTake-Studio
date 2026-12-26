from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app import motion_source
from app.minimax_workflow import H3_FUN_CONTROLNET, H3_REF_LORA, build_h3_control_workflow
from app.motion_source import KIMODO_MAX_FRAMES, kimodo_action, kimodo_recipe, motion_source_record, motion_timeline
from app.video_models import compile_prompt

NEGATIVES = (" no ", "do not", "never", "without")  # H3 has no negative conditioning


class MotionSourceTest(unittest.TestCase):
    def test_control_graph_patches_ref2v_with_the_fun_controlnet(self):
        graph = build_h3_control_workflow("hero.png", "prompt", 5, "control.mp4", 124, 0.9, ["hub.png"])
        self.assertNotIn("2", graph)  # EasyCache skips steps the control patch must see
        self.assertEqual(graph["3"]["inputs"]["model"], ["1", 0])
        self.assertEqual(graph["3"]["inputs"]["lora_name"], H3_REF_LORA)
        self.assertEqual(graph["40"]["inputs"]["name"], H3_FUN_CONTROLNET)
        patch_inputs = graph["41"]["inputs"]
        self.assertEqual(graph["41"]["class_type"], "MiniMaxH3FunControlNetApply")
        self.assertEqual((patch_inputs["model"], patch_inputs["control_video"], patch_inputs["strength"]), (["4", 0], ["16", 0], 0.9))
        self.assertEqual(graph["10"]["inputs"]["model"], ["41", 0])
        self.assertEqual(graph["16"]["inputs"]["length"], 124)
        inputs = graph["13"]["inputs"]
        self.assertEqual((inputs["ref_images.ref_image_0"], inputs["ref_images.ref_image_1"]), (["15", 0], ["31", 0]))
        self.assertNotIn("ref_videos.ref_video_0", inputs)

    def test_timeline_replaces_the_generic_phases(self):
        timeline = "From 0.0s to 5.2s, the character walks in place at a steady, even pace."
        prompt = compile_prompt("A brisk walk", "loop", True, "reference", 124, timeline=timeline)
        self.assertIn("A brisk walk. " + timeline, prompt)
        self.assertNotIn("anticipates", prompt)
        self.assertNotIn("returns exactly to the opening pose", prompt)
        self.assertNotIn("<Video 1>", prompt)


def kimodo_motion(recipe: dict) -> dict:
    return {"schema": "sprite-studio-motion-1", "source": "kimodo", "clip": None, "kind": "generated", "fps": 24,
            "frames": recipe["frames"], "cycle_frames": None, "events": {"duration_seconds": 5.17, "airborne_seconds": 0.4},
            "proportions": None, "recipe": recipe, "generation": {"model": "kimodo-soma-rp"},
            "provenance": {"engine": "Kimodo-SOMA-RP (nv-tlabs/kimodo)", "prompt": recipe["prompt"], "seed": recipe["seed"]}}


class KimodoSourceTest(unittest.TestCase):
    def test_recipe_checks_prompt_length_and_duration(self):
        recipe = kimodo_recipe("  A person   does a forward roll. ", 1.24, seed=4)
        self.assertEqual((recipe["source"], recipe["prompt"], recipe["seed"], recipe["frames"]),
                         ("kimodo", "A person does a forward roll.", 4, 124))
        with self.assertRaisesRegex(ValueError, "Describe the motion"):
            kimodo_recipe("   ", 1.24)
        with self.assertRaisesRegex(ValueError, "at most 10 seconds"):
            kimodo_recipe("A person walks forward.", 1.24, frames=KIMODO_MAX_FRAMES + 17)
        with self.assertRaisesRegex(ValueError, "head_length"):
            kimodo_recipe("A person walks forward.", 1.24, {"hip": 0.47, "shoulder": 0.77, "eye": 0.89, "arm": 0.32})
        fractions = {"hip": 0.47, "shoulder": 0.77, "eye": 0.89, "arm": 0.32, "head_length": 0.2, "extra": 1}
        self.assertEqual(kimodo_recipe("A person walks forward.", 1.24, fractions)["body_fractions"],
                         {"hip": 0.47, "shoulder": 0.77, "eye": 0.89, "arm": 0.32, "head_length": 0.2})
        with self.assertRaisesRegex(ValueError, "between 0.3 and 3"):
            kimodo_recipe("A person walks forward.", 9.0)

    def test_timeline_uses_the_prompt_as_the_action(self):
        self.assertEqual(kimodo_action("A person does a forward roll on the ground."), "does a forward roll on the ground")
        self.assertEqual(kimodo_action("An old man walks forward"), "walks forward")
        self.assertEqual(kimodo_action("Jumps twice."), "jumps twice")
        text = motion_timeline(kimodo_motion(kimodo_recipe("A person does a forward roll.", 1.24)))
        self.assertIn("From 0.0s to 5.2s, the character does a forward roll", text)
        for negative in NEGATIVES:
            self.assertNotIn(negative, text.lower())

    def test_record_names_the_prompt_and_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            job_dir = Path(directory)
            record = motion_source_record(kimodo_motion(kimodo_recipe("A person runs forward.", 1.24, seed=7)),
                                          job_dir / "motion", job_dir)
        self.assertEqual((record["kind"], record["prompt"], record["seed"]), ("kimodo", "A person runs forward.", 7))
        self.assertEqual(record["control_video_url"], "motion/control.mp4")

    def test_a_step_that_takes_too_long_says_what_to_do(self):
        slow = subprocess.TimeoutExpired("step", 600)
        done = subprocess.CompletedProcess("step", 0, "", "")
        for results, advice in (([slow], "17.5 GB"), ([done, slow], "uv sync")):
            with self.subTest(advice), tempfile.TemporaryDirectory() as directory, \
                    patch.object(motion_source, "kimodo_available", return_value=None), \
                    patch.object(motion_source.subprocess, "run", side_effect=results), \
                    self.assertRaisesRegex(RuntimeError, f"stopped after 10 minutes.*{advice}"):
                motion_source.generate_motion_guide({"source": "kimodo"}, Path(directory))


class MotionRouteTest(unittest.TestCase):
    def post(self, **form):
        image = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(image, format="PNG")
        files = {"reference": ("hero.png", image.getvalue(), "image/png")}
        if form.pop("driving", False):
            files["driving_video"] = ("clip.mp4", b"0", "video/mp4")
        return TestClient(main.app).post("/api/generate-guided", files=files,
                                         data={"motion_source": "kimodo", "motion_prompt": "A person runs.", **form})

    def test_rejects_bad_combinations_before_any_work(self):
        self.assertEqual(self.post(motion_source="motionbricks", motion_clip="walk_loop").status_code, 422)  # seed clips are gone
        self.assertEqual(self.post(driving=True).status_code, 422)
        self.assertEqual(self.post(motion_prompt="").status_code, 422)
        self.assertEqual(self.post(body_fractions="{\"hip\": 0.5}").status_code, 422)
        self.assertEqual(self.post(character_height_m="12").status_code, 422)
        self.assertEqual(self.post(video_frames="294").status_code, 422)
        self.assertEqual(self.post(motion_source="upload").status_code, 422)  # no driving clip

    def test_kimodo_renders_through_the_control_workflow_and_records_the_motion(self):
        graphs, recipes = [], []

        def fake_motion(recipe, out_dir):
            recipes.append(recipe)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "control.mp4").write_bytes(b"0")
            record = kimodo_motion(recipe)
            (out_dir / "motion.json").write_text(json.dumps(record))
            return record

        def download(history, path):
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (128, 128))
            for n in range(124):
                frame = np.full((128, 128, 3), 128, dtype=np.uint8)
                frame[30:110, 40 + n % 8:80 + n % 8] = (40, 30, 200)
                writer.write(frame)
            writer.release()
            return path

        with tempfile.TemporaryDirectory() as directory,                 patch.object(main, "JOBS_DIR", Path(directory)),                 patch.object(main, "kimodo_available", return_value=None),                 patch.object(main, "generate_motion_guide", side_effect=fake_motion),                 patch.dict(main.MODEL_PATHS, {name: Path(__file__) for name in main.MODEL_PATHS}),                 patch.object(main, "ensure_comfy_running"), patch.object(main, "free_memory"),                 patch.object(main, "upload_image", side_effect=lambda path: path.name),                 patch.object(main, "queue_prompt", side_effect=lambda graph: graphs.append(graph) or "p"),                 patch.object(main, "wait_for_prompt", return_value={}),                 patch.object(main, "download_generated_video", side_effect=download):
            response = self.post(motion_source="kimodo", motion_prompt="A person does a forward roll.", motion_seed="5",
                                 character_height_m="1.24", background_mode="none", frame_count="8")
            self.assertEqual(response.status_code, 200, response.text)
            job_dir = Path(directory) / response.json()["job_id"]
            generation = json.loads((job_dir / "generation.json").read_text())
        self.assertEqual((recipes[0]["source"], recipes[0]["seed"]), ("kimodo", 5))
        self.assertEqual(graphs[0]["41"]["class_type"], "MiniMaxH3FunControlNetApply")
        self.assertEqual(graphs[0]["41"]["inputs"]["strength"], 1.0)
        self.assertEqual(graphs[0]["160"]["inputs"]["file"], "control.mp4")
        self.assertIn("the character does a forward roll", graphs[0]["13"]["inputs"]["prompt"])
        self.assertEqual(generation["video_model"], "minimax_h3")
        self.assertEqual(generation["control_type"], "fun_controlnet_union_pose")
        self.assertEqual(generation["driving_video_url"], "motion/control.mp4")
        self.assertEqual(generation["motion_source"]["kind"], "kimodo")
        self.assertEqual(generation["driving_reference_treatment"], "kimodo_keypoints_24fps")
        self.assertFalse(generation["seamless_loop"])
        self.assertNotIn("easycache", generation["sampler_settings"])


if __name__ == "__main__":
    unittest.main()
