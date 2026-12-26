import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from pydantic import ValidationError

from app import video_matte
from app.game_models import CharacterProfile
from app.pipeline import process_video, remove_background
from app.video_matte import compose, hybrid_alpha, prompts_for, workflow

GREEN = (40, 230, 60)


def green_frame(x: int, size: int = 64) -> np.ndarray:
    frame = np.zeros((size, size, 3), np.uint8)
    frame[:] = GREEN
    frame[16:48, x:x + 20] = (200, 190, 170)  # pale cloth
    return frame


def square(x: int, size: int = 64) -> np.ndarray:
    mask = np.zeros((size, size), np.uint8)
    mask[16:48, x:x + 20] = 255
    return mask


class HybridAlphaTest(unittest.TestCase):
    def test_inside_is_solid_and_edge_band_keeps_the_soft_matte(self):
        matte = square(20).astype(np.float32)
        matte[16:48, 20:40] = 140  # a translucent matte inside the silhouette
        member = matte > 127
        alpha = hybrid_alpha(matte.astype(np.uint8), member, np.full(matte.shape, 200.0), None)
        self.assertEqual(alpha[30, 30], 255)
        self.assertEqual(alpha[30, 20], 140)  # the outermost member column stays soft
        self.assertEqual(alpha[30, 10], 0)

    def test_veto_clears_pixels_near_a_saturated_key(self):
        member = np.ones((8, 8), bool)
        distance = np.full((8, 8), 200.0)
        distance[4, 4] = 10.0  # a gap between ladder rails: backdrop colour inside the silhouette
        alpha = hybrid_alpha(np.full((8, 8), 255, np.uint8), member, distance, 45.0)
        self.assertEqual(alpha[4, 4], 0)
        self.assertEqual(alpha[2, 2], 255)
        self.assertEqual(hybrid_alpha(np.full((8, 8), 255, np.uint8), member, distance, None)[4, 4], 255)


class PromptTest(unittest.TestCase):
    def test_video_matte_tracks_nothing_and_character_only_adds_props_once(self):
        self.assertEqual(prompts_for("video_matte", ["sword"]), [])
        self.assertEqual(prompts_for("character_only", ["sword", " Sword ", "", "backpack"]),
                         ["character", "sword", "backpack"])

    def test_workflow_has_one_sam_pass_per_prompt(self):
        graph = workflow("clip.mp4", "seed.png", ["character", "sword"])
        self.assertEqual(graph["seed"]["inputs"]["image"], "seed.png")
        self.assertEqual(graph["matanyone"]["class_type"], "SpriteStudioMatAnyone")
        self.assertEqual(graph["text_1"]["inputs"]["text"], "sword")
        self.assertIn("sam_1", graph)
        self.assertNotIn("sam", workflow("clip.mp4", "seed.png", []))

    def test_profile_props_reach_character_only(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            self.assertEqual(video_matte.profile_props(job), [])
            (job / "profile_snapshot.json").write_text(json.dumps({"matte_props": ["sword"]}), encoding="utf-8")
            self.assertEqual(video_matte.profile_props(job), ["sword"])

    def test_profile_rejects_comma_lists_as_one_prop(self):
        base = {"character_id": "hero", "profile_id": "hero", "standing_height": 100}
        self.assertEqual(CharacterProfile(**base, matte_props=["sword"]).matte_props, ["sword"])
        with self.assertRaises(ValidationError):
            CharacterProfile(**base, matte_props=["sword, shield"])


class ComposeTest(unittest.TestCase):
    def test_pale_cloth_on_green_is_kept_solid_with_its_own_colour(self):
        frame = green_frame(20)
        rgba = compose([frame], [square(20)], None, "#28e63c")[0]
        self.assertEqual(rgba[30, 30, 3], 255)
        np.testing.assert_allclose(rgba[30, 30, :3], (200, 190, 170), atol=2)
        self.assertEqual(rgba[5, 5, 3], 0)

    def test_character_only_uses_the_sam_mask_for_membership(self):
        frame = green_frame(20)
        frame[0:64, 50:54] = (60, 60, 60)  # a ladder rail the matte includes
        matte = np.maximum(square(20), np.pad(np.full((64, 4), 255, np.uint8), ((0, 0), (50, 10))))
        kept = compose([frame], [matte], None, None)[0]
        cut = compose([frame], [matte], [square(20)], None)[0]
        self.assertEqual(kept[30, 52, 3], 255)
        self.assertEqual(cut[30, 52, 3], 0)
        self.assertEqual(cut[30, 30, 3], 255)

    def test_green_seen_inside_the_silhouette_turns_transparent(self):
        frame = green_frame(20)
        frame[28:32, 28:32] = (60, 200, 70)  # backdrop seen through a hair loop, darker than the key
        rgba = compose([frame], [square(20)], None, "#28e63c")[0]
        self.assertLess(rgba[30, 30, 3], 64)
        self.assertEqual(rgba[20, 24, 3], 255)

    def test_unmixing_does_not_overshoot_into_magenta(self):
        key = np.array([40.0, 230.0, 60.0])
        unmixed = np.array([[[200.0, 90.0, 190.0]]])  # what too low an alpha makes of a grey edge pixel
        fixed = video_matte.clamp_overshoot(unmixed, np.array([[[150.0, 150.0, 150.0]]]), key)
        self.assertLessEqual(min(fixed[0, 0, 0], fixed[0, 0, 2]) - fixed[0, 0, 1], 8.0)
        skin = np.array([[[220.0, 160.0, 150.0]]])  # genuinely pink stays as it was
        np.testing.assert_allclose(video_matte.clamp_overshoot(skin, skin, key), skin)

    def test_grey_keys_are_left_to_the_models(self):
        self.assertIsNone(video_matte.coverage(np.full((2, 2, 3), 128.0), np.array([128.0, 128.0, 128.0])))

    def test_a_painted_grey_straddling_128_is_neutral(self):
        from app.pipeline import key_hue_excess
        warm_grey = np.array([128.0, 123.0, 117.0])  # border median of a grey render with a warm floor and wall
        self.assertIsNone(key_hue_excess(np.full((2, 2, 3), 200.0), warm_grey))
        self.assertFalse(video_matte.saturated(warm_grey))
        self.assertTrue(video_matte.saturated(np.array([8.0, 162.0, 24.0])))

    def test_scenery_on_the_border_does_not_move_the_key(self):
        frame = green_frame(20)
        frame[:] = (22, 255, 22)  # the painted sky
        frame[48:] = (9, 101, 24)  # a darker green ground strip and wall cover most of the border
        frame[:, 40:] = (9, 101, 24)
        np.testing.assert_allclose(video_matte.backdrop(frame, "#00ff00"), (22, 255, 22))
        sky = np.full_like(frame, (22, 255, 22))
        np.testing.assert_allclose(video_matte.clip_backdrop([frame, frame, sky, sky, sky], "#00ff00"), (22, 255, 22))

    def test_single_frames_fall_back_to_chroma(self):
        frame = green_frame(20)
        for mode in video_matte.VIDEO_MODES:
            np.testing.assert_array_equal(remove_background(frame, mode, None, 28, 20),
                                          remove_background(frame, "chroma", None, 28, 20))


class MatteVideoTest(unittest.TestCase):
    def _clip(self, path: Path, count: int = 6) -> list[np.ndarray]:
        frames = [green_frame(10 + 4 * i) for i in range(count)]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 64))
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        return frames

    def _comfy(self, masks: dict[str, list[np.ndarray]]):
        graphs = []
        patches = [
            mock.patch.multiple(video_matte, missing=lambda: None, CORRIDORKEY_WEIGHTS=Path("Z:/no/corridorkey.safetensors")),
            mock.patch("app.comfy_client.upload_image", return_value="seed.png"),
            mock.patch("app.comfy_client.queue_prompt", side_effect=lambda graph: graphs.append(graph) or "id"),
            mock.patch("app.comfy_client.wait_for_prompt", return_value={}),
            mock.patch.object(video_matte, "_node_masks", side_effect=lambda history, node: masks[node]),
        ]
        return patches, graphs

    def test_matte_video_returns_a_frame_per_clip_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            frames = self._clip(video)
            masks = {"matte": [square(10 + 4 * i) for i in range(6)], "sam_0": [square(10 + 4 * i) for i in range(6)],
                     "sam_1": [np.zeros((64, 64), np.uint8)] * 6}
            patches, graphs = self._comfy(masks)
            with patches[0], patches[1], patches[2], patches[3], patches[4]:
                out = video_matte.matte_video(video, "character_only", None, 28, 20, ["sword"])
            self.assertEqual(len(out), len(frames))
            self.assertEqual(out[3][30, 25, 3], 255)
            self.assertEqual(graphs[0]["text_1"]["inputs"]["text"], "sword")

    def test_a_high_chroma_threshold_does_not_drop_pale_cloth_from_the_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            frames = self._clip(video)
            for frame in frames:
                frame[16:48, 10:40][frame[16:48, 10:40, 1] < 220] = (150, 200, 150)  # ~145 from the key
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 64))
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            seeds = []
            patches, _ = self._comfy({"matte": [square(10 + 4 * i) for i in range(6)]})
            upload = mock.patch("app.comfy_client.upload_image",
                                side_effect=lambda path: seeds.append(cv2.imread(str(path), 0)) or "seed.png")
            with patches[0], upload, patches[2], patches[3], patches[4]:
                video_matte.matte_video(video, "video_matte", None, 185, 8)
            self.assertGreater((seeds[0] > 127).sum(), 400)

    def test_a_short_matte_is_an_error_not_a_misaligned_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            self._clip(video)
            patches, _ = self._comfy({"matte": [square(10)] * 5})
            with patches[0], patches[1], patches[2], patches[3], patches[4], self.assertRaises(ValueError):
                video_matte.matte_video(video, "video_matte", None, 28, 20)

    def test_green_clips_take_corridorkey_colour_but_keep_our_alpha(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            self._clip(video)
            weights = Path(directory) / "corridorkey.safetensors"
            weights.write_bytes(b"x")
            grey = [np.full((64, 64, 3), 128, np.uint8)] * 6
            ck_alpha = [square(10 + 4 * i) for i in range(6)]
            ck_alpha[0][16:48, 10:14] = 10  # too thin to trust its colour there
            masks = {"matte": [square(10 + 4 * i) for i in range(6)], "ck_colour": grey, "ck_alpha": ck_alpha}
            patches, graphs = self._comfy(masks)
            images = mock.patch.object(video_matte, "_node_images",
                                       side_effect=lambda history, node, colour=False: masks[node])
            with patches[0], patches[1], patches[2], patches[3], patches[4], images, \
                    mock.patch.object(video_matte, "CORRIDORKEY_WEIGHTS", weights):
                out = video_matte.matte_video(video, "video_matte", "#28e63c", 28, 20)
            self.assertEqual(graphs[1]["corridorkey"]["class_type"], "SpriteStudioCorridorKey")
            np.testing.assert_array_equal(out[2][30, 25, :3], (128, 128, 128))
            self.assertEqual(out[2][30, 25, 3], 255)
            self.assertNotEqual(tuple(out[0][30, 11, :3]), (128, 128, 128))

    def test_grey_keys_skip_corridorkey(self):
        self.assertFalse(video_matte.green_screen(np.array([128.0, 128.0, 128.0])))
        self.assertFalse(video_matte.green_screen(np.array([255.0, 0.0, 255.0])))
        self.assertTrue(video_matte.green_screen(np.array([21.0, 255.0, 12.0])))

    def test_missing_matanyone_is_reported_before_any_work(self):
        with mock.patch.object(video_matte, "MATANYONE_WEIGHTS", Path("Z:/nowhere/matanyone2.pth")):
            with self.assertRaisesRegex(ValueError, "setup-matting.ps1"):
                video_matte.matte_video(Path("Z:/nowhere/clip.mp4"), "video_matte", None, 28, 20)

    def test_process_video_picks_the_selected_frames_from_the_matted_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.avi"
            frames = self._clip(video, 12)
            job = root / "job"
            job.mkdir()
            matted = [np.dstack([frame, square(10 + 4 * index)]) for index, frame in enumerate(frames)]
            with mock.patch("app.video_matte.matte_video", return_value=matted) as matte:
                source, _ = process_video(video, job, frame_count=4, columns=2, cell_size=64, background_mode="video_matte",
                                          position_lock=False)
            self.assertEqual(matte.call_args.args[1], "video_matte")
            self.assertEqual(source.processing_settings["background_mode"], "video_matte")
            self.assertEqual(len(source.selected_indices), 4)


if __name__ == "__main__":
    unittest.main()
