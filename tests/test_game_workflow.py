import json
import tempfile
import unittest
import shutil
from unittest.mock import patch
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI
from fastapi.testclient import TestClient
from app.atlas import canonical_rgba, pack_frames, reconstruct
from app.game_models import CharacterProfile, Workflow, GameExport, Timing, Landmark, Point, Review, Support, Phase, StandingMeasurement, Hub
from app.game_routes import install_game_routes
from app import game_workflow as game
from app.pipeline import reset_curation, save_curation, process_video


class GameWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.jobs = self.root / "jobs"
        self.job = self.jobs / "aaaaaaaaaaaa"
        (self.job / "master_frames").mkdir(parents=True)
        (self.job / "source_frames").mkdir()
        for n in range(3):
            image = Image.new("RGBA", (12, 18))
            for y in range(3, 11):
                for x in range(3, 7):
                    image.putpixel((x, y), (200, 40+n, 30, 128 if x == 3 else 255))
            image.save(self.job / "master_frames" / f"frame_{n:03d}.png")
            image.convert("RGB").save(self.job / "source_frames" / f"frame_{n:03d}.png")
        self.curation = reset_curation(self.job)
        self.profile = CharacterProfile(character_id="test", profile_id="test", standing_height=8, physical_height_metres=1)
        self.settings = Workflow(profile_id="test")
        self.settings.calibration.standing_source_id = self.curation[0]["source_id"]
        self.settings.calibration.standing_height_source_pixels = 8
        self.settings.calibration.measurement_method = "manual head-to-ground"
        game.write_json(self.job / "source.json", {"width": 12, "height": 18, "master_width": 12, "master_height": 18,
                         "source_fps": 24, "selected_indices": [0, 12, 23], "selected_timestamps": [0, .5, 23/24], "duration_seconds": 1})
        game.save_workflow(self.job, self.settings, self.profile)

    def tearDown(self):
        self.temp.cleanup()

    def export(self, **kwargs):
        return game.build_export(self.job, GameExport(**kwargs))

    def manifest(self, result):
        return game.read_json(Path(result["asset_path"]) / "animation.json")

    def test_atlas_exact_partial_alpha_and_empty(self):
        frames = [Image.open(self.job / "master_frames" / f"frame_{n:03d}.png").copy() for n in range(3)]
        frames.append(Image.new("RGBA", (12, 18), (255, 12, 99, 0)))
        packed = pack_frames(frames, [{"x": 3.25, "y": 10.5}]*4, self.root / "atlas", 16, 2)
        pages = [Image.open(self.root / "atlas" / p["asset"]).copy() for p in packed["pages"]]
        self.assertGreater(len(pages), 1)
        for frame, record in zip(frames, packed["frames"]):
            np.testing.assert_array_equal(np.asarray(canonical_rgba(frame)), np.asarray(reconstruct(record, pages)))
            self.assertEqual(record["pivot"]["x"], 3.25)
        self.assertIsNone(packed["frames"][-1]["page"])

    def test_padding_does_not_change_packing_footprint(self):
        image = Image.open(self.job / "master_frames/frame_000.png").copy()
        padded = Image.new("RGBA", (40, 50))
        padded.paste(image, (9, 13))
        a = pack_frames([image], [{"x": 0, "y": 0}], self.root / "a")
        b = pack_frames([padded], [{"x": 9, "y": 13}], self.root / "b")
        self.assertEqual(a["pages"], b["pages"])
        self.assertEqual(a["stored_pixel_area"], b["stored_pixel_area"])
        self.assertEqual(b["frames"][0]["trim_rect"]["x"]-a["frames"][0]["trim_rect"]["x"], 9)

    def test_preserves_source_duration_with_three_samples(self):
        result = self.export()
        self.assertAlmostEqual(result["duration_seconds"], 1)
        manifest = self.manifest(result)
        self.assertEqual(sum(manifest["timing"]["preview_duration_ms"]), 1000)
        self.assertEqual(manifest["calibration"]["observed_standing_height"], 8)

    def test_canvas_size_never_changes_scale(self):
        a = self.manifest(self.export())
        self.settings.logical_height = 80
        game.save_workflow(self.job, self.settings, self.profile)
        b = self.manifest(self.export())
        self.assertEqual(a["packing"]["stored_pixel_area"], b["packing"]["stored_pixel_area"])
        self.assertEqual(a["packing"]["pages"], b["packing"]["pages"])
        self.assertEqual(b["packing"]["frames"][0]["logical_size"]["height"], 80)

    def test_uniform_rejects_smaller_cells(self):
        with self.assertRaisesRegex(ValueError, "smaller"):
            self.export(mode="uniform", frame_height=10)

    def test_timing_conflict_and_explicit_retime(self):
        self.settings.timing = Timing(policy="uniform", fps=24)
        game.save_workflow(self.job, self.settings, self.profile)
        with self.assertRaisesRegex(ValueError, "change source duration"):
            self.export()
        self.settings.timing = Timing(policy="retime", duration_seconds=.6)
        game.save_workflow(self.job, self.settings, self.profile)
        self.assertAlmostEqual(self.export()["duration_seconds"], .6)
        with self.assertRaises(ValueError):
            Timing(policy="uniform", duration_seconds=.7, frame_count=32, fps=24)

    def test_event_remap_and_invalidation(self):
        from app.game_models import Event
        self.settings.events = [Event(event_id="land", item_id=self.curation[1]["item_id"], name="landing")]
        game.save_workflow(self.job, self.settings, self.profile)
        save_curation(self.job, list(reversed(self.curation)))
        manifest = self.manifest(self.export())
        self.assertEqual(manifest["interactions"]["events"][0]["output_index"], 1)
        hidden = [i | {"enabled": False} if n == 1 else i for n, i in enumerate(self.curation)]
        save_curation(self.job, hidden)
        manifest = self.manifest(self.export())
        self.assertEqual(len(manifest["interactions"]["invalidated_markers"]), 1)
        validation = game.read_json(Path(game.read_json(self.job / "game_export.json")["asset_path"]) / "validation.json")
        self.assertEqual(validation["checks"]["annotations"]["status"], "failed")

    def test_strict_reviews_and_edit_invalidation(self):
        with self.assertRaisesRegex(ValueError, "Strict delivery blocked"):
            self.export(strict=True)
        initial = self.export()
        validation = game.read_json(Path(initial["asset_path"]) / "validation.json")
        reviews = {k: Review(status="overridden", reason="Fixture manual inspection", evidence="Verified pixels and intended pose")
                   for k, v in validation["checks"].items() if v["status"] not in {"passed", "overridden"}}
        game.record_reviews(self.job, reviews)
        self.assertEqual(self.export(strict=True)["validation_status"], "validated")
        save_curation(self.job, list(reversed(self.curation)))
        with self.assertRaises(ValueError):
            self.export(strict=True)

    def test_tracking_camera_root_are_applied_once(self):
        self.settings.controls.camera_mode = "tracking"
        self.settings.motion.policy = "authored_root"
        for n, item in enumerate(self.curation):
            self.settings.landmarks.append(Landmark(item_id=item["item_id"], name="root", position=Point(x=3, y=10)))
        self.settings.motion.static_features = {
            "ledge_a": {i["item_id"]: Point(x=10-2*n, y=4) for n, i in enumerate(self.curation)},
            "ledge_b": {i["item_id"]: Point(x=20-2*n, y=4) for n, i in enumerate(self.curation)}}
        game.save_workflow(self.job, self.settings, self.profile)
        manifest = self.manifest(self.export())
        self.assertEqual(manifest["motion"]["camera_offsets"], [[0, 0], [2, 0], [4, 0]])
        self.assertEqual(manifest["motion"]["root_offsets"], [[0, 0], [2, 0], [4, 0]])
        self.assertEqual([t["translation"] for t in manifest["motion"]["render_to_logical"]], [[0, 0]]*3)

    def test_guide_deformation_and_unsupported_zoom_fail(self):
        self.settings.controls.camera_mode = "tracking"
        self.settings.motion.static_features = {
            "a": {i["item_id"]: Point(x=10-2*n, y=4) for n, i in enumerate(self.curation)},
            "b": {i["item_id"]: Point(x=20+2*n, y=4) for n, i in enumerate(self.curation)}}
        _, tracking = game.estimate_camera(self.settings, self.curation)
        self.assertEqual(tracking["status"], "failed")
        self.settings.motion.unsupported_transform = "zoom detected"
        _, tracking = game.estimate_camera(self.settings, self.curation)
        self.assertEqual(tracking["status"], "failed")

    def test_missing_standing_measurement_is_unavailable(self):
        self.settings.calibration.standing_height_source_pixels = None
        game.save_workflow(self.job, self.settings, self.profile)
        manifest = self.manifest(self.export())
        self.assertIsNone(manifest["calibration"]["observed_standing_height"])
        self.assertIn("No standing", manifest["calibration"]["standing_unavailable_reason"])

    def test_profile_revisions_and_snapshot_are_immutable(self):
        a = game.save_profile(self.root, self.profile)
        b = game.save_profile(self.root, self.profile.model_copy(update={"standing_height": 16}))
        self.assertEqual(b["revision"], a["revision"]+1)
        self.assertEqual(game.get_profile(self.root, "test", a["revision"]).standing_height, 8)
        self.assertEqual(game.load_workflow(self.job)[1].standing_height, 8)
        other = CharacterProfile(character_id="other", profile_id="other", standing_height=100)
        self.assertEqual(game.save_profile(self.root, other)["revision"], 1)  # no built-in revision for any character
        self.assertEqual(game.save_profile(self.root, other)["revision"], 2)

    def test_proposals_unconfirmed_and_guides_separate(self):
        proposals = game.landmark_proposals(self.job)
        self.assertTrue(all(not p["confirmed"] for p in proposals["proposals"]))
        before = (self.job / "master_frames/frame_000.png").read_bytes()
        self.settings.guide.ground_y = 12
        self.settings.guide.ledge = Point(x=8, y=5)
        self.settings.guide.height_metres = .5
        game.save_workflow(self.job, self.settings, self.profile)
        result = game.guide_assets(self.job)
        self.assertEqual(len(result["layers"]), 3)
        self.assertEqual(before, (self.job / "master_frames/frame_000.png").read_bytes())

    def test_structured_prompts_do_not_conflict(self):
        self.settings.controls.camera_mode = "tracking"
        self.settings.controls.motion_mode = "in_place_gait"
        prompt = game.structured_prompt("Walk", self.settings, "pixel art", "loop")
        self.assertIn("as if on a treadmill", prompt)
        self.assertNotIn("Fixed orthographic", prompt)

    def test_phase_exports_are_standalone(self):
        self.settings.phases = [Phase(name="Air", start_item_id=self.curation[1]["item_id"], end_item_id=self.curation[2]["item_id"], playback="hold")]
        game.save_workflow(self.job, self.settings, self.profile)
        result = self.export()
        phase = game.read_json(Path(result["asset_path"]) / "phases/Air/animation.json")
        self.assertEqual(phase["timing"]["frame_count"], 2)
        self.assertEqual(phase["timing"]["frames"][0]["output_index"], 0)

    def test_routes_conversion_keeps_legacy_job(self):
        game.save_profile(self.root, self.profile)
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        client = TestClient(app)
        response = client.post("/api/game/jobs/aaaaaaaaaaaa/convert", json={"workflow": {"profile_id": "test"}, "background_mode": "none"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotEqual(response.json()["job_id"], "aaaaaaaaaaaa")
        self.assertTrue((self.job / "master_frames/frame_000.png").is_file())
        result = client.post(f"/api/game/jobs/{response.json()['job_id']}/export", json={})
        self.assertEqual(result.status_code, 200, result.text)

    def test_native_768_video_preserves_detail_and_timestamps(self):
        clip = self.root / "native.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"FFV1"), 24, (768, 768))
        self.assertTrue(writer.isOpened())
        rng = np.random.default_rng(42)
        frames = [rng.integers(20, 240, (768, 768, 3), dtype=np.uint8) for _ in range(3)]
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        target = self.root / "native_job"
        target.mkdir()
        source, _ = process_video(clip, target, frame_count=3, cell_size=64, background_mode="none", preserve_source=True)
        self.assertEqual((source.master_width, source.master_height), (768, 768))
        with Image.open(target / "master_frames/frame_001.png") as master:
            np.testing.assert_array_equal(np.asarray(master)[:, :, :3], frames[1])
        self.assertEqual(len(source.selected_timestamps), 3)
        self.assertAlmostEqual(source.selected_timestamps[1], 1/24, places=5)

    def test_reference_transform_does_not_enlarge_crouch(self):
        from app.game_models import ReferenceTransform
        from app.quality import normalize_reference
        self.profile.reference_transform = ReferenceTransform(scale=.5, translation=Point(x=100, y=100), method="measured standing source")
        game.save_workflow(self.job, self.settings, self.profile)
        heights = []
        for height, name in [(120, "standing"), (60, "crouch")]:
            source = self.root / f"{name}.png"
            rgba = Image.new("RGBA", (200, 200))
            rgba.paste((255, 20, 20, 255), (70, 200-height, 130, 200))
            rgba.save(source)
            destination = self.job / f"{name}_reference.png"
            details = normalize_reference(source, destination, 512)
            pixels = np.asarray(Image.open(destination))
            ys = np.where(pixels[:, :, 0] > 180)[0]
            heights.append(int(ys.max()-ys.min()+1))
            self.assertEqual(details["reference_transform"]["scale"], .5)
        self.assertEqual(heights, [60, 30])

    def test_rectangular_generated_frames_keep_native_dimensions(self):
        from app.pipeline import add_generated_frames
        path = self.root / "generated.png"
        Image.new("RGB", (20, 50), (200, 40, 30)).save(path)
        _, generated = add_generated_frames(self.job, [path], self.curation[0]["item_id"], "none")
        with Image.open(self.job / generated[0]["url"]) as result:
            self.assertEqual(result.size, (20, 50))

    def test_tracking_support_uses_world_space(self):
        self.settings.controls.camera_mode = "tracking"
        self.settings.motion.policy = "authored_root"
        self.settings.motion.camera_provenance = "authored"
        for n, item in enumerate(self.curation):
            self.settings.motion.camera_offsets[item["item_id"]] = Point(x=2*n, y=0)
            self.settings.landmarks.extend([
                Landmark(item_id=item["item_id"], name="root", position=Point(x=3, y=10)),
                Landmark(item_id=item["item_id"], name="left_hand", position=Point(x=10-2*n, y=4))])
        self.settings.supports = [Support(name="grip", anatomy="left_hand", start_item_id=self.curation[0]["item_id"], end_item_id=self.curation[-1]["item_id"], surface="ledge")]
        game.save_workflow(self.job, self.settings, self.profile)
        manifest = self.manifest(self.export())
        contact = manifest["contacts"]["support_intervals"][0]
        self.assertEqual(contact["pixels_per_frame"], [0, 0])
        self.assertEqual(contact["status"], "passed")

    def test_unmeasured_gait_does_not_claim_world_slide(self):
        self.settings.controls.motion_mode = "in_place_gait"
        for n, item in enumerate(self.curation):
            self.settings.landmarks.append(Landmark(item_id=item["item_id"], name="left_foot", position=Point(x=10-n, y=10)))
        self.settings.supports = [Support(name="left support", anatomy="left_foot", start_item_id=self.curation[0]["item_id"], end_item_id=self.curation[-1]["item_id"])]
        game.save_workflow(self.job, self.settings, self.profile)
        manifest = self.manifest(self.export())
        contact = manifest["contacts"]["support_intervals"][0]
        self.assertEqual(contact["status"], "unchecked")
        self.assertEqual(contact["coordinate_space"], "export_pixel_image")
        self.assertGreater(manifest["contacts"]["reference_speed_metres_per_second"], 0)

    def test_cleanup_keeps_occurrence_and_immutable_original(self):
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        client = TestClient(app)
        before = (self.job / "master_frames/frame_000.png").read_bytes()
        response = client.post("/api/game/jobs/aaaaaaaaaaaa/cleanup", json={"item_id": self.curation[0]["item_id"],
            "polygons": [[{"x": 3, "y": 3}, {"x": 5, "y": 3}, {"x": 5, "y": 5}, {"x": 3, "y": 5}]]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["item_id"], self.curation[0]["item_id"])
        self.assertEqual(before, (self.job / "master_frames/frame_000.png").read_bytes())
        with Image.open(self.job / "generated_frames" / f"{response.json()['source_id']}.png") as cleaned:
            self.assertEqual(cleaned.getpixel((4, 4)), (0, 0, 0, 0))

    def test_bad_provider_dimensions_fail_before_processing(self):
        from app.game_routes import configure
        settings = Workflow(profile_id="test")
        settings.controls.render_width = 1024
        with self.assertRaisesRegex(ValueError, "unsupported"):
            configure(self.job, self.root, settings.model_dump_json(), "Mantle", "hold", 768)

    def test_native_master_padding_does_not_resample(self):
        self.settings.master_width, self.settings.master_height = 24, 36
        game.save_workflow(self.job, self.settings, self.profile)
        original = Image.open(self.job / "master_frames/frame_000.png").copy()
        padded = game.native_master(self.job, original)
        self.assertEqual(padded.size, (24, 36))
        np.testing.assert_array_equal(np.asarray(padded)[:18, :12], np.asarray(original))

    def test_measured_scale_drift_blocks_strict_delivery(self):
        self.settings.calibration.standing_measurements = [StandingMeasurement(source_id=i["source_id"], height_source_pixels=h, method="manual landmarks")
            for i, h in zip(self.curation, [8, 8, 9])]
        game.save_workflow(self.job, self.settings, self.profile)
        result = self.export()
        validation = game.read_json(Path(result["asset_path"]) / "validation.json")
        self.assertEqual(validation["checks"]["scale_consistency"]["status"], "failed")
        with self.assertRaisesRegex(ValueError, "scale_consistency"):
            self.export(strict=True)

    def test_reference_speed_uses_measured_interval_and_requires_tracking(self):
        self.settings.controls.motion_mode = "in_place_gait"
        self.settings.motion.policy = "authored_root"
        for n, item in enumerate(self.curation):
            self.settings.landmarks.append(Landmark(item_id=item["item_id"], name="root", position=Point(x=3, y=10)))
            self.settings.motion.reference_travel[item["item_id"]] = Point(x=12*n, y=0)
        game.save_workflow(self.job, self.settings, self.profile)
        manifest = self.manifest(self.export())
        contacts = manifest["contacts"]
        elapsed = sum(i["duration_seconds"] for i in manifest["timing"]["frames"][:-1])
        self.assertAlmostEqual(contacts["reference_speed_pixels_per_second"], 24/elapsed)
        self.assertEqual(contacts["reference_speed_status"], "passed")

    def test_profile_delivery_destinations_receive_same_immutable_package(self):
        self.profile.delivery_roots = [str(self.root / "project-a")]
        game.save_workflow(self.job, self.settings, self.profile)
        result = self.export(additional_delivery_roots=[str(self.root / "project-b")], clip_name="Walk")
        self.assertEqual(len(result["delivery_paths"]), 2)
        for directory in result["delivery_paths"]:
            self.assertEqual((Path(directory)/"animation.json").read_bytes(), (Path(result["asset_path"])/"animation.json").read_bytes())
        self.assertTrue((self.root / "project-a/art-source/test/test_Walk.draft.png").is_file())
        self.assertFalse((self.root / "project-a/art-source/test/test_Walk.png").exists())
        self.assertFalse((Path(result["asset_path"])/"delivery_sheet").exists())

    def validate_all(self):
        initial = self.export()
        validation = game.read_json(Path(initial["asset_path"]) / "validation.json")
        game.record_reviews(self.job, {k: Review(status="overridden", reason="Fixture inspection", evidence="Verified fixture pixels")
                                       for k, v in validation["checks"].items() if v["status"] not in {"passed", "overridden"}})

    def test_unconfirmed_landmarks_are_not_published_as_observed(self):
        item = self.curation[0]["item_id"]
        self.settings.landmarks = [Landmark(item_id=item, name="ground", position=Point(x=5, y=10), confirmed=False, provenance="proposal"),
                                   Landmark(item_id=item, name="left_foot", position=Point(x=4, y=10), confirmed=False),
                                   Landmark(item_id=item, name="ledge_top", position=Point(x=6, y=8))]
        game.save_workflow(self.job, self.settings, self.profile)
        manifest = self.manifest(self.export())
        self.assertEqual([p["name"] for p in manifest["contacts"]["landmarks"]], ["ledge_top"])
        self.assertEqual(manifest["contacts"]["initial_foot_positions"], [])
        self.assertEqual([p["name"] for p in manifest["interactions"]["observed_geometry"]], ["ledge_top"])
        self.assertEqual(manifest["provenance"]["unconfirmed_landmarks_excluded"], 2)

    def test_missing_anchor_uses_flagged_alpha_bounds_pivot(self):
        result = self.export()
        manifest = self.manifest(result)
        pivot = manifest["packing"]["frames"][0]["pivot"]
        self.assertEqual((pivot["x"], pivot["y"]), (5.0, 11.0))  # bottom-centre of art at x3-6, y3-10
        self.assertIn("fallback", manifest["motion"]["render_to_logical"][0]["pivot_provenance"])
        validation = game.read_json(Path(result["asset_path"]) / "validation.json")
        self.assertEqual(validation["checks"]["anchor"]["status"], "unchecked")
        self.settings.calibration.anchor = Point(x=4.5, y=11)
        game.save_workflow(self.job, self.settings, self.profile)
        result = self.export()
        self.assertEqual(game.read_json(Path(result["asset_path"]) / "validation.json")["checks"]["anchor"]["status"], "passed")
        self.assertEqual(self.manifest(result)["packing"]["frames"][0]["pivot"], {"x": 4.5, "y": 11.0})

    def test_preserve_policy_gait_travel_restores_world_support(self):
        self.settings.controls.motion_mode = "in_place_gait"
        self.settings.motion.policy = "preserve"
        for n, item in enumerate(self.curation):
            self.settings.landmarks.append(Landmark(item_id=item["item_id"], name="left_foot", position=Point(x=10-2*n, y=10)))
            self.settings.motion.reference_travel[item["item_id"]] = Point(x=2*n, y=0)
        self.settings.supports = [Support(name="support", anatomy="left_foot", start_item_id=self.curation[0]["item_id"], end_item_id=self.curation[-1]["item_id"])]
        game.save_workflow(self.job, self.settings, self.profile)
        contact = self.manifest(self.export())["contacts"]["support_intervals"][0]
        self.assertEqual(contact["pixels_per_frame"], [0, 0])
        self.assertEqual(contact["status"], "passed")

    def test_left_facing_gait_speed_is_positive(self):
        self.settings.controls.motion_mode = "in_place_gait"
        self.settings.controls.facing = "left"
        for n, item in enumerate(self.curation):
            self.settings.landmarks.append(Landmark(item_id=item["item_id"], name="left_foot", position=Point(x=4+n, y=10)))
        self.settings.supports = [Support(name="support", anatomy="left_foot", start_item_id=self.curation[0]["item_id"], end_item_id=self.curation[-1]["item_id"])]
        game.save_workflow(self.job, self.settings, self.profile)
        self.assertGreater(self.manifest(self.export())["contacts"]["reference_speed_metres_per_second"], 0)

    def test_hold_resampling_keeps_annotations_and_durations(self):
        from app.game_models import Event
        first, middle, last = (c["item_id"] for c in self.curation)
        self.settings.timing = Timing(policy="retime", duration_seconds=1, frame_count=6, interpolation="hold")
        self.settings.events = [Event(event_id="e", item_id=first, name="grip")]
        self.settings.phases = [Phase(name="All", start_item_id=first, end_item_id=last)]
        self.settings.landmarks = [Landmark(item_id=first, name="root", position=Point(x=3, y=10))]
        game.save_workflow(self.job, self.settings, self.profile)
        manifest = self.manifest(self.export())
        self.assertEqual(manifest["timing"]["frame_count"], 6)
        self.assertEqual(manifest["interactions"]["invalidated_markers"], [])
        self.assertEqual(manifest["interactions"]["events"][0]["output_index"], 0)
        self.assertEqual((manifest["phases"][0]["start_index"], manifest["phases"][0]["end_index"]), (0, 5))
        self.assertEqual([p["output_index"] for p in manifest["contacts"]["landmarks"]], [0, 1])
        self.settings.timing = Timing(policy="retime", duration_seconds=1, frame_count=6, interpolation="hold",
                                      durations={first+"#0": .2, first+"#1": .1, middle: .15, middle+"#1": .15, last: .2, last+"#1": .2})
        game.save_workflow(self.job, self.settings, self.profile)
        self.assertAlmostEqual(self.export()["duration_seconds"], 1)

    def test_draft_never_replaces_validated_sheet_and_delivery_is_atomic(self):
        root = self.root / "project"
        self.validate_all()
        validated = self.export(strict=True, delivery_root=str(root), clip_name="Walk")
        sheet = root / "art-source/test/test_Walk.png"
        before = sheet.read_bytes()
        self.assertEqual(validated["uniform_sheet_paths"], [str(sheet)])
        save_curation(self.job, list(reversed(self.curation)))  # invalidates reviews: next export is a draft
        draft = self.export(delivery_root=str(root), clip_name="Walk")
        self.assertEqual(draft["validation_status"], "draft")
        self.assertEqual(before, sheet.read_bytes())
        self.assertTrue((root / "art-source/test/test_Walk.draft.png").is_file())
        exports = set(p.name for p in (self.job / "game_exports").iterdir())
        with patch("app.game_workflow.shutil.copy2", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.export(delivery_root=str(root), clip_name="Run")
        self.assertEqual(exports, set(p.name for p in (self.job / "game_exports").iterdir()))
        self.assertFalse((root / "clips/Run").exists() and any((root / "clips/Run").iterdir()))

    def test_loop_seam_detects_noisy_duplicate_and_jump(self):
        base = Image.open(self.job / "master_frames/frame_000.png").copy()
        def shifted(dx):
            image = Image.new("RGBA", (40, 18))
            image.paste(base, (dx, 0))
            return image
        steps = [shifted(0), shifted(1), shifted(2), shifted(3)]
        noisy = np.asarray(steps[0]).copy()
        noisy[noisy[:, :, 3] > 0, 1] += 1
        duplicate = steps+[Image.fromarray(noisy, "RGBA")]
        self.assertTrue(game.loop_seam_metrics(duplicate)["duplicate_closing_frame"])
        self.assertFalse(game.loop_seam_metrics(steps)["duplicate_closing_frame"])
        wide = Image.new("RGBA", (20, 18), (200, 40, 30, 255))
        def moved(dx):
            image = Image.new("RGBA", (80, 18))
            image.paste(wide, (dx, 0))
            return image
        self.assertFalse(game.loop_seam_metrics([moved(0), moved(2), moved(4), moved(2)])["jump"])
        self.assertTrue(game.loop_seam_metrics([moved(0), moved(2), moved(4), moved(6), moved(8), moved(50)])["jump"])

    def test_source_edge_clipping_fails_and_retiming_is_flagged(self):
        image = Image.open(self.job / "master_frames/frame_001.png").copy()
        for y in range(4, 9):
            image.putpixel((0, y), (255, 0, 0, 255))  # artwork running off the left edge
        image.save(self.job / "master_frames/frame_001.png")
        speck = Image.open(self.job / "master_frames/frame_002.png").copy()
        speck.putpixel((11, 0), (0, 255, 0, 255))  # isolated keying speck in a corner
        speck.save(self.job / "master_frames/frame_002.png")
        self.settings.timing = Timing(policy="retime", duration_seconds=.5)
        game.save_workflow(self.job, self.settings, self.profile)
        validation = game.read_json(Path(self.export()["asset_path"]) / "validation.json")
        self.assertEqual(validation["checks"]["clipping"]["status"], "failed")
        self.assertEqual(validation["checks"]["clipping"]["evidence"]["source_edge_frames"], [1])
        self.assertEqual(validation["checks"]["timing"]["status"], "unchecked")
        self.assertAlmostEqual(validation["checks"]["timing"]["evidence"]["playback_speed_factor"], 2)

    def test_timing_passes_when_source_duration_is_preserved(self):
        validation = game.read_json(Path(self.export()["asset_path"]) / "validation.json")
        self.assertEqual(validation["checks"]["timing"]["status"], "passed")
        self.assertEqual(validation["checks"]["clipping"]["status"], "passed")

    def test_trim_requires_timestamps(self):
        items, source = game.selected_sources(self.job)
        self.settings.timing = Timing(trim_start=.1)
        with self.assertRaisesRegex(ValueError, "timestamp"):
            game.resolve_timing(self.settings, [i | {"source_timestamp": None} for i in items], source)

    def test_profile_revision_zero_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "1 or greater"):
            game.get_profile(self.root, "test", 0)

    def test_guide_height_tiers_and_masks(self):
        self.settings.guide.ground_y = 12
        self.settings.guide.height_tiers_metres = [.5, 1]
        self.settings.guide.masks = {self.curation[0]["item_id"]: [[Point(x=0, y=0), Point(x=30, y=0), Point(x=30, y=30), Point(x=0, y=30)]]}
        game.save_workflow(self.job, self.settings, self.profile)
        result = game.guide_assets(self.job)
        directory = self.job / "guide_layers" / result["layers"][0].split("/")[-2]
        metadata = game.read_json(directory / "guide.json")
        self.assertEqual([t["metres"] for t in metadata["height_tiers"]], [.5, 1])
        self.assertAlmostEqual(metadata["height_tiers"][0]["render_y"], 12-.5*8)
        with Image.open(directory / "guide_000.png") as masked:
            self.assertIsNone(masked.getchannel("A").getbbox())
        with Image.open(directory / "guide_001.png") as visible:
            self.assertIsNotNone(visible.getchannel("A").getbbox())

    def test_motion_policy_declares_travel_application(self):
        self.assertFalse(self.manifest(self.export())["motion"]["apply_authored_travel"])

    def test_join_reports_adjacent_motion(self):
        other = self.jobs / "bbbbbbbbbbbb"
        shutil.copytree(self.job, other)
        far = Image.new("RGBA", (12, 18))
        far.paste(Image.open(self.job / "master_frames/frame_000.png").crop((3, 3, 7, 11)), (8, 3))
        far.save(other / "master_frames/frame_000.png")
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        client = TestClient(app)
        response = client.post("/api/game/jobs/aaaaaaaaaaaa/join", json={"other_job_id": "bbbbbbbbbbbb",
            "first_item_id": self.curation[-1]["item_id"], "last_item_id": self.curation[0]["item_id"]})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIsNotNone(body["adjacent_motion"]["step_before_join"])
        self.assertIsNotNone(body["adjacent_motion"]["step_after_join"])
        self.assertIn(body["adjacent_motion_status"], {"failed", "unchecked"})

    def test_self_join_compares_both_neighbours(self):
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        response = TestClient(app).post("/api/game/jobs/aaaaaaaaaaaa/join", json={"other_job_id": "aaaaaaaaaaaa",
            "first_item_id": self.curation[-1]["item_id"], "last_item_id": self.curation[0]["item_id"]})
        self.assertEqual(response.status_code, 200, response.text)
        motion = response.json()["adjacent_motion"]
        self.assertGreater(motion["step_before_join"], 0)
        self.assertGreater(motion["step_after_join"], 0)

    def test_failed_second_sheet_restores_first_validated_sheet(self):
        a, b = self.root / "a", self.root / "b"
        self.validate_all()
        self.export(strict=True, delivery_root=str(a), additional_delivery_roots=[str(b)], clip_name="Walk")
        before = (a / "art-source/test/test_Walk.png").read_bytes()
        real_replace = game.os.replace
        failed = []
        def failing(src, dst):
            if Path(dst) == b / "art-source/test/test_Walk.png" and not failed:
                failed.append(dst)
                raise OSError("locked")
            return real_replace(src, dst)
        image = Image.open(self.job / "master_frames/frame_000.png").copy()
        image.putpixel((5, 5), (1, 2, 3, 255))
        image.save(self.job / "master_frames/frame_000.png")
        self.validate_all()
        with patch("app.game_workflow.os.replace", side_effect=failing):
            with self.assertRaises(OSError):
                self.export(strict=True, delivery_root=str(a), additional_delivery_roots=[str(b)], clip_name="Walk")
        self.assertEqual(before, (a / "art-source/test/test_Walk.png").read_bytes())
        self.assertEqual([p.name for p in (a / "art-source/test").iterdir()], ["test_Walk.png"])
        self.assertEqual(len(list((a / "clips/Walk").iterdir())), 1)

    def test_origin_anchor_is_not_silently_trusted(self):
        self.settings.calibration.anchor = Point(x=0, y=0)
        game.save_workflow(self.job, self.settings, self.profile)
        validation = game.read_json(Path(self.export()["asset_path"]) / "validation.json")
        self.assertEqual(validation["checks"]["anchor"]["status"], "unchecked")

    def test_travelling_loop_is_compared_in_local_pose(self):
        wide = Image.new("RGBA", (20, 18), (200, 40, 30, 255))
        frames, pivots = [], []
        for n, dx in enumerate([0, 15, 30, 45]):
            image = Image.new("RGBA", (80, 18))
            image.paste(wide, (dx, 0))
            image.putpixel((dx+n, 0), (0, 0, 255, 255))  # small local pose change
            frames.append(image)
            pivots.append({"x": dx+10, "y": 18})
        metrics = game.loop_seam_metrics(frames, pivots)
        self.assertFalse(metrics["jump"])
        self.assertLess(metrics["seam_distance"], game.loop_seam_metrics(frames)["seam_distance"]/10)

    def test_preserve_gait_travel_must_be_applied_by_consumer(self):
        self.settings.controls.motion_mode = "in_place_gait"
        for n, item in enumerate(self.curation):
            self.settings.motion.reference_travel[item["item_id"]] = Point(x=2*n, y=0)
        game.save_workflow(self.job, self.settings, self.profile)
        self.assertTrue(self.manifest(self.export())["motion"]["apply_authored_travel"])

    def test_missing_exit_travel_does_not_hide_measured_entry_speed_failure(self):
        self.settings.controls.motion_mode = "in_place_gait"
        self.settings.continuity.entry_speed_job_id = "stationary"
        self.settings.timing.playback = "once"
        for n, item in enumerate(self.curation[:2]):
            self.settings.landmarks.append(Landmark(item_id=item["item_id"], name="left_foot", position=Point(x=10-6*n, y=10)))
        self.settings.supports = [Support(name="entry stance", anatomy="left_foot",
            start_item_id=self.curation[0]["item_id"], end_item_id=self.curation[1]["item_id"])]
        game.save_workflow(self.job, self.settings, self.profile)
        result = self.export()
        manifest = self.manifest(result)
        self.assertFalse(manifest["root_travel"]["complete"])
        self.assertIsNone(manifest["speed_contract"]["exit_speed_px_per_second"])
        self.assertFalse(manifest["speed_contract"]["comparisons"][0]["agrees"])
        validation = game.read_json(Path(result["asset_path"]) / "validation.json")
        self.assertEqual(validation["checks"]["root_travel"]["status"], "failed")

    def test_transition_endpoint_background_preserves_pale_art(self):
        from app.main import _prepare_endpoint
        from app.pipeline import chroma_to_rgba
        import numpy as np
        source = self.root / "pale-endpoint.png"
        artwork = Image.new("RGBA", (32, 32))
        artwork.paste((180, 180, 180, 255), (8, 8, 24, 24))
        artwork.save(source)
        target = self.root / "prepared.png"
        _prepare_endpoint(source, target, (48, 48), "#00ff00")
        rgb = np.array(Image.open(target).convert("RGB"))
        self.assertEqual(tuple(rgb[0, 0]), (0, 255, 0))
        keyed = chroma_to_rgba(rgb, "#00ff00", 185, 8)
        self.assertEqual(int(keyed[16, 16, 3]), 255)
        self.assertEqual(int(keyed[0, 0, 3]), 0)

    def test_transition_request_names_no_video_model(self):
        from app.game_routes import TransitionRequest
        endpoints = {"first": {"job_id": "aaaaaaaaaaaa", "source_id": "frame_000"},
                     "last": {"job_id": "bbbbbbbbbbbb", "source_id": "frame_000"}}
        self.assertEqual(TransitionRequest(**endpoints, frame_count=62, endpoint_padding=64).frame_count, 62)
        for removed in ({"video_model": "ltx23"}, {"video_model": "minimax_h3"}, {"guide_strength": .5}, {"guide_frames": 17}):
            with self.assertRaises(ValueError):  # MiniMax H3 is the only engine
                TransitionRequest(**endpoints, **removed)

    def test_cross_clip_endpoints_share_calibrated_scale_and_drop_observations(self):
        import app.main as main
        from app.pipeline import add_generated_frames
        other = self.jobs / "bbbbbbbbbbbb"
        shutil.copytree(self.job, other)
        settings = self.settings.model_copy(deep=True)
        settings.calibration.scale = .5
        settings.calibration.standing_height_source_pixels = 16
        settings.controls.observed_facing = "left"
        game.save_workflow(other, settings, self.profile)
        for path in (other / "master_frames").glob("*.png"):
            with Image.open(path) as opened:
                image = opened.resize((24, 36), Image.Resampling.NEAREST)
            image.save(path)
        def generate(target, first, last, first_id, prompt, seed, count, mode, threshold, feather, exact, **kwargs):
            with Image.open(first) as a, Image.open(last) as b:
                self.assertEqual(a.size, b.size)
                # Lanczos can introduce low-alpha edge pixels; compare the
                # opaque body rather than mistaking filtering for scale drift.
                ab = a.getchannel("A").point(lambda alpha: 255 if alpha > 200 else 0).getbbox()
                bb = b.getchannel("A").point(lambda alpha: 255 if alpha > 200 else 0).getbbox()
                self.assertEqual(ab, bb)
            return add_generated_frames(target, [first], first_id, "none")
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        hub_profile = self.profile.model_copy(deep=True)
        hub_profile.hubs = [Hub(name="Stand", job_id=other.name, source_id=self.curation[0]["source_id"])]
        saved_profile = game.save_profile(self.root, hub_profile)
        with TestClient(app) as client, patch.object(main, "_generate_inbetween", side_effect=generate) as worker, patch.object(main, "_require_h3_endpoints"):
            response = client.post("/api/game/transitions", json={
                "first": {"job_id": self.job.name, "source_id": self.curation[0]["source_id"]},
                "last": {"profile_id": "test", "profile_revision": saved_profile["revision"], "hub_name": "Stand"},
                "endpoint_padding": 64})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(worker.call_args.kwargs, {"video_frames": 124, "background_hex": None})
            new = response.json()
            self.assertIsNone(new["workflow"]["controls"]["observed_facing"])
            self.assertEqual(new["workflow"]["controls"]["exit_hub"], "Stand")
            self.assertEqual(new["workflow"]["graph"]["windows"], [])
            self.assertEqual(set(new["workflow"]["continuity"]["linked_job_ids"]), {self.job.name, other.name})
            with Image.open(self.jobs / new["job_id"] / "master_frames/frame_000.png") as endpoint:
                self.assertGreaterEqual(endpoint.getchannel("A").getbbox()[1], 64)
            self.assertIsNone(new["workflow"]["calibration"]["standing_source_id"])
            self.assertEqual(new["workflow"]["calibration"]["scale"], 1)
            metadata = game.read_json(self.jobs / new["job_id"] / "generation.json")
            self.assertEqual(metadata["provider"], "minimax_h3")
            manifest = game.build_export(self.jobs / new["job_id"], GameExport())
            self.assertAlmostEqual(manifest["duration_seconds"], .3)


if __name__ == "__main__":
    unittest.main()

