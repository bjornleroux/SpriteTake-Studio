"""The general core works for any subject, not just walking characters."""
import math
import sys
import tempfile
import types
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from app import game_workflow as game
from app import continuity as cont
from app.game_models import CharacterProfile, GameExport, Point, StandingMeasurement, Workflow
from app.pipeline import reset_curation

W, H = 120, 120


def ball(y, x=60, radius=15, colour=(220, 80, 40)):
    image = Image.new("RGBA", (W, H))
    ImageDraw.Draw(image).ellipse((x-radius, y-radius, x+radius, y+radius), fill=(*colour, 255))
    return image


def bird(phase, y=60):
    """A body with two wings whose tips sweep up and down with the flap phase."""
    image = Image.new("RGBA", (W, H))
    draw = ImageDraw.Draw(image)
    draw.ellipse((50, y-8, 70, y+8), fill=(60, 60, 70, 255))
    lift = round(18*math.sin(phase))
    draw.polygon([(52, y), (20, y-lift), (52, y+4)], fill=(80, 80, 95, 255))
    draw.polygon([(68, y), (100, y-lift), (68, y+4)], fill=(80, 80, 95, 255))
    return image


class Fixture(unittest.TestCase):
    """Shared job helpers; no tests of its own."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.jobs = self.root / "jobs"
        self.profile = CharacterProfile(character_id="prop", profile_id="prop", standing_height=30, visual_style="flat")

    def tearDown(self):
        self.temp.cleanup()

    def make(self, job_id, images, loop=False, measure=True):
        job = self.jobs / job_id
        (job / "master_frames").mkdir(parents=True)
        for n, image in enumerate(images):
            image.save(job / "master_frames" / f"frame_{n:03d}.png")
        curation = reset_curation(job)
        count = len(images)
        game.write_json(job / "source.json", {"width": W, "height": H, "source_fps": 24, "duration_seconds": count/24,
                                              "selected_indices": list(range(count)), "selected_timestamps": [n/24 for n in range(count)]})
        settings = Workflow(profile_id="prop")
        settings.calibration.anchor = Point(x=60, y=110)
        settings.timing.playback = "loop" if loop else "once"
        if measure:
            settings.calibration.standing_source_id = curation[0]["source_id"]
            settings.calibration.standing_height_source_pixels = 30
            settings.calibration.measurement_method = "known diameter"
            settings.calibration.standing_measurements = [StandingMeasurement(source_id=c["source_id"], height_source_pixels=30, method="known diameter")
                                                          for c in curation[:2]]
        return job, curation, settings

    def export(self, job, settings):
        game.save_workflow(job, settings, self.profile)
        result = game.build_export(job, GameExport(deliver=False))
        root = Path(result["asset_path"])
        return game.read_json(root / "animation.json"), game.read_json(root / "validation.json")


class GeneralCoreTests(Fixture):
    def test_bouncing_ball_validates_without_biped_or_graph_checks(self):
        ys = [30+round(60*(1-(1-t/6)**2)) for t in range(7)]  # accelerating fall to the floor
        job, curation, settings = self.make("aaaaaaaaaaaa", [ball(y) for y in ys])
        manifest, validation = self.export(job, settings)
        checks = validation["checks"]
        for absent in ("pose_graph", "root_travel", "contacts", "facing", "joins", "interaction_geometry"):
            self.assertNotIn(absent, checks)
        self.assertEqual(checks["continuity"]["status"], "passed")  # smooth acceleration is not a jump
        self.assertEqual(checks["continuity"]["evidence"]["region"], "whole")
        self.assertEqual(checks["alpha_contamination"]["status"], "passed")  # not chroma keyed
        self.assertEqual(checks["alpha_holes"]["status"], "passed")
        self.assertEqual(validation["status"], "validated", {k: v["status"] for k, v in checks.items() if v["status"] != "passed"})

    def test_frames_hidden_at_the_ends_shorten_the_clip_without_freezes(self):
        from app.pipeline import save_curation
        job, curation, settings = self.make("aaaaaaaaaaaa", [ball(30+k) for k in range(12)], loop=True)
        save_curation(job, [dict(c, enabled=3 <= n < 9) for n, c in enumerate(curation)])
        manifest, _ = self.export(job, settings)
        durations = [f["duration_seconds"] for f in manifest["timing"]["frames"]]
        self.assertEqual(len(durations), 6)
        for d in durations:
            self.assertAlmostEqual(d, 1/24)

    def test_ball_position_pop_fails_continuity(self):
        ys = [30, 34, 38, 80, 46, 50]
        job, curation, settings = self.make("aaaaaaaaaaaa", [ball(y) for y in ys])
        _, validation = self.export(job, settings)
        self.assertEqual(validation["checks"]["continuity"]["status"], "failed")

    def test_bird_join_motion_compares_whole_body_velocity(self):
        glide, _, glide_settings = self.make("bbbbbbbbbbbb", [bird(0.3, 60) for _ in range(6)], loop=True)
        self.export(glide, glide_settings)
        # Climbs 6 px per frame from the glide: the join arrives far too fast.
        climb, _, climb_settings = self.make("aaaaaaaaaaaa", [bird(k, 60-6*k) for k in range(6)])
        climb_settings.continuity.linked_job_ids = [glide.name, glide.name]
        _, validation = self.export(climb, climb_settings)
        join = validation["checks"]["join_motion"]
        self.assertEqual(join["status"], "failed")
        self.assertGreater(join["evidence"]["entry"]["difference_px_per_second"], 100)
        # Matching the glide (no climb) passes.
        level, _, level_settings = self.make("cccccccccccc", [bird(k, 60) for k in range(6)])
        level_settings.continuity.linked_job_ids = [glide.name, glide.name]
        _, validation = self.export(level, level_settings)
        self.assertEqual(validation["checks"]["join_motion"]["status"], "passed")

    def test_loop_cut_finds_the_true_cycle_not_the_half_cycle(self):
        from app import refine
        # A bob with a period of 8 frames over 40, plus a sway with the same period so the
        # half-period frames look alike but are not the same.
        images = [ball(60+round(14*math.sin(2*math.pi*k/8)), x=60+round(6*math.cos(2*math.pi*k/8))) for k in range(40)]
        job, curation, settings = self.make("aaaaaaaaaaaa", images, loop=True)
        game.save_workflow(job, settings, self.profile)
        result = refine.cut_loop(job, min_seconds=3/24, max_seconds=16/24)
        self.assertEqual(result["frames"], 8)
        enabled = [i for i, item in enumerate(game.read_json(job / "curation.json")["frames"]) if item["enabled"]]             if isinstance(game.read_json(job / "curation.json"), dict) else None
        if enabled is not None:
            self.assertEqual(len(enabled), 8)
        self.assertLess(result["seam_ratio"], .5)

    def test_quality_standard_sets_speed_tolerance(self):
        self.assertEqual(self.profile.quality_standard, "shippable")  # the default
        self.assertEqual(game.speed_tolerance(self.profile), game.SHIPPABLE_SPEED_TOLERANCE)
        strict = self.profile.model_copy(update={"quality_standard": "strict"})
        self.assertEqual(game.speed_tolerance(strict), strict.speed_tolerance)
        looser = self.profile.model_copy(update={"speed_tolerance": .3})
        self.assertEqual(game.speed_tolerance(looser), .3)  # a looser profile setting is kept

    def test_join_allowance_follows_the_neighbouring_clips_own_roughness(self):
        # A bobbing loop: the centre's velocity swings by ~20 px/frame between steps.
        positions = [{"upper_body": {"x": 0.0, "y": y}} for y in (0, 10, 0, 10, 0, 10)]
        natural = game.natural_velocity_change(positions, [1/24]*6, loop=True)
        self.assertAlmostEqual(natural, 480.0)  # 10 px down then 10 px up per frame at 24 FPS
        rough = cont.join_velocity_report([0, 200], [0, -240], .05, 48, "loop", natural)
        self.assertEqual(rough["status"], "passed")   # no rougher than the loop itself
        self.assertEqual(cont.join_velocity_report([0, 200], [0, -240], .05, 48, "loop")["status"], "failed")
        self.assertEqual(cont.join_velocity_report([0, 900], [0, -240], .05, 48, "loop", natural)["status"], "failed")

    def test_keyed_holes_inside_the_subject_fail(self):
        def holed(y, hole):
            image = ball(y, radius=25)
            if hole:
                ImageDraw.Draw(image).ellipse((52, y-6, 62, y+4), fill=(0, 0, 0, 0))
            return image
        job, curation, settings = self.make("aaaaaaaaaaaa", [holed(60, False), holed(60, True), holed(60, False)], measure=False)
        _, validation = self.export(job, settings)
        holes = validation["checks"]["alpha_holes"]
        self.assertEqual(holes["status"], "failed")
        self.assertEqual(holes["evidence"]["frames"], [1])
        # Reported for post-production, but image cleanup never blocks delivery.
        self.assertTrue(holes["advisory"])
        self.assertIn("alpha_holes", validation["advisory_checks"])
        self.assertGreater(cont.enclosed_hole_fraction(holed(60, True)), 0)
        self.assertEqual(cont.enclosed_hole_fraction(holed(60, False)), 0)


class LoopGuideTests(Fixture):
    """Guides for cyclic-to-cyclic transitions are built from the linked clips."""

    def loops(self):
        out_job, out_curation, out_settings = self.make("bbbbbbbbbbbb", [ball(y) for y in (40, 44, 48, 52, 48, 44)], loop=True)
        in_job, in_curation, in_settings = self.make("cccccccccccc", [ball(y) for y in (56, 62, 68, 74, 68, 62)], loop=True)
        self.export(out_job, out_settings)
        self.export(in_job, in_settings)
        return out_job, out_curation, in_job, in_curation

    def test_h3_transition_prompts_follow_h3_layout_with_positive_wording(self):
        settings = Workflow(profile_id="ball")
        settings.controls.entry_hub, settings.controls.exit_hub = "HighBounce", "LowBounce"
        prompts = {mode: game.h3_transition_prompt("The ball settles into lower bounces", settings, "flat vector art", "#00ff00",
                                                   124, mode, 56, 39)
                   for mode in ("first_last", "anchored_i2v", "anchored_reference", "loops_reference")}
        self.assertTrue(prompts["first_last"].startswith("How the reference pictures align"))
        self.assertIn("5.17-second mark", prompts["first_last"])
        self.assertIn("0.00 to 2.33 seconds", prompts["anchored_i2v"])  # 56 pinned frames at 24 FPS
        self.assertIn("3.54 to 5.17 seconds", prompts["anchored_i2v"])  # 39 pinned frames at the end
        for mode in ("anchored_reference", "loops_reference"):
            self.assertIn("<Picture 3>", prompts[mode])  # the backdrop plate is the location reference
        for prompt in prompts.values():
            self.assertIn("high bounce pose", prompt)
            self.assertIn("bright green (#00ff00) backdrop", prompt)
            self.assertIn("overall_soundscape: N/A", prompt)
            for negative in (" no ", "without", "never", "don't", "avoid"):
                self.assertNotIn(negative, prompt.lower())  # H3 has no negative conditioning
        with self.assertRaises(ValueError):
            game.h3_transition_prompt("x", settings, "s", None, 124, "unknown")

    def test_guide_cuts_at_the_best_matching_pose(self):
        import cv2
        from app.guides import transition_guide
        out_job, out_curation, in_job, in_curation = self.loops()
        path = self.root / "guide.mp4"
        info = transition_guide(out_job, out_curation[0]["source_id"], None, in_job, in_curation[1]["source_id"], None,
                                (60, 110), (W, H), path, target_frames=9)
        # The outgoing loop starts at its hand-over frame (index 0) and the incoming one ends at its frame 1.
        self.assertEqual(info["outgoing"][0], 0)
        self.assertEqual(info["incoming"][-1], 1)
        # The cut joins the outgoing ball's lowest pose (y=52) to the incoming ball's highest (y=56).
        self.assertEqual(info["outgoing_cut_frame"], 3)
        self.assertEqual(info["incoming_cut_frame"], 0)
        capture = cv2.VideoCapture(str(path))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first = capture.read()
        capture.release()
        self.assertEqual(count, info["frames"])  # exactly the planned frames, nothing held on the end
        self.assertEqual(count, info["video_frames"])
        # First guide frame: the outgoing artwork with its pivot on the anchor (ball centre at y=40).
        column = first[:, 60, :].astype(int)
        lit = np.flatnonzero(np.abs(column-np.array([128, 128, 128])).sum(axis=1) > 60)
        self.assertAlmostEqual((lit.min()+lit.max())/2, 40, delta=2)

    def test_anchored_transition_pins_both_loops_and_bridges_between(self):
        import cv2
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from pydantic import ValidationError
        import app.main as main
        from app.game_routes import install_game_routes, TransitionRequest
        from app.minimax_workflow import build_h3_anchored_workflow
        out_job, out_curation, in_job, in_curation = self.loops()
        game.save_profile(self.root, self.profile)
        with self.assertRaises(ValidationError):  # pinned clips need the square canvas
            TransitionRequest(first={"job_id": out_job.name, "source_id": "x"}, last={"job_id": in_job.name, "source_id": "y"},
                              guide="anchored", canvas="wide")
        with self.assertRaises(ValueError):
            build_h3_anchored_workflow("p", 1, 124, "h.mp4", 56, "t.mp4", 66)  # not a pinnable length
        calls = []
        def anchored(target, first, last, anchors, video_frames, after_item_id, prompt, seed, count, *rest):
            calls.append((anchors, video_frames, count, rest[-1]))
            from app.pipeline import load_curation
            return load_curation(target), []
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        with TestClient(app) as client, patch.object(main, "_generate_h3_anchored_inbetween", side_effect=anchored),                 patch.object(main, "_require_h3_endpoints"):
            response = client.post("/api/game/transitions", json={
                "first": {"job_id": out_job.name, "source_id": out_curation[2]["source_id"]},
                "last": {"job_id": in_job.name, "source_id": in_curation[1]["source_id"]},
                "guide": "anchored", "anchor_head": 22, "anchor_tail": 5, "frame_count": 40})
        self.assertEqual(response.status_code, 200, response.text)
        anchors, video_frames, count, model = calls[0]
        self.assertEqual((video_frames, count, model), (124, 40, "i2v"))
        # Head: the outgoing loop's frames leading INTO its hand-over frame (index 2), ending on it.
        self.assertEqual(anchors["head_source_frames"][-1], 2)
        self.assertEqual(len(anchors["head_source_frames"]), 22)
        # Tail: the incoming loop's frames FROM its hand-over frame (index 1).
        self.assertEqual(anchors["tail_source_frames"][0], 1)
        for key, length in (("head_video", 22), ("tail_video", 5)):
            capture = cv2.VideoCapture(anchors[key])
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), length)
            capture.release()
        generation = game.read_json(self.jobs / response.json()["job_id"] / "generation.json")
        self.assertEqual(generation["guide"]["bridge_frames"], 124-22-5)
        # H3 layout: the prompt says where each pinned clip sits in the render.
        self.assertTrue(generation["effective_prompt"].startswith("How the guide clips align"))
        self.assertIn("0.00 to 0.92 seconds", generation["effective_prompt"])
        self.assertEqual((generation["guide"]["head_frames"], generation["guide"]["tail_frames"]), (22, 5))
        # The workflow pins the head at frame 0 and the tail from the end, on the chosen model.
        workflow = build_h3_anchored_workflow("p", 1, 124, "h.mp4", 22, "t.mp4", 5)
        self.assertEqual((workflow["40"]["inputs"]["frame_idx"], workflow["41"]["inputs"]["frame_idx"]), (0, -5))
        self.assertEqual(workflow["10"]["inputs"]["conditioning"], ["41", 0])
        self.assertEqual(workflow["13"]["class_type"], "MiniMaxH3ImageToVideo")
        reference = build_h3_anchored_workflow("p", 1, 124, "h.mp4", 22, "t.mp4", 5, model="reference", reference_names=["a.png", "b.png"])
        self.assertEqual(reference["13"]["class_type"], "MiniMaxH3ReferenceToVideo")
        self.assertIn("ref_images.ref_image_1", reference["13"]["inputs"])

    def test_auto_guide_anchors_between_loops_and_pins_the_calmer_loop_longer(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import app.main as main
        from app.game_routes import install_game_routes
        out_job, out_curation, in_job, in_curation = self.loops()  # the incoming loop bounces further per frame
        once, once_curation, once_settings = self.make("dddddddddddd", [ball(y) for y in (40, 50, 60)])
        self.export(once, once_settings)
        game.save_profile(self.root, self.profile)
        calls = []
        def anchored(target, first, last, anchors, *rest):
            calls.append(anchors)
            from app.pipeline import load_curation
            return load_curation(target), []
        def plain(target, *rest, **kwargs):
            calls.append("plain")
            from app.pipeline import load_curation
            return load_curation(target), []
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        endpoints = {"first": {"job_id": out_job.name, "source_id": out_curation[2]["source_id"]},
                     "last": {"job_id": in_job.name, "source_id": in_curation[1]["source_id"]}}
        with TestClient(app) as client, patch.object(main, "_generate_h3_anchored_inbetween", side_effect=anchored), \
                patch.object(main, "_generate_inbetween", side_effect=plain), patch.object(main, "_require_h3_endpoints"):
            response = client.post("/api/game/transitions", json=endpoints)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual((calls[-1]["head_frames"], calls[-1]["tail_frames"]), (56, 39))
            energy = calls[-1]["motion_energy"]
            self.assertLess(energy["outgoing"], energy["incoming"])
            generation = game.read_json(self.jobs / response.json()["job_id"] / "generation.json")
            self.assertEqual(generation["guide_mode"], "anchored")
            # Reversed, the calmer loop is now the incoming one and gets the long pin.
            response = client.post("/api/game/transitions", json={"first": endpoints["last"], "last": endpoints["first"]})
            self.assertEqual((calls[-1]["head_frames"], calls[-1]["tail_frames"]), (39, 56))
            # A one-shot endpoint falls back to a plain first/last render.
            response = client.post("/api/game/transitions", json={"first": {"job_id": once.name, "source_id": once_curation[2]["source_id"]},
                                                                   "last": endpoints["last"]})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(calls[-1], "plain")
            generation = game.read_json(self.jobs / response.json()["job_id"] / "generation.json")
            self.assertEqual(generation["guide_mode"], "none")
            self.assertIn("looping clips", generation["guide_note"])
            # The request names no engine: MiniMax H3 is the only one.
            response = client.post("/api/game/transitions", json=endpoints | {"video_model": "ltx23"})
            self.assertEqual(response.status_code, 422, response.text)

    def test_actions_render_on_a_tall_canvas_between_the_endpoint_artworks(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import app.main as main
        from app.game_routes import install_game_routes
        from app.minimax_workflow import build_h3_first_frame_workflow
        out_job, out_curation, in_job, in_curation = self.loops()
        game.save_profile(self.root, self.profile)
        calls = []
        def plain(target, *rest, **kwargs):
            calls.append(target)
            from app.pipeline import load_curation
            return load_curation(target), []
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        with TestClient(app) as client, patch.object(main, "_generate_inbetween", side_effect=plain), patch.object(main, "_require_h3_endpoints"):
            response = client.post("/api/game/transitions", json={
                "first": {"job_id": out_job.name, "source_id": out_curation[2]["source_id"]},
                "last": {"job_id": in_job.name, "source_id": in_curation[1]["source_id"]},
                "action": True, "prompt": "She jumps"})
            self.assertEqual(response.status_code, 200, response.text)
            target = calls[-1]
            generation = game.read_json(target / "generation.json")
            self.assertEqual(generation["guide_mode"], "none")  # free render, no pinned loop clips
            master = Image.open(target / "master_frames" / "frame_000.png")
            self.assertEqual(master.size, (768, 1344))  # tall canvas at the character's own scale
            self.assertEqual(main._h3_canvas(target), (768, 1344))
            box = master.getchannel("A").getbbox()
            self.assertGreater(box[1], 1000)  # ground low: the room is above her
            self.assertAlmostEqual((box[0]+box[2])/2, 384, delta=20)  # centred
            self.assertIn("performs the whole action freely", generation["effective_prompt"])
            self.assertNotIn("treadmill", generation["effective_prompt"])  # gait wording is for gait changes only
            self.assertTrue(generation["source_endpoints"]["action"])
            bad = client.post("/api/game/transitions", json={
                "first": {"job_id": out_job.name, "source_id": out_curation[2]["source_id"]},
                "last": {"job_id": in_job.name, "source_id": in_curation[1]["source_id"]}, "canvas": "tall", "guide": "anchored"})
            self.assertEqual(bad.status_code, 422)
        workflow = build_h3_first_frame_workflow("a.png", "p", 1, last_image_name="b.png", width=768, height=1344)
        self.assertEqual((workflow["13"]["inputs"]["width"], workflow["13"]["inputs"]["height"]), (768, 1344))

    def test_loop_phase_flags_rewinds_and_departures_only(self):
        def at(k, radius=15):
            return ball(60, x=24+9*k, radius=radius)
        pivots = lambda n: [{"x": 60, "y": 110}]*n
        loop = {"job_id": "loop", "frames": [at(k) for k in range(8)], "pivots": pivots(8)}
        still = {"job_id": "still", "frames": [at(0)]*8, "pivots": pivots(8)}
        smooth = [at(k) for k in (0, 1, 2, 3, 4, 5)]
        report = cont.loop_phase_report(smooth, pivots(6), [loop])
        self.assertEqual(report["findings"], [])
        self.assertEqual([m["phase"] for m in report["frames"]], [0, 1, 2, 3, 4, 5])
        rewound = [at(k) for k in (0, 1, 2, 3, 4, 1, 2)]
        kinds = [(f["from"], f["to"], f["kind"]) for f in cont.loop_phase_report(rewound, pivots(7), [loop])["findings"]]
        self.assertEqual(kinds, [(4, 5, "rewind")])
        departing = [at(0), at(1), at(2), ball(60, radius=40)]
        kinds = [f["kind"] for f in cont.loop_phase_report(departing, pivots(4), [loop])["findings"]]
        self.assertEqual(kinds, ["departure"])
        # An idle (frames barely change) has no phase to rewind.
        self.assertEqual(cont.loop_phase_report([at(0)]*4, pivots(4), [still])["findings"], [])

    def test_transition_route_uses_the_guided_render(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import app.main as main
        from app.game_routes import install_game_routes
        out_job, out_curation, in_job, in_curation = self.loops()
        game.save_profile(self.root, self.profile)
        calls = {"h3": []}
        def h3(target, first, last, guide_video, video_frames, after_item_id, prompt, seed, count, *rest):
            calls["h3"].append((Path(guide_video), video_frames, count, Path(last).name))
            from app.pipeline import load_curation
            return load_curation(target), []
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        endpoints = {"first": {"job_id": out_job.name, "source_id": out_curation[0]["source_id"]},
                     "last": {"job_id": in_job.name, "source_id": in_curation[1]["source_id"]}}
        with TestClient(app) as client, patch.object(main, "_generate_h3_guided_inbetween", side_effect=h3), \
                patch.object(main, "_require_h3_endpoints"):
            default = client.post("/api/game/transitions", json=endpoints | {"guide": "loops", "frame_count": 40})
            self.assertEqual(default.status_code, 200, default.text)
        # Both endpoint artworks as references, a guide as long as the render.
        guide_path, video_frames, count, last_name = calls["h3"][0]
        self.assertTrue(guide_path.is_file())
        self.assertEqual((video_frames, count, last_name), (124, 40, "frame_001.png"))
        h3_generation = game.read_json(self.jobs / default.json()["job_id"] / "generation.json")
        self.assertEqual(h3_generation["provider"], "minimax_h3")
        self.assertGreaterEqual(h3_generation["guide"]["frames"], 100)
        self.assertEqual(h3_generation["guide"]["video_frames"], h3_generation["guide"]["frames"])


class AutoKeyingTests(unittest.TestCase):
    def test_threshold_is_chosen_to_avoid_eating_pale_subject(self):
        from app import refine
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            (job / "master_frames").mkdir()
            (job / "generated_frames").mkdir()
            (job / "generated_sources").mkdir()
            Image.new("RGBA", (W, H)).save(job / "master_frames" / "frame_000.png")
            game.write_json(job / "generation.json", {"background_hex": "#00ff00"})
            for n in range(3):
                raw = Image.new("RGB", (W, H), (0, 255, 0))
                draw = ImageDraw.Draw(raw)
                draw.ellipse((30, 30, 90, 90), fill=(150, 60, 50))      # dark subject
                draw.ellipse((50, 50, 70, 70), fill=(90, 220, 80))      # patch close to the key colour
                source_id = f"generated_{uuid.uuid4().hex[:16]}"
                raw.save(job / "generated_sources" / f"{source_id}.png")
                Image.new("RGBA", (W, H)).save(job / "generated_frames" / f"{source_id}.png")
            result = refine.choose_keying(job)
            self.assertLess(result["chosen_threshold"], 185)
            chosen = next(s for s in result["scores"] if s["threshold"] == result["chosen_threshold"])
            aggressive = next(s for s in result["scores"] if s["threshold"] == 185)
            # The patch is enclosed by the subject, so it stays solid even at the most aggressive threshold.
            self.assertEqual((chosen["holes"], aggressive["holes"]), (0, 0))
            keyed = next((job / "generated_frames").glob("*.png"))
            self.assertEqual(cont.enclosed_hole_fraction(Image.open(keyed)), 0)
            self.assertEqual(game.read_json(job / "generation.json")["keying"]["chosen_threshold"], result["chosen_threshold"])

    def test_shading_near_the_key_inside_the_subject_stays_solid(self):
        from app.pipeline import chroma_to_rgba
        raw = Image.new("RGB", (W, H), (125, 125, 125))   # neutral grey render backdrop
        draw = ImageDraw.Draw(raw)
        draw.ellipse((20, 20, 100, 100), fill=(225, 210, 185))   # pale dress
        draw.ellipse((40, 50, 70, 80), fill=(146, 120, 106))     # its shading, ~32 from the grey
        draw.rectangle((75, 45, 80, 75), fill=(125, 125, 125))    # a true gap: the backdrop itself
        rgba = chroma_to_rgba(np.asarray(raw), None, 28, 20)
        self.assertEqual(rgba[65, 55, 3], 255)   # shading kept
        self.assertEqual(rgba[60, 77, 3], 0)     # enclosed gap still cut out
        self.assertEqual(rgba[5, 5, 3], 0)       # outer backdrop cut out

    def test_painted_key_and_full_despill_remove_backdrop_light_only(self):
        from app.pipeline import chroma_to_rgba, key_hue_excess
        raw = Image.new("RGB", (W, H), (8, 162, 24))   # the model's darker "#00ff00"
        draw = ImageDraw.Draw(raw)
        draw.ellipse((20, 20, 100, 100), fill=(225, 210, 185))   # pale dress
        draw.ellipse((45, 45, 60, 60), fill=(150, 215, 140))     # green light painted onto it
        draw.ellipse((70, 60, 85, 75), fill=(140, 40, 50))       # a dark red patch
        plain = chroma_to_rgba(np.asarray(raw), "#00ff00", 60, 8)
        clean = chroma_to_rgba(np.asarray(raw), "#00ff00", 60, 8, full_despill=True)
        self.assertEqual(plain[5, 5, 3], 0)                       # painted backdrop keyed out
        self.assertGreater(key_hue_excess(plain[52, 52, :3], (0, 255, 0)), 20)
        self.assertLessEqual(key_hue_excess(clean[52, 52, :3], (0, 255, 0)), 2)
        self.assertEqual(clean[52, 52, 3], 255)                   # colour fixed, nothing cut out
        self.assertTrue(np.array_equal(clean[67, 77, :3], plain[67, 77, :3]))  # warm colours untouched

    def test_renders_that_lose_the_backdrop_are_refused(self):
        import app.main as main
        green = np.zeros((64, 64, 3), np.uint8); green[:] = (0, 255, 0)
        black = np.zeros((64, 64, 3), np.uint8)
        main._require_backdrop([green, green], "#00ff00")
        with self.assertRaises(RuntimeError):
            main._require_backdrop([green, black], "#00ff00")

    def test_game_renders_read_every_frame_under_the_native_budget(self):
        import app.pipeline as pipeline
        seen = {}

        def capture(path, count, exclude_terminal=False, max_pixels=None, loose=False):
            seen["max_pixels"] = max_pixels
            raise RuntimeError("stop")

        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "read_video_frames", capture):
            job = Path(tmp)
            (job / "game_workflow.json").write_text("{}")
            with self.assertRaises(RuntimeError):
                pipeline.process_video(job / "source.mp4", job, 124)
        self.assertEqual(seen["max_pixels"], pipeline.NATIVE_FRAME_BUDGET)
        self.assertGreater(pipeline.NATIVE_FRAME_BUDGET, 124*768*768)


if __name__ == "__main__":
    unittest.main()
