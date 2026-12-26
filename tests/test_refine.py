"""Transitions between calibrated clips, contact tracking and the measured-check summary."""
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import game_workflow as game
from app import refine
from app.game_models import CharacterProfile, Workflow, Hub, HubPose, Point
from app.game_routes import install_game_routes
from app.pipeline import reset_curation, load_curation, save_curation

WIDTH, HEIGHT = 140, 60


def figure(x, torso_shift=0, missing_leg=False, colour=(180, 60, 40)):
    image = Image.new("RGBA", (WIDTH, HEIGHT))
    pixels = image.load()
    for y in range(10, 50):
        shift = torso_shift if y < 30 else 0
        for xx in range(x+shift, x+shift+10):
            if missing_leg and y >= 35 and xx < x+5:
                continue
            pixels[xx, y] = (*colour, 255)
    return image


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.jobs = self.root / "jobs"
        self.profile = CharacterProfile(character_id="test", profile_id="test", standing_height=40, physical_height_metres=1,
                                        hubs=[Hub(name="Stand", group="Stand", pose=HubPose(upper_body=Point(x=-9, y=-31)))])
        game.save_profile(self.root, self.profile)

    def tearDown(self):
        self.temp.cleanup()

    def stand_clip(self, job_id, xs, entry="Stand", exit_="Stand"):
        job = self.jobs / job_id
        (job / "master_frames").mkdir(parents=True)
        (job / "source_frames").mkdir()
        for n, x in enumerate(xs):
            figure(x).save(job / "master_frames" / f"frame_{n:03d}.png")
            figure(x).convert("RGB").save(job / "source_frames" / f"frame_{n:03d}.png")
        curation = reset_curation(job)
        game.write_json(job / "source.json", {"width": WIDTH, "height": HEIGHT, "source_fps": len(xs), "duration_seconds": 1,
                                              "selected_indices": list(range(len(xs))), "selected_timestamps": [n/len(xs) for n in range(len(xs))]})
        settings = Workflow(profile_id="test")
        settings.calibration.anchor = Point(x=70, y=50)
        settings.controls.entry_hub, settings.controls.exit_hub = entry, exit_
        game.save_workflow(job, settings, self.profile)
        game.build_export(job, refine_export_options())
        return job, curation

    def generator(self, candidates):
        """Stand-in for the provider: writes candidate RGBA frames between the endpoints."""
        def generate(target, first, last, first_id, prompt, seed, count, mode, threshold, feather, exact, **kwargs):
            with Image.open(first) as opened:
                canvas = opened.size
            with Image.open(first) as opened:
                box = opened.getchannel("A").getbbox()
            directory = target / "generated_frames"
            directory.mkdir(exist_ok=True)
            curation = load_curation(target)
            inserted = []
            for spec in candidates(seed):
                image = Image.new("RGBA", canvas)
                image.alpha_composite(figure(**spec), (box[0]-55, box[1]-10))  # endpoint figure sits at x=55
                source_id = f"generated_{uuid.uuid4().hex[:16]}"
                image.save(directory / f"{source_id}.png")
                inserted.append({"item_id": f"item_{uuid.uuid4().hex[:16]}", "source_id": source_id, "enabled": True})
            return save_curation(target, curation[:1]+inserted+curation[1:]), []
        return generate

    def test_hub_endpoints_validate_against_the_latest_profile_revision(self):
        import app.main as main
        a, a_curation = self.stand_clip("aaaaaaaaaaaa", [55, 56, 55])  # snapshot: revision 1
        updated = self.profile.model_copy(deep=True)
        updated.hubs = [Hub(name="Stand", group="Stand", job_id=a.name, source_id=a_curation[-1]["source_id"],
                            pose=HubPose(upper_body=Point(x=-9, y=-31))),
                        Hub(name="Later", group="Stand", job_id=a.name, source_id=a_curation[0]["source_id"],
                            pose=HubPose(upper_body=Point(x=-9, y=-31)))]
        latest = game.save_profile(self.root, updated)["revision"]
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        body = {"first": {"profile_id": "test", "hub_name": "Stand"}, "last": {"profile_id": "test", "hub_name": "Later"}}
        with TestClient(app) as client, patch.object(main, "_generate_inbetween", side_effect=self.generator(lambda seed: [{"x": 55}])), \
                patch.object(main, "_require_h3_endpoints"):
            response = client.post("/api/game/transitions", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["profile"]["revision"], latest)


class ObserverFindingTests(unittest.TestCase):
    """Regression tests for the issues found by the first observer run."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_silhouette_pops_are_flagged_where_upper_body_continuity_misses_them(self):
        from app import continuity as cont
        pivots = [{"x": 70, "y": 50}]*5
        frames = [figure(55), figure(55), figure(55, missing_leg=True), figure(55), figure(55)]
        report = cont.pose_report(cont.pose_steps(frames, pivots), .05, .05)
        self.assertEqual([(s["from"], s["to"]) for s in report["offending_steps"]], [(1, 2), (2, 3)])
        # The upper body never moved, so the old check alone would have passed.
        positions = cont.local_positions(frames, pivots)
        self.assertEqual(cont.positional_steps(positions)["largest_step_px"], 0)

    def test_small_moves_change_the_silhouette_smoothly(self):
        from app import continuity as cont
        frames = [figure(x) for x in (50, 51, 52, 53)]
        steps = [s["change"] for s in cont.pose_steps(frames, [{"x": 70, "y": 50}]*4)["steps"]]
        self.assertLess(max(steps)-min(steps), .02)  # no aliasing into 0 / large alternation
        self.assertEqual(cont.pose_report(cont.pose_steps(frames, [{"x": 70, "y": 50}]*4), None, None)["offending_steps"], [])

    def test_generated_frames_are_despilled_and_fringe_is_measured(self):
        from app import continuity as cont
        from app.pipeline import add_generated_frames
        job = self.root / "jobs" / "aaaaaaaaaaaa"
        (job / "master_frames").mkdir(parents=True)
        figure(55).save(job / "master_frames" / "frame_000.png")
        figure(55).save(job / "master_frames" / "frame_001.png")
        curation = reset_curation(job)
        rgb = Image.new("RGB", (WIDTH, HEIGHT), (0, 255, 0))
        rgb.paste((180, 60, 40), (55, 10, 65, 50))
        rgb.paste((120, 200, 60), (54, 10, 55, 50))  # a green-tinted edge column, as keying leaves behind
        rgb.paste((120, 200, 60), (65, 10, 66, 50))
        path = self.root / "frame.png"
        rgb.save(path)
        _, sources = add_generated_frames(job, [path], curation[0]["item_id"], "chroma", 120, 4, "#00ff00")
        with Image.open(job / sources[0]["url"]) as cleaned:
            self.assertLessEqual(cont.fringe_fraction(cleaned, (0, 255, 0)), cont.FRINGE_LIMIT)
        tinted = np.asarray(figure(55)).copy()
        tinted[10:50, 55] = (120, 200, 60, 255)
        tinted[10:50, 64] = (120, 200, 60, 255)
        self.assertGreater(cont.fringe_fraction(Image.fromarray(tinted, "RGBA"), (0, 255, 0)), cont.FRINGE_LIMIT)

    def test_feet_together_splitting_breaks_the_track(self):
        def feature(clusters):
            return {"contacts": {"grounded": True, "bottom": 0, "clusters": [{"x": x, "width": w} for x, w in clusters]}}
        # Feet together (one wide cluster) drifting 1 px per frame, then splitting into two feet.
        features = [feature([(10, 40)]), feature([(9, 40)]), feature([(8, 40)]), feature([(-20, 34), (40, 34)])]
        tracks = refine.track_contacts(features, 1, 40)
        self.assertEqual((tracks[0]["start"], tracks[0]["end"]), (0, 2))
        self.assertGreaterEqual(tracks[0]["confidence"], .6)
        split = [t for t in tracks if t["start"] == 2]
        self.assertTrue(all(t["confidence"] < .6 for t in split))  # one step cannot confirm itself


def refine_export_options():
    from app.game_models import GameExport
    return GameExport(deliver=False, export_phases=False)


class MeasuredChecksTests(unittest.TestCase):
    def test_unmeasurable_checks_do_not_block_but_failures_do(self):
        ok = {"continuity": "passed", "join_motion": "passed", "clipping": "passed", "root_travel": "unchecked", "pose_graph": "passed"}
        self.assertTrue(refine.measured_ok(ok))
        self.assertFalse(refine.measured_ok(ok | {"root_travel": "failed"}))
        self.assertFalse(refine.measured_ok(ok | {"continuity": "unchecked"}))  # motion must be measured
        self.assertFalse(refine.measured_ok({}))

    def test_loop_key_checks_add_the_seam_from_the_export(self):
        with tempfile.TemporaryDirectory() as directory:
            game.write_json(Path(directory) / "validation.json", {"checks": {"loop_seam": {"status": "failed"},
                                                                             "continuity": {"status": "passed"}}})
            exported = {"export": {"asset_path": directory}, "key_checks": {"continuity": "passed"}}
            self.assertEqual(refine.loop_key_checks(exported), {"continuity": "passed", "loop_seam": "failed"})
            self.assertFalse(refine.measured_ok(refine.loop_key_checks(exported)))


if __name__ == "__main__":
    unittest.main()
