"""Positional continuity, pose graph and root travel fixtures."""
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import game_workflow as game
from app.game_models import (CharacterProfile, Workflow, GameExport, Landmark, Point, Support, Hub, HubPose, Timing,
                             ExitWindow, InterruptRange)
from app.game_routes import install_game_routes
from app.pipeline import reset_curation
from app.pose_graph import character_graph, legal_transitions

WIDTH, HEIGHT, TOP, BOTTOM, BODY = 140, 60, 10, 50, 10
PIVOT = Point(x=70, y=50)


def body(x):
    """A 10 px wide, 40 px tall opaque figure whose left edge is at x."""
    image = Image.new("RGBA", (WIDTH, HEIGHT))
    for yy in range(TOP, BOTTOM):
        for xx in range(x, x+BODY):
            image.putpixel((xx, yy), (180, 60, 40, 255))
    return image


class ContinuityGraphTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.jobs = self.root / "jobs"
        self.profile = CharacterProfile(character_id="test", profile_id="test", standing_height=40, physical_height_metres=1,
            hubs=[Hub(name="Stand", group="Stand", pose=HubPose(upper_body=Point(x=-10, y=-31))),
                  Hub(name="WalkContactLeft", group="Walk", side="left")])

    def tearDown(self):
        self.temp.cleanup()

    def make_job(self, job_id, xs, **workflow):
        job = self.jobs / job_id
        (job / "master_frames").mkdir(parents=True)
        (job / "source_frames").mkdir()
        for n, x in enumerate(xs):
            image = body(x)
            image.save(job / "master_frames" / f"frame_{n:03d}.png")
            image.convert("RGB").save(job / "source_frames" / f"frame_{n:03d}.png")
        curation = reset_curation(job)
        count = len(xs)
        game.write_json(job / "source.json", {"width": WIDTH, "height": HEIGHT, "source_fps": count, "duration_seconds": 1,
                                              "selected_indices": list(range(count)), "selected_timestamps": [n/count for n in range(count)]})
        settings = Workflow(profile_id="test", **workflow)
        settings.calibration.anchor = PIVOT
        return job, curation, settings

    def save(self, job, settings):
        game.save_workflow(job, settings, self.profile)

    def export(self, job):
        result = game.build_export(job, GameExport())
        return game.read_json(Path(result["asset_path"]) / "animation.json"), game.read_json(Path(result["asset_path"]) / "validation.json")

    def loop_job(self):
        job, curation, settings = self.make_job("bbbbbbbbbbbb", [50, 52, 54, 52])
        settings.timing.playback = "loop"
        self.save(job, settings)
        manifest, _ = self.export(job)
        self.assertAlmostEqual(manifest["continuity"]["largest_step_px"], 2)
        return job

    # --- positional continuity ------------------------------------------------------------------

    def test_deliberate_40px_shift_fails_and_names_frame(self):
        loop = self.loop_job()
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [50, 51, 91, 92, 52])
        settings.continuity.linked_job_ids = [loop.name]
        self.save(job, settings)
        manifest, validation = self.export(job)
        check = validation["checks"]["continuity"]
        self.assertEqual(check["status"], "failed")
        self.assertIn("between frames 1 and 2", check["reason"])
        self.assertEqual(check["evidence"]["largest_step_frames"], [1, 2])
        self.assertAlmostEqual(check["evidence"]["limit_px"], 3)
        self.assertAlmostEqual(manifest["continuity"]["largest_step_metres"], 40/40)
        self.assertIsNotNone(manifest["continuity"]["image_difference"]["maximum"])  # separate metric

    def test_smooth_clip_passes_against_linked_loop(self):
        loop = self.loop_job()
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [50, 51, 52, 53, 52])  # even 1 px steps: no silhouette pops
        settings.continuity.linked_job_ids = [loop.name]
        self.save(job, settings)
        _, validation = self.export(job)
        self.assertEqual(validation["checks"]["continuity"]["status"], "passed")

    def test_unlinked_clip_is_unchecked_and_horizontal_axis_ignores_drops(self):
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [50, 51, 52])
        self.save(job, settings)
        _, validation = self.export(job)
        # No linked clip: steps are judged against their neighbours instead (even 1 px steps pass).
        self.assertEqual(validation["checks"]["continuity"]["status"], "passed")
        job2, _, settings2 = self.make_job("cccccccccccc", [50, 51, 52, 80, 81, 82])
        self.save(job2, settings2)
        self.assertEqual(self.export(job2)[1]["checks"]["continuity"]["status"], "failed")
        from app import continuity as cont
        positions = [{"upper_body": {"x": 0, "y": 0}}, {"upper_body": {"x": 1, "y": 30}}]
        for p in positions:
            p.update(left_foot=None, right_foot=None)
        steps = cont.positional_steps(positions)
        reference = {"largest_step_px": 2}
        self.assertEqual(cont.continuity_report(positions, steps, reference, 1.5, None)["status"], "failed")
        self.assertEqual(cont.continuity_report(positions, steps, reference, 1.5, None, axis="horizontal")["status"], "passed")

    def test_join_reports_jump_beside_exact_endpoint(self):
        a, a_curation, a_settings = self.make_job("aaaaaaaaaaaa", [48, 49, 50])
        b, b_curation, b_settings = self.make_job("bbbbbbbbbbbb", [50, 90, 91])
        self.save(a, a_settings)
        self.save(b, b_settings)
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        response = TestClient(app).post("/api/game/jobs/aaaaaaaaaaaa/join", json={"other_job_id": "bbbbbbbbbbbb",
            "first_item_id": a_curation[-1]["item_id"], "last_item_id": b_curation[0]["item_id"]})
        self.assertEqual(response.status_code, 200, response.text)
        body_ = response.json()
        self.assertEqual(body_["mean_rgba_difference"], 0)  # the join itself is exact
        positional = body_["positional_continuity"]
        self.assertEqual(positional["status"], "failed")
        self.assertIn("second frame 0 and second frame 1", positional["reason"])
        self.assertEqual(body_["adjacent_motion_status"], "failed")

    # --- pose graph -------------------------------------------------------------------

    def test_last_frame_missing_declared_hub_fails(self):
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [55, 56, 57])
        settings.controls.entry_hub, settings.controls.exit_hub = "Stand", "Stand"
        settings.graph.interrupts = [InterruptRange(start_item_id=curation[0]["item_id"], end_item_id=curation[-1]["item_id"], policy="wait_for_window")]
        self.save(job, settings)
        manifest, validation = self.export(job)
        self.assertEqual(validation["checks"]["pose_graph"]["status"], "passed")
        self.assertEqual(manifest["graph"]["windows"][-1]["implicit"], "clip exit")
        job2, curation2, settings2 = self.make_job("cccccccccccc", [55, 56, 75])
        settings2.controls.entry_hub, settings2.controls.exit_hub = "Stand", "Stand"
        settings2.graph.interrupts = settings.graph.interrupts = [InterruptRange(start_item_id=curation2[0]["item_id"], end_item_id=curation2[-1]["item_id"], policy="committed")]
        self.save(job2, settings2)
        manifest, validation = self.export(job2)
        check = validation["checks"]["pose_graph"]
        self.assertEqual(check["status"], "failed")
        self.assertEqual(check["evidence"]["checks"]["exit"]["status"], "failed")
        self.assertGreater(check["evidence"]["checks"]["exit"]["max_distance_px"], self.profile.pose_tolerance)

    def test_windows_policies_and_hub_distances(self):
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [55, 70, 56, 55])
        settings.controls.entry_hub, settings.controls.exit_hub = "Stand", "Stand"
        settings.graph.windows = [ExitWindow(item_id=curation[2]["item_id"], hub="Stand", next_clips=["StandToWalk"])]
        settings.graph.interrupts = [InterruptRange(start_item_id=curation[0]["item_id"], end_item_id=curation[1]["item_id"], policy="committed")]
        settings.graph.distance_hubs = ["Stand"]
        self.save(job, settings)
        manifest, validation = self.export(job)
        graph = manifest["graph"]
        self.assertEqual(graph["interrupt_policy_per_frame"], ["committed", "committed", "unspecified", "unspecified"])
        self.assertEqual(validation["checks"]["pose_graph"]["status"], "unchecked")  # frames 2-3 lack a policy
        self.assertEqual(graph["hub_distances"]["Stand"]["frames_within_tolerance"], [0, 2, 3])
        self.assertEqual(graph["windows"][0]["status"], "passed")

    def test_coverage_lists_missing_gait_edges_from_packages(self):
        packages = self.root / "packages"
        for name, entry, exit_, loop in [("StandToWalk", "Stand", "WalkPhase0", False), ("WalkToStand", "WalkRightContact", "Stand", False),
                                         ("Walk", "WalkRightPreContact", "WalkRightPreContact", True),
                                         ("StandToRun", "Stand", "RunPhase0", False), ("RunToStand", "RunLeftContact", "Stand", False)]:
            (packages / name).mkdir(parents=True)
            (packages / name / "animation.json").write_text(json.dumps(
                {"name": name, "loop": loop, "entry_hub": {"hub": entry}, "exit_hub": {"hub": exit_}}), encoding="utf-8")
        template = next(t for t in game.profile_templates() if t["template_id"] == "biped-locomotion")
        fields = {k: v for k, v in template.items() if k not in ("template_id", "description")}
        biped = CharacterProfile(character_id="biped", profile_id="biped", standing_height=400, **fields)
        graph = character_graph(biped, self.jobs, [str(packages)])
        missing = graph["coverage"]["missing_edges"]
        self.assertIn({"from": "Walk", "to": "Run"}, missing)
        self.assertIn({"from": "Run", "to": "Walk"}, missing)
        self.assertNotIn({"from": "Stand", "to": "Walk"}, missing)
        self.assertIn("Crouch", graph["coverage"]["hubs_that_cannot_be_left"])
        variants = {(v["from"], v["to"]): v for v in graph["coverage"]["gait_exit_variants"]}
        self.assertTrue(variants[("Walk", "Stand")]["status"].startswith("single_variant"))
        self.assertEqual(len(graph["clips"]), 5)

    def test_graph_lists_exports_and_legal_transitions(self):
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [55, 70, 56, 55])
        settings.controls.entry_hub, settings.controls.exit_hub = "Stand", "Stand"
        settings.graph.clip_name = "Idle"
        settings.timing.playback = "loop"
        settings.graph.windows = [ExitWindow(item_id=curation[2]["item_id"], hub="Stand", next_clips=["StandToWalk"])]
        settings.graph.interrupts = [InterruptRange(start_item_id=curation[0]["item_id"], end_item_id=curation[-1]["item_id"], policy="wait_for_window")]
        self.save(job, settings)
        self.export(job)
        graph = character_graph(self.profile, self.jobs)
        self.assertEqual([c["clip"] for c in graph["clips"]], ["Idle"])
        self.assertEqual(legal_transitions(graph, "Idle", 1), [{"at_frame": 2, "hub": "Stand", "policy": "wait_for_window",
                                                               "clips": ["StandToWalk"], "wraps": False}])
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        game.save_profile(self.root, self.profile)
        client = TestClient(app)
        self.assertEqual(client.get("/api/game/profiles/test/graph").status_code, 200)
        exported = client.post("/api/game/profiles/test/graph/export", json={"destinations": [str(self.root / "game")]})
        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertTrue((self.root / "game/clips/graph_test.json").is_file())
        transitions = client.get("/api/game/profiles/test/graph/transitions", params={"clip": "Idle", "frame": 3}).json()
        self.assertEqual(transitions["transitions"][0]["at_frame"], 0)  # loop wraps to its first window
        self.assertTrue(transitions["transitions"][0]["wraps"])

    # --- character-agnostic target height ---------------------------------------

    def test_clip_target_height_overrides_profile_and_is_recorded(self):
        from pydantic import ValidationError
        from app.game_models import Calibration
        with self.assertRaises(ValidationError):
            Calibration(target_standing_height=80)  # an override needs its reason
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [55, 56, 57])
        settings.calibration.standing_source_id = curation[0]["source_id"]
        settings.calibration.standing_height_source_pixels = 40
        settings.calibration.measurement_method = "manual head-to-ground"
        self.save(job, settings)
        manifest, validation = self.export(job)
        self.assertEqual(validation["checks"]["calibration"]["status"], "passed")  # matches profile 40 px
        settings.calibration.target_standing_height = 80
        settings.calibration.target_standing_height_provenance = "library authored at double scale"
        self.save(job, settings)
        manifest, validation = self.export(job)
        self.assertEqual(validation["checks"]["calibration"]["status"], "failed")  # 40 px measured vs 80 px target
        self.assertEqual(manifest["calibration"]["target_standing_height"], 80)
        self.assertEqual(manifest["calibration"]["profile_standing_height"], 40)
        self.assertIn("clip override", manifest["calibration"]["target_standing_height_source"])
        self.assertTrue(any("overrides profile" in d for d in manifest["provenance"]["deviations"]))
        settings.calibration.standing_height_source_pixels = None
        settings.calibration.standing_source_id = settings.calibration.measurement_method = None
        self.save(job, settings)
        manifest, _ = self.export(job)
        self.assertEqual(manifest["calibration"]["pixels_per_metre"], 80)  # unmeasured: target / 1 m

    def test_no_character_is_built_in(self):
        from pydantic import ValidationError
        self.assertEqual(game.profiles(self.root), [])
        with self.assertRaisesRegex(ValueError, "does not exist"):
            game.get_profile(self.root, "someone")
        with self.assertRaises(ValidationError):
            Workflow()  # a workflow must name its character profile
        templates = game.profile_templates()
        self.assertIn("biped-locomotion", [t["template_id"] for t in templates])
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        client = TestClient(app)
        self.assertEqual(client.get("/api/game/profiles").json(), {"profiles": []})
        self.assertTrue(client.get("/api/game/profile-templates").json()["templates"])

    def test_uniform_sheet_path_is_a_profile_setting(self):
        from pydantic import ValidationError
        for bad in ["../outside/{clip_name}.png", "C:/abs/{clip_name}.png", "art/{unknown}.png", "art/{clip_name}.gif"]:
            with self.assertRaises(ValidationError):
                CharacterProfile(character_id="x", profile_id="x", standing_height=10, uniform_sheet_path=bad)
        self.profile = self.profile.model_copy(update={"uniform_sheet_path": "sprites/{profile_id}/Hero_{clip_name}.png"})
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [55, 56, 57])
        self.save(job, settings)
        result = game.build_export(job, GameExport(delivery_root=str(self.root / "game"), clip_name="Idle"))
        self.assertEqual(result["uniform_sheet_paths"], [str((self.root / "game/sprites/test/Hero_Idle.draft.png").resolve())])
        self.assertTrue((self.root / "game/sprites/test/Hero_Idle.draft.png").is_file())

    # --- root travel -------------------------------------------------------------------

    def gait_job(self, job_id="dddddddddddd"):
        job, curation, settings = self.make_job(job_id, [55, 55, 55, 55])
        settings.controls.motion_mode = "in_place_gait"
        settings.timing = Timing(policy="uniform", fps=4, playback="loop")
        for item, x in zip(curation, [40, 30, 22, 31]):
            settings.landmarks.append(Landmark(item_id=item["item_id"], name="left_foot", position=Point(x=x, y=50)))
        settings.supports = [Support(name="left", anatomy="left_foot", start_item_id=curation[0]["item_id"], end_item_id=curation[2]["item_id"])]
        return job, curation, settings

    def test_root_travel_keeps_planted_foot_fixed_and_matches_cycle_speed(self):
        job, curation, settings = self.gait_job()
        self.save(job, settings)
        manifest, validation = self.export(job)
        travel = manifest["root_travel"]
        steps = [s["forward_px"] for s in travel["steps"]]
        self.assertEqual(steps[:2], [10, 8])
        self.assertAlmostEqual(steps[2], 8*2/3+10/3)  # interpolated across flight
        self.assertEqual(travel["steps"][2]["provenance"], "interpolated across flight")
        root, world = 0.0, []
        for n in range(3):
            world.append(root+[40, 30, 22][n]-PIVOT.x)
            root += steps[n]
        self.assertLessEqual(max(world)-min(world), self.profile.contact_tolerance)
        self.assertAlmostEqual(travel["total_forward_px"], 36)
        self.assertEqual(validation["checks"]["root_travel"]["status"], "passed")
        self.assertEqual(manifest["speed_contract"]["provenance"], "measured per-frame root travel; never the requested speed")

    def windowed_gait(self):
        """Gait loop with uneven planted speeds 40, 32 px/s and a left-contact window at frame 1."""
        gait, curation, settings = self.gait_job()
        settings.controls.entry_hub = settings.controls.exit_hub = "WalkContactLeft"
        settings.graph.windows = [ExitWindow(item_id=curation[1]["item_id"], hub="WalkContactLeft")]
        self.save(gait, settings)
        manifest, validation = self.export(gait)
        return gait, manifest, validation

    def transition(self, feet, entry_job, exit_job="stationary", support_end=2, job_id="aaaaaaaaaaaa"):
        job, curation, settings = self.make_job(job_id, [55]*len(feet))
        settings.timing = Timing(policy="uniform", fps=4)
        settings.controls.entry_hub, settings.controls.exit_hub = "WalkContactLeft", "Stand"
        for item, x in zip(curation, feet):
            if x is not None:
                settings.landmarks.append(Landmark(item_id=item["item_id"], name="left_foot", position=Point(x=x, y=50)))
        settings.supports = [Support(name="left", anatomy="left_foot", start_item_id=curation[0]["item_id"], end_item_id=curation[support_end]["item_id"])]
        settings.continuity.entry_speed_job_id, settings.continuity.exit_speed_job_id = entry_job, exit_job
        self.save(job, settings)
        return self.export(job)

    def test_loop_with_uneven_speed_is_not_a_false_failure(self):
        _, manifest, validation = self.windowed_gait()
        self.assertEqual(validation["checks"]["root_travel"]["status"], "passed")
        contract = manifest["speed_contract"]
        self.assertAlmostEqual(contract["drawn_ground_speed_px_per_second"], 36)
        self.assertAlmostEqual(manifest["contacts"]["reference_speed_pixels_per_second"], 36)
        self.assertIn("stride / cycle time", manifest["contacts"]["reference_speed_provenance"])
        self.assertAlmostEqual(contract["planted_mean_speed_px_per_second"], 36)  # (10+8) px over 0.5 s

    def test_entry_speed_is_compared_with_the_phase_matched_loop_step(self):
        gait, _, _ = self.windowed_gait()
        # First step 8 px in 0.25 s = 32 px/s: equals the loop's step out of its window, not its 36 px/s average.
        manifest, validation = self.transition([40, 32, 26, None], gait.name)
        entry = manifest["speed_contract"]["comparisons"][0]
        self.assertEqual(entry["target_px_per_second"], 32)
        self.assertIn("planted loop step 1->2 leaving the WalkContactLeft window, at the window", entry["target_source"])
        self.assertTrue(entry["agrees"])
        # 11 px = 44 px/s: 37.5% off the phase-matched step and beyond the 2 px (8 px/s) measurement precision.
        manifest, validation = self.transition([40, 29, 26, None], gait.name, job_id="cccccccccccc")
        self.assertEqual(manifest["speed_contract"]["comparisons"][0]["measurement_uncertainty_px_per_second"], 8)
        self.assertEqual(validation["checks"]["root_travel"]["status"], "failed")

    def test_phase_target_skips_interpolated_loop_steps(self):
        from app import continuity as cont
        manifest = {"graph": {"windows": [{"hub": "H", "output_index": 2}]},
                    "root_travel": {"steps": [{"from": 0, "to": 1, "speed_px_per_second": 10, "measured": True},
                                              {"from": 1, "to": 2, "speed_px_per_second": 20, "measured": False},
                                              {"from": 2, "to": 3, "speed_px_per_second": 30, "measured": False},
                                              {"from": 3, "to": 0, "speed_px_per_second": 40, "measured": True}]}}
        # Steps 1->2 and 2->3 beside the window are airborne: no like-for-like reference exists.
        speed, source = cont.loop_phase_speed(manifest, "H", "leaving")
        self.assertIsNone(speed)
        self.assertIn("airborne at this phase", source)
        self.assertIsNone(cont.loop_phase_speed(manifest, "H", "arriving")[0])
        manifest["graph"]["windows"][0]["output_index"] = 0
        self.assertEqual(cont.loop_phase_speed(manifest, "H", "leaving")[0], 10)  # planted step 0->1 out of the window
        self.assertEqual(cont.loop_phase_speed(manifest, "H", "arriving")[0], 40)  # planted step 3->0 into it

    def test_flight_at_the_edge_is_bracketed_by_the_neighbour_but_never_compared(self):
        gait, _, _ = self.windowed_gait()
        manifest, validation = self.transition([40, 32, 26, None], gait.name)
        travel = manifest["root_travel"]
        self.assertTrue(travel["complete"])
        last = travel["steps"][-1]
        self.assertFalse(last["measured"])
        self.assertIn("neighbouring clip", last["provenance"])
        self.assertAlmostEqual(last["speed_px_per_second"], 12)  # halfway from 24 px/s to stationary
        exit_ = manifest["speed_contract"]["comparisons"][1]
        self.assertIsNone(exit_["agrees"])
        self.assertIn("never compared", exit_["unavailable_reason"])
        self.assertEqual(validation["checks"]["root_travel"]["status"], "unchecked")

    def test_generated_frames_are_keyed_against_the_prepared_background(self):
        from unittest.mock import patch
        import numpy as np
        from app import pipeline
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [55, 56])
        self.save(job, settings)
        frame = self.root / "generated.png"
        Image.new("RGB", (WIDTH, HEIGHT), (0, 255, 0)).save(frame)
        calls = []
        real = pipeline.remove_background
        def spy(rgb, mode, background_hex, threshold, feather, *more):
            calls.append(background_hex)
            return real(rgb, mode, background_hex, threshold, feather, *more)
        with patch("app.pipeline.remove_background", side_effect=spy):
            pipeline.add_generated_frames(job, [frame], curation[0]["item_id"], "chroma", 28, 20, "#00ff00")
        self.assertEqual(calls, ["#00ff00"])

    def test_transition_speed_contract_starts_at_zero_and_matches_exit_gait(self):
        gait, _, gait_settings = self.gait_job()
        self.save(gait, gait_settings)
        self.export(gait)
        job, curation, settings = self.make_job("aaaaaaaaaaaa", [55, 55, 55, 55])
        for item, x in zip(curation, [40, 40, 35, 26]):
            settings.landmarks.append(Landmark(item_id=item["item_id"], name="left_foot", position=Point(x=x, y=50)))
        settings.supports = [Support(name="left", anatomy="left_foot", start_item_id=curation[0]["item_id"], end_item_id=curation[-1]["item_id"])]
        settings.continuity.entry_speed_job_id, settings.continuity.exit_speed_job_id = "stationary", gait.name
        self.save(job, settings)
        manifest, validation = self.export(job)
        contract = manifest["speed_contract"]
        self.assertEqual(contract["entry_speed_px_per_second"], 0)
        self.assertAlmostEqual(contract["exit_speed_px_per_second"], 36)
        self.assertEqual(validation["checks"]["root_travel"]["status"], "passed")
        settings.landmarks[-1] = Landmark(item_id=curation[-1]["item_id"], name="left_foot", position=Point(x=31, y=50))
        self.save(job, settings)
        _, validation = self.export(job)
        self.assertEqual(validation["checks"]["root_travel"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
