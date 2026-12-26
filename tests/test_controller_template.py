"""Controller templates: validation, applying to profiles, build plan order and coverage."""
import json
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import game_workflow as game
from app.controller_template import (ControllerTemplate, apply_to_profile, build_plan, load_template, load_templates,
                                     required_edges, template_coverage, template_hash, CONTROLLER_TEMPLATES)
from app.game_models import CharacterProfile, Hub
from app.game_routes import install_game_routes


def biped_profile(**overrides) -> CharacterProfile:
    template = next(t for t in game.profile_templates() if t["template_id"] == "biped-locomotion")
    data = {k: v for k, v in template.items() if k not in ("template_id", "description")}
    return CharacterProfile.model_validate(data | {"character_id": "test", "profile_id": "test", "standing_height": 100} | overrides)


def raw_template() -> dict:
    return json.loads((CONTROLLER_TEMPLATES / "platformer_2d.json").read_text(encoding="utf-8")) | {"template_id": "custom"}


class ControllerTemplateTests(unittest.TestCase):
    def test_shipped_templates_validate(self):
        templates = load_templates()
        self.assertIn("platformer_2d", [t.template_id for t in templates])
        template = load_template("platformer_2d")
        self.assertEqual(template_hash(template), template_hash(load_template("platformer_2d")))
        self.assertEqual(template.default_state, "Idle")
        self.assertEqual(template.state("Mantle").clips(), ["MantleLow", "MantleMid", "MantleHigh"])
        with self.assertRaisesRegex(ValueError, "does not exist"):
            load_template("../profile-templates/biped-locomotion")

    def test_broken_references_are_rejected(self):
        bad_state = raw_template()
        bad_state["transitions"].append({"from": "Idle", "to": "Swim", "kind": "auto"})
        bad_hub = raw_template()
        bad_hub["states"][0]["hub_group"] = "Ceiling"
        bad_param = raw_template()
        bad_param["transitions"][0]["conditions"] = [{"parameter": "altitude", "op": ">", "value": 1}]
        trigger_compare = raw_template()
        trigger_compare["transitions"][5]["conditions"] = [{"parameter": "jump", "op": "==", "value": True}]
        duplicate_clip = raw_template()
        duplicate_clip["transitions"][0]["name"] = "Walk"
        gait_to_action = raw_template()
        gait_to_action["transitions"][0]["to"] = "Jump"
        for case, message in [(bad_state, "unknown state"), (bad_hub, "does not declare"), (bad_param, "unknown parameter"),
                              (trigger_compare, "must not compare"), (duplicate_clip, "must be unique"),
                              (gait_to_action, "two loops")]:
            with self.subTest(message), self.assertRaisesRegex(ValidationError, message):
                ControllerTemplate.model_validate(case)

    def test_required_edges_cover_gait_changes_and_group_changing_actions(self):
        edges = required_edges(load_template("platformer_2d"))
        for edge in (["Stand", "Walk"], ["Walk", "Stand"], ["Walk", "Run"], ["Run", "Stand"], ["Stand", "Air"], ["Air", "Stand"]):
            self.assertIn(edge, edges)
        self.assertNotIn(["Run", "Run"], edges)  # RunJump stays in its group
        self.assertEqual(len(edges), len({tuple(e) for e in edges}))

    def test_apply_keeps_existing_hubs_and_adds_only_missing(self):
        artwork = Hub(name="Stand", group="Stand", job_id="a"*12, source_id="frame_000")
        profile = biped_profile()
        profile = profile.model_copy(update={"hubs": [artwork] + [h for h in profile.hubs if h.name != "Stand"]})
        proposed, changes = apply_to_profile(profile, load_template("platformer_2d"))
        names = [h.name for h in proposed.hubs]
        self.assertEqual(names[:len(profile.hubs)], [h.name for h in profile.hubs])
        self.assertEqual(proposed.hubs[0], artwork)
        self.assertEqual(changes["added_hubs"], ["Hang"])  # Air, Walk and Run contacts already exist
        self.assertIn(["Stand", "Air"], changes["added_required_edges"])
        self.assertNotIn(["Stand", "Walk"], changes["added_required_edges"])  # already required
        again, second = apply_to_profile(proposed, load_template("platformer_2d"))
        self.assertTrue(second["unchanged"])
        self.assertEqual(again.required_edges, proposed.required_edges)

    def test_apply_skips_a_hub_whose_group_and_side_exist_under_another_name(self):
        profile = CharacterProfile(character_id="c", profile_id="c", standing_height=50,
                                   hubs=[Hub(name="IdlePose", group="Stand"), Hub(name="LeftStep", group="Walk", side="left")])
        _, changes = apply_to_profile(profile, load_template("platformer_2d"))
        self.assertNotIn("Stand", changes["added_hubs"])
        self.assertNotIn("WalkContactLeft", changes["added_hubs"])
        self.assertIn("WalkContactRight", changes["added_hubs"])

    def test_build_plan_runs_each_step_after_what_it_needs(self):
        plan = build_plan(load_template("platformer_2d"))
        order = [s["step_id"] for s in plan]
        self.assertEqual(order[0], "Idle")
        self.assertEqual(len(order), len(set(order)))
        for step in plan:
            for dependency in step["depends_on"]:
                self.assertLess(order.index(dependency), order.index(step["step_id"]), step["step_id"])
        self.assertIn("StandToWalkLeft", order)
        self.assertIn("StandToWalkRight", order)
        self.assertLess(order.index("Walk"), order.index("StandToWalkLeft"))
        self.assertLess(order.index("Jump"), order.index("Fall"))  # Air artwork comes from the jump
        self.assertLess(order.index("Jump"), order.index("Land"))
        kinds = [s["kind"] for s in plan]
        self.assertLess(max(i for i, k in enumerate(kinds) if k == "loop"), kinds.index("gait_change"))

    def test_build_plan_uses_existing_artwork_and_reports_unbuildable_groups(self):
        profile = CharacterProfile(character_id="c", profile_id="c", standing_height=50,
                                   hubs=[Hub(name="Air", group="Air", job_id="b"*12, source_id="frame_001")])
        fall = next(s for s in build_plan(load_template("platformer_2d"), profile) if s["step_id"] == "Fall")
        self.assertEqual(fall["depends_on"], [])  # Air already has artwork
        broken = raw_template()
        broken["hubs"].append({"name": "Ceiling", "group": "Ceiling"})
        broken["states"].append({"name": "Crawl", "kind": "one_shot", "entry_hub": "Ceiling", "exit_hub": "Stand"})
        with self.assertRaisesRegex(ValueError, "Ceiling"):
            build_plan(ControllerTemplate.model_validate(broken))

    def test_coverage_reports_missing_side_and_unvalidated_clips(self):
        template = load_template("platformer_2d")
        graph = {"clips": [
            {"clip": "Idle", "source": "sprite_studio", "job_id": "1"*12, "validation_status": "validated"},
            {"clip": "Walk", "source": "sprite_studio", "job_id": "2"*12, "validation_status": "draft"},
            {"clip": "IdleToWalkL", "source": "sprite_studio", "job_id": "3"*12, "validation_status": "validated",
             "entry_group": "Stand", "exit_group": "Walk", "entry_side": "left"}]}
        report = template_coverage(template, graph)
        sides = {(t["clip"], t["present"]) for t in report["gait_changes"] if t["transition"] == "StandToWalk"}
        self.assertEqual(sides, {("StandToWalkLeft", True), ("StandToWalkRight", False)})
        self.assertIn("StandToWalkRight", report["missing_clips"])
        self.assertNotIn("StandToWalkLeft", report["missing_clips"])  # matched by groups and side, not name
        self.assertEqual(report["unvalidated_clips"], ["Walk"])
        self.assertIn("MantleHigh", report["missing_clips"])
        self.assertFalse(report["complete"])


class ControllerTemplateRouteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        app = FastAPI()
        install_game_routes(app, self.root, self.root / "jobs")
        self.client = TestClient(app)
        game.save_profile(self.root, biped_profile())

    def tearDown(self):
        self.temp.cleanup()

    def test_routes_list_read_apply_and_graph(self):
        listing = self.client.get("/api/game/controller-templates").json()["templates"]
        self.assertIn("StandToWalk", next(t for t in listing if t["template_id"] == "platformer_2d")["gait_changes"])
        detail = self.client.get("/api/game/controller-templates/platformer_2d").json()
        self.assertEqual(detail["build_plan"][0]["step_id"], "Idle")
        self.assertEqual(self.client.get("/api/game/controller-templates/nope").status_code, 404)

        proposal = self.client.post("/api/game/profiles/test/apply-template", json={"template_id": "platformer_2d"}).json()
        self.assertFalse(proposal["saved"])
        self.assertEqual(game.get_profile(self.root, "test").revision, 1)
        saved = self.client.post("/api/game/profiles/test/apply-template",
                                 json={"template_id": "platformer_2d", "save": True}).json()
        self.assertTrue(saved["saved"])
        self.assertEqual(game.get_profile(self.root, "test").revision, 2)
        self.assertIn("Hang", [h.name for h in game.get_profile(self.root, "test").hubs])

        graph = self.client.get("/api/game/profiles/test/graph", params={"template": "platformer_2d"}).json()
        self.assertIn("Idle", graph["controller"]["missing_clips"])
        self.assertNotIn("controller", self.client.get("/api/game/profiles/test/graph").json())


if __name__ == "__main__":
    unittest.main()
