"""Character bundle: written from real exports, gated, verified, and served by its route."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_bundle_fixture import build_fixture  # noqa: E402
from verify_character_bundle import verify  # noqa: E402

from app.character_bundle import BundleGateError, interrupt_ranges, required_clips, unity_pivot, write_bundle
from app import controller_template
from app.game_routes import install_game_routes


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.data, cls.jobs, cls.profile, cls.template, cls.bindings = build_fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def write(self, name, **kw):
        return write_bundle(self.data, self.jobs, self.profile, self.template, self.root / name, self.bindings, **kw)

    def clip(self, report, name):
        return json.loads((Path(report["path"]) / "clips" / name / "clip.json").read_text(encoding="utf-8"))

    def test_gate_refuses_draft_clips_unless_allowed_or_accepted(self):
        with self.assertRaises(BundleGateError) as caught:
            self.write("gated")
        self.assertEqual({b["clip"] for b in caught.exception.blocking}, {c["clip"] for c in required_clips(self.template)})
        self.assertFalse((self.root / "gated" / "mini").exists())
        accepted = {c["clip"]: "Synthetic fixture accepted for tests." for c in required_clips(self.template)}
        report = self.write("accepted", overridden=accepted)
        self.assertEqual((report["gate"]["status"], report["gate"]["blocking"]), ("validated", []))
        self.assertEqual(self.clip(report, "Idle")["validation"]["override"], "Synthetic fixture accepted for tests.")
        missing = dict(self.bindings)
        missing.pop("Fall")
        report = write_bundle(self.data, self.jobs, self.profile, self.template, self.root / "missing", missing, allow_draft=True)
        self.assertIn({"clip": "Fall", "reason": "missing"}, report["gate"]["blocking"])
        self.assertEqual(verify(Path(report["path"])), [])  # a missing clip is listed, not silently absent

    def test_bundle_verifies_and_carries_timing_events_and_handover(self):
        report = self.write("draft", allow_draft=True)
        self.assertEqual(verify(Path(report["path"])), [])
        index = json.loads(Path(report["index"]).read_text(encoding="utf-8"))
        self.assertEqual((index["units"]["pixels_per_unit"], index["template"]["default_state"]), (40, "Idle"))
        self.assertEqual(next(t for t in index["template"]["transitions"] if t["kind"] == "gait_change")["clips"], ["StandToWalk"])
        walk = self.clip(report, "Walk")
        self.assertEqual(sum(f["ticks"] for f in walk["frames"]), walk["timebase"]["ticks"])
        self.assertEqual(walk["contacts"], {"left_foot": [0], "right_foot": [3]})
        self.assertEqual([(e["name"], e["anatomy"]) for e in walk["events"]], [("footstep", "left_foot"), ("footstep", "right_foot")])
        self.assertEqual(walk["graph"]["interrupts"], [{"start": 0, "end": 5, "policy": "wait_for_window"}])
        jump = self.clip(report, "Jump")
        self.assertEqual([e["name"] for e in jump["events"]], ["takeoff"])  # the state asks only for takeoff
        self.assertEqual(jump["graph"]["windows"][-1]["hub"], "Air")
        bridge = self.clip(report, "StandToWalk")
        self.assertEqual((bridge["handover"]["entry"]["action"], bridge["handover"]["exit"]["action"]), ("Idle", "Walk"))
        self.assertEqual(bridge["kind"], "gait_change")

    def test_tampering_and_overwrites(self):
        report = self.write("tamper", allow_draft=True)
        clip = Path(report["path"]) / "clips" / "Land" / "clip.json"
        document = json.loads(clip.read_text(encoding="utf-8"))
        document["frames"][0]["ticks"] += 3
        clip.write_text(json.dumps(document), encoding="utf-8")
        problems = verify(Path(report["path"]))
        self.assertTrue(any("hash does not match" in p for p in problems))
        self.assertTrue(any("ticks" in p for p in problems))
        again = self.write("tamper", allow_draft=True)  # a bundle folder is replaced whole
        self.assertEqual(verify(Path(again["path"])), [])
        (self.root / "foreign" / "mini").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "not a character bundle"):
            self.write("foreign", allow_draft=True)

    def test_helpers(self):
        self.assertEqual(interrupt_ranges(["committed"]*3+["cancel_anywhere"]*2),
                         [{"start": 0, "end": 2, "policy": "committed"}, {"start": 3, "end": 4, "policy": "cancel_anywhere"}])
        self.assertEqual(unity_pivot({"x": 15, "y": 50}, {"x": 10, "y": 10, "width": 10, "height": 40}), [.5, 0])
        self.assertIsNone(unity_pivot({"x": 0, "y": 0}, None))

    def test_route_reports_blocking_clips_and_writes_drafts(self):
        app = FastAPI()
        install_game_routes(app, self.data, self.jobs)
        client = TestClient(app)
        with patch.object(controller_template, "load_template", return_value=self.template):
            refused = client.post("/api/game/profiles/mini/bundle", json={"template_id": "mini_platformer",
                                                                          "bindings": self.bindings,
                                                                          "destination": str(self.root / "route")})
            self.assertEqual(refused.status_code, 409)
            self.assertTrue(refused.json()["detail"]["blocking"])
            written = client.post("/api/game/profiles/mini/bundle", json={"template_id": "mini_platformer", "allow_draft": True,
                                                                          "destination": str(self.root / "route")}).json()
        self.assertEqual(verify(Path(written["path"])), [])
        self.assertEqual(sorted(written["clips"]), sorted(self.bindings))  # found through the graph, no bindings given


if __name__ == "__main__":
    unittest.main()
