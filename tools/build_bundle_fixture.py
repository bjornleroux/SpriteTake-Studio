"""Build a small synthetic character bundle: schematic shapes, not anyone's artwork.

A neutral 40 px rectangle character with a mini side-scroller template (idle, walk,
a gait change, jump, fall, land) is exported through the real game workflow into a
throwaway data folder, then written as a sprite-studio-character/1 bundle. Tests use
it, and the Unity package's EditMode tests import the copy in
engines/unity/com.spritestudio.character/Tests/Fixtures~/MiniPlatformer.

    python tools/build_bundle_fixture.py <destination folder>
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import game_workflow as game  # noqa: E402
from app.character_bundle import write_bundle  # noqa: E402
from app.controller_template import ControllerTemplate  # noqa: E402
from app.game_models import (CharacterProfile, GameExport, Hub, InterruptRange, Landmark, Point, Support,  # noqa: E402
                             Workflow)
from app.pipeline import reset_curation  # noqa: E402

WIDTH, HEIGHT, GROUND, TALL, WIDE = 80, 100, 90, 40, 12

TEMPLATE = {
    "template_id": "mini_platformer", "description": "Synthetic fixture template.", "fps": 24, "default_state": "Idle",
    "parameters": [{"name": "speed", "type": "float", "unit": "m/s"}, {"name": "grounded", "type": "bool"},
                   {"name": "vSpeed", "type": "float"}, {"name": "jump", "type": "trigger"}],
    "hubs": [{"name": "Stand", "group": "Stand"}, {"name": "WalkContactLeft", "group": "Walk", "side": "left"},
             {"name": "WalkContactRight", "group": "Walk", "side": "right"}, {"name": "Air", "group": "Air"}],
    "states": [
        {"name": "Idle", "kind": "loop", "hub_group": "Stand", "motion_mode": "idle"},
        {"name": "Walk", "kind": "loop", "hub_group": "Walk", "motion_mode": "in_place_gait", "speed_range": [0.1, 1.6],
         "events": ["footstep"]},
        {"name": "Jump", "kind": "one_shot", "entry_hub": "Stand", "exit_hub": "Air", "motion_mode": "jump", "action": True,
         "interrupt": "committed", "events": ["takeoff"]},
        {"name": "Fall", "kind": "hold", "hub_group": "Air", "motion_mode": "fall"},
        {"name": "Land", "kind": "one_shot", "entry_hub": "Air", "exit_hub": "Stand", "motion_mode": "jump", "action": True,
         "interrupt": "cancel_anywhere", "events": ["landing"]}],
    "transitions": [
        {"name": "StandToWalk", "from": "Idle", "to": "Walk", "kind": "gait_change",
         "conditions": [{"parameter": "speed", "op": ">", "value": 0.1}], "interrupt": "wait_for_window"},
        {"from": "Walk", "to": "Idle", "kind": "auto", "conditions": [{"parameter": "speed", "op": "<", "value": 0.1}]},
        {"from": "Idle", "to": "Jump", "kind": "trigger", "conditions": [{"parameter": "jump"},
                                                                         {"parameter": "grounded", "op": "==", "value": True}]},
        {"from": "Jump", "to": "Fall", "kind": "auto", "conditions": [{"parameter": "vSpeed", "op": "<", "value": 0}]},
        {"from": "Fall", "to": "Land", "kind": "auto", "conditions": [{"parameter": "grounded", "op": "==", "value": True}]},
        {"from": "Land", "to": "Idle", "kind": "exit_time"}],
    "events": {"footstep": {"detector": "contacts"}, "takeoff": {"detector": "airborne"}, "landing": {"detector": "airborne"}},
}


def figure(lift: int = 0, lean: int = 0) -> Image.Image:
    """A 12x40 block standing on the ground line, lifted and leaning by whole pixels."""
    image = Image.new("RGBA", (WIDTH, HEIGHT))
    bottom = GROUND-lift
    for yy in range(bottom-TALL, bottom):
        shift = lean*(bottom-yy)//TALL
        for xx in range(34+shift, 34+WIDE+shift):
            image.putpixel((xx, yy), (70, 130, 190, 255))
    return image


def make_job(jobs: Path, job_id: str, poses, profile, playback: str, entry: str, exit_: str, motion_mode: str,
             supports=(), linked=(), interrupt="wait_for_window"):
    job = jobs / job_id
    (job / "master_frames").mkdir(parents=True)
    (job / "source_frames").mkdir()
    for n, (lift, lean) in enumerate(poses):
        image = figure(lift, lean)
        image.save(job / "master_frames" / f"frame_{n:03d}.png")
        image.convert("RGB").save(job / "source_frames" / f"frame_{n:03d}.png")
    curation = reset_curation(job)
    count = len(poses)
    game.write_json(job / "source.json", {"width": WIDTH, "height": HEIGHT, "source_fps": 24, "duration_seconds": count/24,
                                          "selected_indices": list(range(count)),
                                          "selected_timestamps": [n/24 for n in range(count)]})
    settings = Workflow.model_validate({"profile_id": profile.profile_id, "timing": {"playback": playback},
                                        "controls": {"motion_mode": motion_mode, "entry_hub": entry, "exit_hub": exit_},
                                        "continuity": {"linked_job_ids": list(linked)}})
    settings.calibration.anchor = Point(x=34+WIDE/2, y=GROUND)
    settings.supports = [Support(name=f"{anatomy}_{n}", anatomy=anatomy, start_item_id=curation[a]["item_id"],
                                 end_item_id=curation[b]["item_id"]) for n, (anatomy, a, b) in enumerate(supports)]
    # Planted feet: the block's bottom corners, confirmed on every frame of each support.
    settings.landmarks = [Landmark(item_id=curation[k]["item_id"], name=anatomy, provenance="synthetic fixture",
                                   position=Point(x=35 if anatomy == "left_foot" else 45, y=GROUND))
                          for anatomy, a, b in supports for k in range(a, b+1)]
    settings.graph.interrupts = [InterruptRange(start_item_id=curation[0]["item_id"], end_item_id=curation[-1]["item_id"],
                                                policy=interrupt)]
    game.save_workflow(job, settings, profile)
    return job


def build_fixture(root: Path):
    """Synthetic profile, template and exported jobs under root; returns (data, jobs, profile, template, bindings)."""
    data, jobs = root / "data", root / "data" / "jobs"
    jobs.mkdir(parents=True)
    profile = CharacterProfile(character_id="mini", profile_id="mini", standing_height=TALL, physical_height_metres=1.0,
                               visual_style="schematic synthetic fixture",
                               hubs=[Hub(**h) for h in TEMPLATE["hubs"]])
    profile = CharacterProfile.model_validate(game.save_profile(data, profile))
    template = ControllerTemplate.model_validate(TEMPLATE)
    still = [(0, 0)]*4
    specs = {
        "Idle": ("a1a1a1a1a1a1", still, "loop", "Stand", "Stand", "idle", (), ()),
        "Walk": ("b2b2b2b2b2b2", [(0, 1), (0, 0), (0, -1), (0, 0), (0, 1), (0, 0)], "loop", "WalkContactLeft", "WalkContactLeft",
                 "in_place_gait", [("left_foot", 0, 2), ("right_foot", 3, 5)], ()),
        "StandToWalk": ("c3c3c3c3c3c3", [(0, 0), (0, 1), (0, 1), (0, 1)], "once", "Stand", "WalkContactLeft", "in_place_gait",
                        (), ("a1a1a1a1a1a1", "b2b2b2b2b2b2")),
        "Jump": ("d4d4d4d4d4d4", [(0, 0), (0, 0), (8, 0), (16, 0), (20, 0), (20, 0)], "once", "Stand", "Air", "jump", (), (),
                 "committed"),
        "Fall": ("e5e5e5e5e5e5", [(20, 0), (20, 1), (20, 0)], "loop", "Air", "Air", "fall", (), ()),
        "Land": ("f6f6f6f6f6f6", [(20, 0), (10, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)], "once", "Air", "Stand",
                 "jump", (), (), "cancel_anywhere"),
    }
    bindings = {}
    for clip, (job_id, poses, playback, entry, exit_, mode, supports, linked, *interrupt) in specs.items():
        job = make_job(jobs, job_id, poses, profile, playback, entry, exit_, mode, supports, linked, *interrupt)
        game.build_export(job, GameExport(clip_name=clip, deliver=False, export_phases=False))
        bindings[clip] = job_id
    hubs = []
    for hub in profile.hubs:  # hub artwork from the fixture clips, so the graph has nodes with artwork
        source = {"Stand": "a1a1a1a1a1a1", "Air": "e5e5e5e5e5e5"}.get(hub.group or hub.name, "b2b2b2b2b2b2")
        hubs.append(hub.model_copy(update={"job_id": source, "source_id": "frame_000"}))
    profile = CharacterProfile.model_validate(game.save_profile(data, profile.model_copy(update={"hubs": hubs})))
    return data, jobs, profile, template, bindings


def main(destination: str) -> dict:
    with tempfile.TemporaryDirectory() as temp:
        data, jobs, profile, template, bindings = build_fixture(Path(temp))
        return write_bundle(data, jobs, profile, template, Path(destination), bindings, allow_draft=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(main(sys.argv[1]))
