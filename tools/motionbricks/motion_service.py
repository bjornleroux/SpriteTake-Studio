"""SpriteTake Studio's motion service: stage two of the Kimodo motion source.

kimodo_service.py has already written OUT/kimodo_motion.npz; this stage rescales that motion to
the character, projects it and draws the H3 control video. It runs on the CPU in the MotionBricks
environment (docs/kimodo.md); the app calls it through app/motion_source.py:

    set CUDA_VISIBLE_DEVICES=-1
    uv run --project ../MotionBricks --with opencv-python-headless python tools/motionbricks/motion_service.py RECIPE OUT

The recipe is JSON: source "kimodo", prompt, seed, character_height_m, optional body_fractions
(hip, shoulder, eye, arm and head_length as fractions of standing height) and frames (the H3 length, default 124).
Writes into OUT:
  control.mp4        OpenPose-style keypoints at 24 FPS, the Fun ControlNet's control video
  control_sheet.png  debug contact sheet with the ground line and planted feet
  motion.npz         the motion's world positions (metres, Z up), contacts and drawn points
  motion.json        schema sprite-studio-motion-1: kind, events in seconds, projection,
                     proportions, provenance
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soma_guide import (FPS, JOINTS, SOMA_HEIGHT, body_scales, contact_sheet, draw_keypoints, model_parents,  # noqa: E402
                        project, proportions_record, resample, rescale, write_video)

SCHEMA = "sprite-studio-motion-1"


def run_kimodo(recipe, out):
    """Stage two of the Kimodo source: kimodo_service.py already wrote OUT/kimodo_motion.npz."""
    height, frames = float(recipe["character_height_m"]), int(recipe.get("frames", 124))
    data = np.load(out/"kimodo_motion.npz")
    if list(data["joints"]) != list(JOINTS):
        raise ValueError("kimodo_motion.npz joints differ from MotionBricks' SOMA joints.")
    world, contacts = data["world"].astype(np.float64), data["contacts"]
    generated = json.loads((out/"kimodo.json").read_text(encoding="utf-8"))
    fractions = recipe.get("body_fractions")
    proportions = None
    if fractions:
        skeleton, soma_bind, scale, head = body_scales(fractions)
        proportions = proportions_record(fractions, soma_bind, scale, head)
        world = rescale(world, model_parents(skeleton, JOINTS), JOINTS, scale)
    points, _, index, meta = project(world, JOINTS, False, height, SOMA_HEIGHT, world[:, 0, 0], 0)
    points24, contacts24 = resample(points, frames, False), resample(contacts, frames, False)
    drawn = [draw_keypoints(points24[i], index) for i in range(frames)]
    write_video(out/"control.mp4", drawn)
    contact_sheet(out/"control_sheet.png", drawn, points24, index, contacts24, meta["ground_y"])
    np.savez_compressed(out/"motion.npz", world=world.astype(np.float32), contacts=contacts,
                        points=points24.astype(np.float32), joints=np.array(list(index)), fps=FPS)
    airborne = contacts24.max(axis=1) < 0.5
    record = {"schema": SCHEMA, "recipe": recipe, "source": "kimodo", "clip": None, "kind": "generated", "fps": FPS,
              "frames": frames, "cycle_frames": None,
              "events": {"duration_seconds": round(frames/FPS, 2), "airborne_seconds": round(float(airborne.sum())/FPS, 2)},
              "source_window_30hz": [0, len(world)], "projection": meta, "proportions": proportions,
              "generation": {k: generated[k] for k in ("model", "diffusion_steps", "load_seconds", "generate_seconds")},
              "provenance": generated["provenance"] | {"prompt": generated["prompt"], "seed": generated["seed"],
                                                       "character_height_m": height, "soma_height_m": SOMA_HEIGHT}}
    (out/"motion.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def run(recipe, out):
    if recipe.get("source") != "kimodo":
        raise ValueError("The motion service draws Kimodo motions: the recipe needs source \"kimodo\".")
    return run_kimodo(recipe, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    record = run(json.loads(args.recipe.read_text(encoding="utf-8")), args.out)
    print(json.dumps({k: record[k] for k in ("source", "clip", "kind", "frames", "cycle_frames", "events")}))


if __name__ == "__main__":
    main()
