"""SpriteTake Studio's Kimodo motion source, stage one: a text prompt in, a SOMA motion out.

Runs in the Kimodo environment (docs/kimodo.md); the app calls it through
app/motion_source.py:

    set TEXT_ENCODER_DEVICE=cpu
    ../Kimodo/.venv/Scripts/python.exe tools/motionbricks/kimodo_service.py RECIPE OUT

The recipe is JSON: source "kimodo", prompt, seed and frames (the H3 length at 24 FPS). Kimodo
generates the motion at 30 Hz for the same duration (at most 10 s). Writes into OUT:
  kimodo_motion.npz  world positions [frames, 30, 3] (metres; x forward, y left, z up; SOMA scale),
                     foot contacts [frames, 4] (left heel, left toe, right heel, right toe), joints, fps
  kimodo.json        prompt, seed, timings and provenance
Stage two is motion_service.py, which rescales, projects and draws the keypoint guide.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kimodo_engine import HZ, JOINTS, MAX_FRAMES, MODEL, PROVENANCE, contacts, from_kimodo, load, soma30  # noqa: E402

H3_FPS = 24
STEPS = 100


def frames30(frames24: int) -> int:
    """30 Hz frames covering the same span as frames24 frames at 24 FPS."""
    return round((frames24 - 1)*HZ/H3_FPS) + 1


def run(recipe: dict, out: Path) -> dict:
    prompt, seed, frames = str(recipe["prompt"]).strip(), int(recipe.get("seed", 1)), int(recipe["frames"])
    count = frames30(frames)
    if not prompt:
        raise ValueError("The Kimodo motion source needs a prompt.")
    if count > MAX_FRAMES:
        raise ValueError(f"Kimodo generates at most {MAX_FRAMES/HZ:.0f} s per prompt; {frames} frames at 24 FPS is longer.")
    import torch
    from kimodo.tools import seed_everything

    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model = load()
    loaded = time.monotonic()
    seed_everything(seed)
    with torch.inference_mode():
        output = model(prompt, count, STEPS, num_samples=1, post_processing=True, return_numpy=True)
    world = from_kimodo(soma30(output)).astype(np.float32)
    feet = contacts(output)[:len(world)]
    np.savez_compressed(out/"kimodo_motion.npz", world=world, contacts=feet, joints=np.array(JOINTS), fps=HZ)
    record = {"prompt": prompt, "seed": seed, "frames_30hz": count, "model": MODEL, "diffusion_steps": STEPS,
              "post_processing": True, "load_seconds": round(loaded - started, 1),
              "generate_seconds": round(time.monotonic() - loaded, 1), "provenance": PROVENANCE}
    (out/"kimodo.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recipe", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    record = run(json.loads(args.recipe.read_text(encoding="utf-8")), args.out)
    print(json.dumps({k: record[k] for k in ("prompt", "seed", "frames_30hz", "load_seconds", "generate_seconds")}))


if __name__ == "__main__":
    main()
