"""Kimodo as a motion source for H3 renders.

tools/motionbricks/kimodo_service.py generates the motion from a text prompt in the Kimodo
environment, with its text encoder on the CPU so the GPU part stays under 3 GB. The motion
service (tools/motionbricks/motion_service.py) then runs on the CPU in MotionBricks' own uv
environment, so it never touches the app environment, ComfyUI's VRAM or GENERATION_LOCK: it
rescales the motion to the character, projects it and writes an OpenPose-style keypoint control
video. H3 renders against that video through the Fun ControlNet-Union
(minimax_workflow.build_h3_control_workflow). The prompt's timeline comes from the motion,
because H3 fills the time it is given.
See docs/kimodo.md.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / "tools" / "motionbricks" / "motion_service.py"
KIMODO_SERVICE = ROOT / "tools" / "motionbricks" / "kimodo_service.py"
MOTIONBRICKS_PROJECT = Path(os.environ.get("SPRITE_STUDIO_MOTIONBRICKS", ROOT.parent / "MotionBricks"))
KIMODO_PROJECT = Path(os.environ.get("SPRITE_STUDIO_KIMODO", ROOT.parent / "Kimodo"))
KIMODO_PYTHON = KIMODO_PROJECT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
KIMODO_TEXT_DEVICE = os.environ.get("SPRITE_STUDIO_KIMODO_TEXT_DEVICE", "cpu")
KIMODO_MAX_FRAMES = 241  # Kimodo generates at most 10 s per prompt; 241 frames at 24 FPS is 10 s (17n + 5)
KIMODO_PROMPT_LIMIT = 300
SERVICE_PACKAGES = ("opencv-python-headless",)
BODY_FRACTION_KEYS = ("hip", "shoulder", "eye", "arm", "head_length")


def motion_service_available() -> str | None:
    """Why the motion service cannot run here, or None."""
    if shutil.which("uv") is None:
        return "uv is not on PATH"
    if not (MOTIONBRICKS_PROJECT / "pyproject.toml").is_file():
        return f"no MotionBricks checkout at {MOTIONBRICKS_PROJECT} (set SPRITE_STUDIO_MOTIONBRICKS)"
    return None


def kimodo_available() -> str | None:
    """Why the Kimodo motion source cannot run here, or None. Stage two needs MotionBricks too."""
    if not KIMODO_PYTHON.is_file():
        return f"no Kimodo environment at {KIMODO_PROJECT} (set SPRITE_STUDIO_KIMODO)"
    return motion_service_available()


def kimodo_recipe(prompt: str, character_height_m: float, body_fractions: dict | None = None,
                  frames: int = 124, seed: int = 1) -> dict:
    prompt = " ".join(prompt.split())
    if not prompt:
        raise ValueError("Describe the motion for Kimodo, for example \"A person does a forward roll.\"")
    if len(prompt) > KIMODO_PROMPT_LIMIT:
        raise ValueError(f"Keep the Kimodo motion prompt under {KIMODO_PROMPT_LIMIT} characters; one or two actions work best.")
    if frames > KIMODO_MAX_FRAMES:
        raise ValueError(f"Kimodo generates at most 10 seconds; use {KIMODO_MAX_FRAMES} frames or fewer.")
    if not 0.3 <= character_height_m <= 3.0:
        raise ValueError("Character height must be between 0.3 and 3 metres.")
    if body_fractions is not None:
        missing = [k for k in BODY_FRACTION_KEYS if k not in body_fractions]
        if missing:
            raise ValueError("Body fractions need " + ", ".join(missing) + ".")
        body_fractions = {k: float(body_fractions[k]) for k in BODY_FRACTION_KEYS}
    return {"source": "kimodo", "prompt": prompt, "seed": int(seed), "character_height_m": float(character_height_m),
            "body_fractions": body_fractions, "frames": int(frames)}


def _run(command: list[str], timeout: float, env: dict, label: str) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"The {label} was stopped after {timeout/60:.0f} minutes. The first motion downloads about 17.5 GB; "
                           "docs/kimodo.md says how to do that beforehand.") from exc
    if result.returncode != 0:
        tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-6:])
        raise RuntimeError(f"The {label} failed (exit {result.returncode}): {tail}")


def generate_motion_guide(recipe: dict, out_dir: Path, timeout: float = 600.0) -> dict:
    """Generate a Kimodo recipe's motion, then run the motion service on the CPU; returns motion.json.
    out_dir gets control.mp4 and the motion."""
    if reason := kimodo_available():
        raise RuntimeError(f"The Kimodo motion source is unavailable: {reason}.")
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = out_dir / "recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    _run([str(KIMODO_PYTHON), str(KIMODO_SERVICE), str(recipe_path), str(out_dir)], timeout,
         os.environ | {"TEXT_ENCODER_DEVICE": KIMODO_TEXT_DEVICE}, "Kimodo motion service")
    command = ["uv", "run", "--project", str(MOTIONBRICKS_PROJECT)]
    for package in SERVICE_PACKAGES:
        command += ["--with", package]
    command += ["python", str(SERVICE), str(recipe_path), str(out_dir)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                env=os.environ | {"CUDA_VISIBLE_DEVICES": "-1"})
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"The motion service was stopped after {timeout/60:.0f} minutes. Run 'uv sync' in the MotionBricks folder first "
                           "(see docs/kimodo.md).") from exc
    motion_path = out_dir / "motion.json"
    if result.returncode != 0 or not motion_path.is_file():
        tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-6:])
        raise RuntimeError(f"The motion service failed (exit {result.returncode}): {tail}")
    return json.loads(motion_path.read_text(encoding="utf-8"))


def kimodo_action(prompt: str) -> str:
    """Kimodo's prompt ("A person does a forward roll.") as an H3 clause ("does a forward roll")."""
    text = prompt.strip().rstrip(".")
    text = re.sub(r"^(an?|the)\s+(\w+\s+)?(person|man|woman|character|figure)\s+", "", text, flags=re.IGNORECASE)
    return text[:1].lower() + text[1:]


def motion_timeline(motion: dict) -> str:
    """The prompt's timeline for a generated motion. Positive wording only: H3 has no negative prompt."""
    end = f"{motion['frames'] / motion['fps']:.1f}s"
    return (f"From 0.0s to {end}, the character {kimodo_action(motion['recipe']['prompt'])}, following the pose "
            f"guide frame for frame, and holds the final pose until the very last frame.")


def motion_source_record(motion: dict, out_dir: Path, job_dir: Path) -> dict:
    """The motion_source block for generation.json."""
    return {
        "kind": "kimodo",
        "prompt": motion["recipe"]["prompt"],
        "seed": motion["recipe"]["seed"],
        "recipe": motion["recipe"],
        "events": motion["events"],
        "proportion_rescale": motion["proportions"] is not None,
        "guide_style": "openpose_keypoints",
        "control_video_url": (out_dir / "control.mp4").relative_to(job_dir).as_posix(),
        "motion_file_url": (out_dir / "motion.json").relative_to(job_dir).as_posix(),
        "generation": motion.get("generation"),
        "provenance": motion["provenance"],
    }
