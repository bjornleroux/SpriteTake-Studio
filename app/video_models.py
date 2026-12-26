from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .subjects import is_body, noun, words


H3_RENDER_SIZE = 768
H3_PROMPT_LENGTHS = (124, 192)
H3_FPS = 24.0
H3_MIN_FRAMES = 124
H3_MAX_FRAMES = 362

PROVIDER_REGISTRY = {
    "minimax_h3": {
        "label": "MiniMax H3",
        "version": "H3",
        "capabilities": {"prompt": True, "guided": True, "pose_control": False, "motion_reference": True},
        "model_keys": ("h3_ref_transformer", "h3_text_encoder", "h3_video_vae", "h3_audio_vae", "h3_ref_lora"),
        "first_frame_model_keys": ("h3_i2v_transformer", "h3_text_encoder", "h3_video_vae", "h3_i2v_lora"),
        "conditioning_modes": ("reference", "first_frame", "first_last"),
        "frame_rule": "17n+5",
        "length_options": H3_PROMPT_LENGTHS,
        "resolutions": (768,),
        "prompt_compiler": "h3_full_reference_or_i2v",
        "workflow_builder": "build_h3_reference_workflow/build_h3_first_frame_workflow",
        "guided_workflow_builder": "build_h3_reference_workflow",
        "progress_profile": "h3_four_step",
    },
}


def model_label(video_model: str, stored: str | None = None) -> str:
    """Display name of a job's stored video_model: jobs rendered before LTX was removed still say
    ltx23, and a job keeps the name of a pack the user has since removed."""
    if video_model == "ltx23":
        return "LTX 2.3"
    from . import packs
    return packs.label(video_model) or stored or video_model


def validate_video_frames(frames: int, guided: bool = False) -> int:
    frames = int(frames)
    if guided:
        if frames < H3_MIN_FRAMES or frames > H3_MAX_FRAMES or (frames - 5) % 17:
            raise ValueError("MiniMax H3 guided frames must be 124–362 and follow 17n + 5.")
    elif frames not in H3_PROMPT_LENGTHS:
        raise ValueError("MiniMax H3 Prompt Animation supports 124 or 192 frames.")
    return frames


def h3_grid_frames(frame_count_at_24fps: float) -> int:
    n = round((float(frame_count_at_24fps) - 5) / 17)
    return max(H3_MIN_FRAMES, min(H3_MAX_FRAMES, 17 * n + 5))


def _action_phases(action: str, duration: float, ending_behavior: str, kind: str = "character", name: str = "", lands: bool = False) -> str:
    """lands: a last picture says how it ends, so a thing's action runs up to it."""
    it, action = f"the {noun(kind, name)}", action.strip().rstrip(".")
    t1 = duration * 0.18
    t2 = duration * 0.72
    last = f"From {t2:.1f}s to {duration:.1f}s, "
    if ending_behavior == "vanish":  # H3 draws what a prompt names, so the empty end is named as the picture it is
        t3 = duration * 0.9
        last = f"From {t2:.1f}s to {t3:.1f}s, "
        gone = ("what remains spreads, thins and fades from its edges inward. "
                f"From {t3:.1f}s to {duration:.1f}s, the picture is only the plain, flat backdrop, evenly coloured from edge to edge.")
    if is_body(kind):
        ending = {
            "loop": "the cycle continues at the same cadence and returns exactly to the opening pose for a clean loop.",
            "return": f"{it} recovers naturally and returns to the original stance.",
            "hold": f"{it} completes the action once and holds the final readable pose.",
        }.get(ending_behavior) or gone
        loop = " repeats the motion continuously" if ending_behavior == "loop" else " performs the motion once"
        return (
            f"From 0.0s to {t1:.1f}s, {it} anticipates the action while keeping the full body visible. "
            f"From {t1:.1f}s to {t2:.1f}s, {it}{loop}: {action}. "
            + last + ending
        )
    # A thing takes no run-up. Left to itself H3 let a grenade lie still for half the clip.
    if ending_behavior == "loop":
        return (f"From 0.0s to {t2:.1f}s, already in motion in the first frame, {it} repeats this continuously: {action}. {last}"
                "the cycle continues at the same rhythm and returns exactly to the opening picture for a clean loop.")
    ending = {"return": f"{it} comes back smoothly to the position, angle and shape it started with.",
              "hold": f"{it} has done this once and stays as it ended up."}.get(ending_behavior) or gone
    t1 = duration * 0.05
    if lands:
        t2, last, ending = duration, "", ""
    return (f"At 0.0s {it} is exactly as in <Picture 1>, and the action begins at once. "
            f"From {t1:.1f}s to {t2:.1f}s, this happens once: {action}. {last}{ending}").rstrip()


def _described_timeline(action: str, timeline: str) -> str:
    action = action.strip().rstrip(".")
    return (f"{action}. " if action else "") + timeline.strip()


H3_BACKDROP = "one plain, flat, evenly lit neutral-gray (#808080) backdrop that fills the whole frame from edge to edge"
H3_CONSTANTS = ("The camera, scale, lighting, backdrop, ground line and character design stay identical in every frame, "
                "and the whole body stays inside the frame.")


def _constants(kind: str, name: str, ending_behavior: str) -> str:
    """What stays the same in every frame. Fire, engines and glints make light of their own, so only a
    body's lighting is said to stay the same, and a crate that breaks loses its shape."""
    if kind == "character" and not name and ending_behavior != "vanish":
        return H3_CONSTANTS
    what = noun(kind, name)
    if kind == "effect" or ending_behavior == "vanish":
        return ("The camera, scale and framing stay identical in every frame. The backdrop keeps its one flat colour and the same even "
                "brightness from the first frame to the last. The whole action, out to its furthest edge, stays around the centre of the "
                "frame, and a broad band of plain backdrop stays visible above it, below it and on both sides the whole time.")
    if is_body(kind):
        return (f"The camera, scale, lighting, backdrop, ground line and {what} design stay identical in every frame, "
                "and the whole body stays inside the frame.")
    if ending_behavior == "hold":
        return (f"The camera, scale and backdrop stay identical in every frame, the {what} keeps its colours, material and "
                "art style, and all of it stays inside the frame.")
    return (f"The camera, scale, backdrop and {what} design stay identical in every frame, "
            f"and the whole {what} stays inside the frame.")


# What makes the picture recognisable: for its definition, for what a render keeps, and for a first frame.
LOOKS = {
    "character": ("identity, face or helmet, body proportions, clothing, accessories, colours",
                  "identity, costume, proportions, palette and art style", "identity, proportions, outfit and colours"),
    "creature": ("identity, body shape, proportions, markings, colours",
                 "identity, body shape, proportions, markings, palette and art style", "identity, body shape, proportions, markings and colours"),
    "thing": ("shape, parts, proportions, markings, colours",
              "shape, parts, proportions, palette and art style", "shape, parts, proportions and colours"),
}


H3_SILENT = "\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A"


def h3_backdrop(background_hex: str | None = None) -> str:
    """Prompt wording for the backdrop; must match the colour of the prepared reference canvas."""
    if not background_hex or background_hex.lstrip("#").lower() == "808080":
        return H3_BACKDROP
    from .game_workflow import background_phrase
    return background_phrase(background_hex)


def h3_reference_prompt(action: str, ending_behavior: str, video_frames: int, guided: bool = False,
                        backdrop: str = H3_BACKDROP, timeline: str | None = None, kind: str = "character", name: str = "") -> str:
    """Ref2VA layout from MiniMax's h3-prompt-writing guide. Positive wording only: H3
    conditions on what a prompt names and has no negative prompt. timeline replaces the
    generic anticipate/act/end phases when the motion's own timing is known (a control video
    from a motion source); the action text then describes the motion ahead of it."""
    duration = video_frames / H3_FPS
    body = is_body(kind)
    exact, kept, _ = LOOKS.get(kind, LOOKS["thing"])
    # MiniMax's guide has four words for this and none means "destroyed": what happens to the subject belongs in the shot.
    retention = ("partially_preserved - palette, outlines and art style; its shape and size change with the action." if kind == "effect" else
                 "fully_preserved - palette, material, outlines and art style." if not body and ending_behavior == "hold" else  # it may open or break
                 f"fully_preserved - {kept}{', for as long as it is whole' if ending_behavior == 'vanish' else ''}.")
    light = "" if kind == "effect" or ending_behavior == "vanish" else ", with even, flat lighting"
    progress = "pose progression" if body else "progression"
    motion = (f"\n<Subject 2> is the {'full-body ' if body else ''}motion in <Video 1>: its action, cadence and broad {progress}." if guided else "")
    motion_retention = (f"\n<Subject 2> (appears in [Shot 1]): attribute_transfer - the motion, cadence and {progress} "
                        "transfer to <Subject 1>; appearance, camera, framing and backdrop come from <Subject 1> and the "
                        "shot description." if guided else "")
    performs = "performs <Subject 2>" if guided else "performs the action"
    return (
        "subject_definitions:\n"
        f"<Subject 1> is the complete {noun(kind, name)} in <Picture 1>, with its exact {exact}, outlines, texture and original "
        f"art style.{motion}\n\n"
        "summary:\n"
        f"[reference generation] One {duration:.2f}-second, 24 FPS single-shot sprite animation of <Subject 1>, "
        f"fully visible in front of {backdrop}, {'who' if body else 'which'} {performs}.\n\n"
        "retention_analysis:\n"
        f"<Subject 1> (appears in [Shot 1]): {retention}"
        f"{motion_retention}\n\n"
        "detailed_description:\n"
        f"The target video is a game sprite animation in the art style of <Picture 1>{light}.\n"
        f"[Shot 1] A static orthographic shot frames the {'entire body' if body else 'whole'} of <Subject 1> at constant scale, centred in a square "
        f"frame, in front of {backdrop}. The camera holds a static shot for the whole video. "
        + (_described_timeline(action, timeline) if timeline else _action_phases(action, duration, ending_behavior, kind, name))
        + " " + _constants(kind, name, ending_behavior) + H3_SILENT
    )


def h3_first_frame_prompt(action: str, ending_behavior: str, video_frames: int, last_frame: bool = False,
                          backdrop: str = H3_BACKDROP, kind: str = "character", name: str = "") -> str:
    """I2VA (or FL2VA with last_frame) layout from MiniMax's h3-prompt-writing guide."""
    duration = video_frames / H3_FPS
    alignment = (f"How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second "
                 f"mark of the target video; Picture 2 (from Shot 1) aligns with the {duration:.2f}-second mark of the target video."
                 if last_frame else
                 "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.")
    it, body, same = noun(kind, name), is_body(kind), LOOKS.get(kind, LOOKS["thing"])[2]
    landing = (f" Over the final second the {it} moves continuously into the {'pose' if body else 'shape'}, position and composition established by "
               "Picture 2 and settles there at the end of the shot." if last_frame else "")
    return (
        f"{alignment}\n\n"
        f"integrated_multimodal_description: [Shot 1] Game sprite animation in the art style of Picture 1. The {it} "
        f"begins in the position, framing, scale{', facing direction and ground line' if body else ' and direction'} established by Picture 1, with the same "
        f"{same}, in front of {backdrop}. A static orthographic shot holds for the whole "
        f"{duration:.2f}-second video. " + _action_phases(action, duration, ending_behavior, kind, name, last_frame) + landing + " "
        + _constants(kind, name, ending_behavior) + H3_SILENT
    )


def plain_prompt(action: str, ending_behavior: str, guided: bool = False, last_frame: bool = False,
                 backdrop: str = H3_BACKDROP, kind: str = "character", name: str = "") -> str:
    """Prompt for the user's own video models: ordinary sentences, positive wording only."""
    it, body = noun(kind, name), is_body(kind)
    pose = "pose" if body else "position"
    ending = {"loop": f"The motion repeats at a steady rhythm and ends in the same {pose} it started in.",
              "return": f"The {it} finishes by returning to the starting {pose}.",
              "hold": f"The {it} does this once and holds the final pose." if body else f"The {it} does this once and stays as it ended up.",
              "vanish": "It fades away, and the last moments show only the plain, flat backdrop."}[ending_behavior]
    if last_frame:
        ending = f"The motion ends in the {pose} of the last image."
    said = words(kind, name)
    light = "" if kind == "effect" or ending_behavior == "vanish" else " and the lighting is even"
    changes = kind == "effect" or ending_behavior == "vanish" or (not body and ending_behavior == "hold")
    look = (f" A 2D game sprite animation that starts from the {it} in the picture and keeps its colours and art style. Everything stays inside the frame in front of {backdrop}." if changes else
            f" A 2D game sprite animation with the same {it} {said['looks']} and art style throughout. {said['whole'].capitalize()} "
            f"stays in view at one constant size in front of {backdrop}.")
    return (f"{action.rstrip('.')}. " + (f"The {it} follows the motion of the reference video. " if guided else "") + ending
            + look + f" The camera is completely still{light}.")


def compile_prompt(
    action: str,
    ending_behavior: str,
    enhance_prompt: bool,
    conditioning_mode: str = "reference",
    video_frames: int = 124,
    guided: bool = False,
    background_hex: str | None = None,
    timeline: str | None = None,
    style: str = "h3",
    kind: str = "character",
    name: str = "",
) -> str:
    """kind, name: what the picture shows (app.subjects)."""
    action = action.strip()
    if not enhance_prompt:
        return action
    backdrop = h3_backdrop(background_hex)
    if style == "plain":
        return plain_prompt(action, ending_behavior, guided, conditioning_mode == "first_last", backdrop, kind, name)
    if guided or conditioning_mode == "reference":
        return h3_reference_prompt(action, ending_behavior, video_frames, guided=guided, backdrop=backdrop,
                                   timeline=timeline, kind=kind, name=name)
    if conditioning_mode == "first_last":
        if ending_behavior != "hold":
            raise ValueError("Distinct first/last frames require a hold ending.")
        return h3_first_frame_prompt(action, "hold", video_frames, last_frame=True, backdrop=backdrop, kind=kind, name=name)
    if conditioning_mode == "first_frame":
        return h3_first_frame_prompt(action, ending_behavior, video_frames, backdrop=backdrop, kind=kind, name=name)
    raise ValueError("Unknown MiniMax H3 conditioning mode.")


def _read_driving_clip(source: Path) -> tuple[list[np.ndarray], float, float]:
    """Every frame, the clip's rate and its duration in seconds."""
    capture = cv2.VideoCapture(str(source))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 24.0)
    source_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise ValueError("The driving clip contains no readable frames.")
    return frames, source_fps, source_count / source_fps if source_count > 0 and source_fps > 0 else len(frames) / source_fps


def _write_letterboxed(frames: list[np.ndarray], target: Path, fps: float, size: int) -> None:
    """Write frames on a square grey canvas without cropping."""
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    if not writer.isOpened():
        raise ValueError("Could not create the prepared driving clip.")
    for frame in frames:
        height, width = frame.shape[:2]
        scale = min(size / width, size / height)
        resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_LANCZOS4)
        canvas = np.full((size, size, 3), 128, dtype=np.uint8)
        y = (size - resized.shape[0]) // 2
        x = (size - resized.shape[1]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        writer.write(canvas)
    writer.release()


def prepare_driving_video(source: Path, target: Path, seamless_loop: bool, size: int, fps: float, lengths: list[int]) -> dict:
    """Fit a guide to a model pack: its frame rate, its square size and its shortest length that holds
    the whole clip. A shorter clip loops or holds its last pose; the motion is never sped up."""
    frames, source_fps, duration = _read_driving_clip(source)
    wanted = max(1, round(duration * fps))
    count = min((n for n in lengths if n >= wanted), default=max(lengths))
    if wanted > count * 1.05:
        raise ValueError(f"This clip lasts {duration:.1f} seconds and the chosen model makes at most {count / fps:.1f}. Shorten the clip first.")
    positions = np.linspace(0, len(frames) - 1, min(wanted, count))
    prepared = [frames[round(position)] for position in positions]
    treatment = "resampled"
    if len(prepared) < count:
        treatment = "looped_to_length" if seamless_loop else "held_final_pose_to_length"
        prepared = ([prepared[n % len(prepared)] for n in range(count)] if seamless_loop
                    else prepared + [prepared[-1]] * (count - len(prepared)))
    _write_letterboxed(prepared, target, fps, size)
    return {"source_fps": source_fps, "source_frame_count": len(frames), "source_duration": duration, "effective_fps": fps,
            "effective_frame_count": count, "effective_duration": count / fps, "driving_reference_treatment": treatment,
            "driving_reference_resolution": [size, size]}


def prepare_h3_driving_video(source: Path, target: Path, seamless_loop: bool) -> dict:
    """Resample a guide to 24 FPS and letterbox it to 768² without cropping."""
    frames, source_fps, duration = _read_driving_clip(source)
    if duration > 15.08:
        raise ValueError("MiniMax H3 driving clips must be 15.08 seconds or shorter.")
    source_positions = np.linspace(0, max(0, len(frames) - 1), max(1, round(duration * H3_FPS)))
    resampled = [frames[min(len(frames) - 1, round(position))] for position in source_positions]
    output_count = h3_grid_frames(len(resampled))
    treatment = "resampled"
    if len(resampled) < H3_MIN_FRAMES:
        if seamless_loop:
            treatment = "looped_to_minimum"
            prepared = [resampled[index % len(resampled)] for index in range(output_count)]
        else:
            treatment = "held_final_pose_to_minimum"
            prepared = resampled + [resampled[-1]] * (output_count - len(resampled))
    else:
        treatment = "rounded_to_h3_grid"
        sample_positions = np.linspace(0, len(resampled) - 1, output_count)
        prepared = [resampled[min(len(resampled) - 1, round(position))] for position in sample_positions]
    _write_letterboxed(prepared, target, H3_FPS, 768)
    return {
        "source_fps": source_fps,
        "source_frame_count": len(frames),
        "source_duration": duration,
        "effective_fps": H3_FPS,
        "effective_frame_count": output_count,
        "effective_duration": output_count / H3_FPS,
        "driving_reference_treatment": treatment,
        "driving_reference_resolution": [768, 768],
    }
