"""Calibrated processing and game delivery. Never infers observed facts from targets."""
from __future__ import annotations
import hashlib
import json
import math
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .atlas import canonical_rgba, pack_frames
from .game_models import CharacterProfile, Workflow, GameExport, Point
from .subjects import cut, cut_of, is_body, noun

LOCK = threading.RLock()
COORDINATES = {"origin": "top_left", "x": "right", "y": "down", "landmarks": "pixel_edges",
               "units": "export_pixels", "output_indices": "zero_based", "transforms": "translation_only"}


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def save_profile(data: Path, profile: CharacterProfile) -> dict:
    with LOCK:
        root = data / "character_profiles" / profile.profile_id
        revisions = [int(p.stem) for p in root.glob("*.json") if p.stem.isdigit()]
        profile = profile.model_copy(update={"revision": max(revisions, default=0)+1})
        write_json(root / f"{profile.revision}.json", profile.model_dump())
        return profile.model_dump()


def get_profile(data: Path, profile_id: str, revision: int | None = None) -> CharacterProfile:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", profile_id):
        raise ValueError("Invalid profile ID.")
    root = data / "character_profiles" / profile_id
    revisions = [int(p.stem) for p in root.glob("*.json") if p.stem.isdigit()]
    if revision is not None and revision < 1:
        raise ValueError("Profile revision must be 1 or greater.")
    if revisions:
        target = root / f"{max(revisions) if revision is None else revision}.json"
        if target.is_file():
            return CharacterProfile.model_validate(read_json(target))
    raise ValueError(f"Profile {profile_id} revision {revision or 'latest'} does not exist. Create it first (save_character_profile).")


def profiles(data: Path) -> list[dict]:
    ids = {p.name for p in (data / "character_profiles").glob("*") if p.is_dir() and any(p.glob("*.json"))}
    return [get_profile(data, name).model_dump() for name in sorted(ids)]


TEMPLATES = Path(__file__).resolve().parents[1] / "config" / "profile-templates"


def profile_templates() -> list[dict]:
    """Reusable, character-free starting points (hubs, edges, tolerances)."""
    result = []
    for path in sorted(TEMPLATES.glob("*.json")):
        try:
            result.append({"template_id": path.stem} | json.loads(path.read_text(encoding="utf-8")))
        except ValueError:
            continue
    return result


def save_workflow(job: Path, settings: Workflow, profile: CharacterProfile):
    with LOCK:
        previous = read_json(job / "game_workflow.json")
        if previous is None and profile.render_to_export_scale is not None and "scale" not in settings.calibration.model_fields_set:
            settings = settings.model_copy(deep=True)
            settings.calibration.scale = profile.render_to_export_scale
            settings.calibration.provenance = f"Inherited measured profile render-to-export scale, revision {profile.revision}; output standing pose not yet observed."
        payload = settings.model_dump()
        payload["profile_revision"] = profile.revision
        if previous and previous != payload:
            # Reviews describe the old pixels/timeline; never carry them silently.
            payload["reviews"] = {k: {"status": "unchecked", "reason": "Workflow changed; review again.", "evidence": ""}
                                  for k in payload["reviews"]}
        write_json(job / "profile_snapshot.json", profile.model_dump())
        write_json(job / "game_workflow.json", payload)


def load_workflow(job: Path):
    settings = read_json(job / "game_workflow.json")
    if not settings:
        raise ValueError("This is a legacy job. Convert it explicitly before using game delivery.")
    return Workflow.model_validate(settings), CharacterProfile.model_validate(read_json(job / "profile_snapshot.json"))


def native_master(job: Path, image: Image.Image) -> Image.Image:
    """Optional master padding preserves the render coordinate system and detail."""
    image = canonical_rgba(image)
    if not (job / "game_workflow.json").is_file():
        return image
    settings, _ = load_workflow(job)
    width, height = settings.master_width or image.width, settings.master_height or image.height
    if width < image.width or height < image.height:
        raise ValueError("Requested masters are smaller than native frames. Preserve native detail and use an explicit export scale instead.")
    if width*height > 64_000_000:
        raise ValueError("Requested master exceeds 64 million pixels.")
    if image.size != (width, height):
        canvas = Image.new("RGBA", (width, height))
        canvas.paste(image, (0, 0))
        return canvas
    return image


from .pipeline import NATIVE_FRAME_BUDGET  # noqa: E402  every rendered frame of a clip is kept
SHIPPABLE_SPEED_TOLERANCE = .20  # speed differences a player does not notice at normal playback


def speed_tolerance(profile: CharacterProfile) -> float:
    """Relative tolerance for speed comparisons under the profile's quality standard."""
    if profile.quality_standard == "shippable":
        return max(profile.speed_tolerance, SHIPPABLE_SPEED_TOLERANCE)
    return profile.speed_tolerance


KEY_COLOUR_NAMES = {"00ff00": "bright green", "00b140": "chroma green", "0000ff": "bright blue", "ff00ff": "magenta", "808080": "neutral grey"}


def background_phrase(background_hex: str | None) -> str:
    """Prompt wording for the generation background; must match the prepared images.
    Positive wording only: H3 conditions on what a prompt names, so "no gradient" names a gradient."""
    value = (background_hex or "#808080").lstrip("#").lower()
    name = KEY_COLOUR_NAMES.get(value, "flat")
    return f"one plain, flat, evenly lit {name} (#{value}) backdrop that fills the whole frame from edge to edge"


def _pose_words(hub: str | None) -> str:
    if not hub:
        return "its declared pose"
    return "the " + re.sub(r"(?<=[a-z0-9])(?=[A-Z])|[_-]+", " ", hub).strip().lower() + " pose"


H3_MOTION = {
    "idle": "The character stays on the same spot and shifts weight naturally.",
    # Wording from github.com/aldegad/sprite-gen (Apache License 2.0): "as if on" a treadmill (said as a place, one gets drawn),
    # naming no limbs or steps (spelled-out steps make stiff marching).
    "in_place_gait": "The character moves naturally in place, as if on a treadmill, without moving across the screen.",
    "foot_pivot_turn": "The character turns on the spot by pivoting on the feet and transferring weight, with the body upright.",
    "jump": "The character crouches, takes off, travels through the air and lands with readable foot contacts.",
    "travelling_interaction": "The character travels across the frame and keeps hands and feet on the surfaces they touch.",
    "fall": "The character takes off, falls through an airborne pose and lands into a recovery.",
}


H3_ACTION_MOTION = ("The character performs the whole action freely and fully, with the room in the frame to move: real "
                    "weight, momentum and contact with the ground, at a natural pace.")
VANISHED = "The last frames show only the plain, flat backdrop, evenly coloured from edge to edge."


def _motion_words(mode: str, action_clip: bool, kind: str, name: str) -> str:
    """How a body moves, said with its own name. Anything else has no feet, stride or ground, so only its room is named."""
    it = f"The {noun(kind, name)}"
    if not is_body(kind):
        return f"{it} has the room in the frame to move and does all of it, at a natural pace."
    return (H3_ACTION_MOTION if action_clip else H3_MOTION[mode]).replace("The character", it)


def h3_transition_prompt(action: str, settings: Workflow, style: str, background_hex: str | None, video_frames: int,
                         mode: str, head_frames: int = 0, tail_frames: int = 0, action_clip: bool = False,
                         kind: str = "character", name: str = "") -> str:
    """MiniMax H3 prompt for a transition between two poses, in the layout H3 was trained on
    (MiniMax h3-prompt-writing): alignment line, timed single shot, sound fields.

    mode: "first_last" (FL2VA: endpoint artworks are the first and last frames),
    "anchored_i2v" / "anchored_reference" (outgoing and incoming clips pinned at both ends),
    "loops_reference" (endpoint artworks as identity references, a loop-built clip as motion reference).
    Reference modes expect <Picture 1> entry artwork, <Picture 2> exit artwork, <Picture 3> a flat backdrop plate."""
    c = settings.controls
    if c.raw_prompt:
        return action
    # Gait changes keep the in-place gait wording; actions describe themselves.
    motion = _motion_words(c.motion_mode, action_clip, kind, name)
    it, body = noun(kind, name), is_body(kind)
    traits = {"character": "identity, outfit, proportions", "creature": "identity, markings, proportions"}.get(kind, "material")  # a chest may open
    framed, pose = ("full body", "pose") if body else ("whole", "shape")
    total = video_frames/24
    head, tail = head_frames/24, total-tail_frames/24
    entry, exit_ = _pose_words(c.entry_hub), _pose_words(c.exit_hub)
    if not body:  # it may be seen from above, facing nowhere
        entry, exit_ = entry if c.entry_hub else "its opening state", exit_ if c.exit_hub else "its closing state"
    shot = "static side-view shot" if body else "static shot"
    backdrop = background_phrase(background_hex)
    facing = c.facing if (c.end_facing or c.facing) == c.facing else f"{c.facing}, turning to face {c.end_facing}"
    action = action.strip().rstrip(".")
    def camera(subject=f"the {it}", where=backdrop):
        return (f"A {shot} frames the {framed} of {subject} at constant scale, centred, {f'facing {facing}, ' if body else ''}"
                f"in front of {where}. The camera holds a static shot for the whole video.")
    keep = (f"The {it}'s {traits}, colours and art style stay identical throughout, and the backdrop "
            "stays the same single flat colour from edge to edge in every frame.")
    sound = "\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A"
    if mode == "first_last":
        return (f"How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark "
                f"of the target video; Picture 2 (from Shot 1) aligns with the {total:.2f}-second mark of the target video.\n\n"
                f"integrated_multimodal_description: [Shot 1] {style}, game sprite animation. {camera()} The {it} begins in "
                f"the position and framing established by Picture 1, in {entry}. {action}. {motion} The "
                f"movement changes continuously, and over the final second the {it} settles into the {pose}, position and "
                f"composition established by Picture 2, {exit_}, at the end of the shot. {keep}{sound}")
    if mode in ("anchored_i2v", "anchored_reference"):
        timeline = (f"From 0.00 to {head:.2f} seconds the video is the supplied opening guide clip: the {it} moves through "
                    f"its motion and reaches {entry}. From {head:.2f} to {tail:.2f} seconds {action.lower()}: the {it} "
                    f"carries the opening motion forward at the same speed, rhythm and direction and changes smoothly into the "
                    f"closing motion. {motion} At {tail:.2f} seconds the {it} is in {exit_} and its {pose}, "
                    f"timing and position meet the first frame of the supplied closing guide clip, which plays to the end at "
                    f"{total:.2f} seconds.")
        alignment = (f"How the guide clips align with the target video — the opening guide clip fills 0.00 to {head:.2f} seconds "
                     f"of the target video; the closing guide clip fills {tail:.2f} to {total:.2f} seconds of the target video.")
        if mode == "anchored_i2v":
            return (f"{alignment}\n\nintegrated_multimodal_description: [Shot 1] {style}, game sprite animation. {camera()} "
                    f"{timeline} {keep}{sound}")
        return (f"{alignment}\n\nsubject_definitions:\n"
                f"<Subject 1> is the {it} in <Picture 1> and <Picture 2>, drawn in {style}; <Picture 1> shows {entry} "
                f"and <Picture 2> shows {exit_}.\n<Subject 2> is the empty environment in <Picture 3>: {backdrop}.\n\n"
                f"summary:\n[video continuation + reference generation] One {total:.2f}-second {shot} of "
                f"<Subject 1> in front of <Subject 2>, bridging the opening and closing guide clips.\n\n"
                f"retention_analysis:\n<Subject 1> (appears in [Shot 1]): fully_preserved - {traits}, "
                f"colours and art style.\n<Subject 2> (appears in [Shot 1]): fully_preserved - the flat backdrop fills the "
                f"frame in every frame.\n\ndetailed_description:\nThe target video is a {style} game sprite animation with "
                f"even, flat lighting.\n[Shot 1] {camera('<Subject 1>', '<Subject 2>, ' + backdrop)} "
                f"{timeline} {keep}{sound}")
    if mode == "loops_reference":
        return ("subject_definitions:\n"
                f"<Subject 1> is the {it} in <Picture 1> and <Picture 2>, drawn in {style}; <Picture 1> shows {entry} "
                f"and <Picture 2> shows {exit_}.\n<Subject 2> is the empty environment in <Picture 3>: {backdrop}.\n"
                f"<Subject 3> is the {'full-body ' if body else ''}motion in <Video 1>: {action.lower()}.\n\n"
                f"summary:\n[reference generation] One {total:.2f}-second {shot} of <Subject 1> in front of "
                f"<Subject 2>, performing <Subject 3>.\n\n"
                f"retention_analysis:\n<Subject 1> (appears in [Shot 1]): fully_preserved - {traits}, "
                f"colours and art style come from <Picture 1> and <Picture 2>.\n<Subject 2> (appears in [Shot 1]): "
                f"fully_preserved - the flat backdrop fills the frame in every frame.\n<Subject 3> (appears in [Shot 1]): "
                f"attribute_transfer - the motion, {'stride ' if body else ''}timing, rhythm and the change between the two movements transfer "
                f"to <Subject 1>; the {it} and backdrop come from <Subject 1> and <Subject 2>.\n\n"
                f"detailed_description:\nThe target video is a {style} game sprite animation with even, flat lighting.\n"
                f"[Shot 1] {camera('<Subject 1>', '<Subject 2>, ' + backdrop)} "
                f"<Subject 1> starts in {entry} and performs <Subject 3> with its timing: {action.lower()}. "
                f"{motion} By the end of the shot <Subject 1> reaches {exit_} in the rhythm of the closing movement. {keep}{sound}")
    raise ValueError(f"Unknown H3 transition prompt mode {mode}.")


def structured_prompt(action: str, settings: Workflow, style: str, ending: str, background_hex: str | None = None,
                      kind: str = "character", name: str = "") -> str:
    c = settings.controls
    if c.raw_prompt:
        return action
    it, see_through = noun(kind, name), cut(kind, ending == "vanish")[1]
    modes = {
        "idle": "Stay in place with natural weight transfer and a stable root.",
        "in_place_gait": "Move naturally in place, as if on a treadmill, without moving across the screen.",
        "foot_pivot_turn": "Turn through foot pivots, twisting feet and transferring weight. Do not rotate the entire image or use exaggerated marching steps.",
        "jump": "Show anticipation, takeoff, airborne motion and landing with readable contacts.",
        "travelling_interaction": "Allow character root travel and maintain hand/foot contact with the declared surfaces.",
        "fall": "Show takeoff, an airborne pose and landing/recovery. The airborne phase may loop or hold independently.",
    }
    camera = ("Fixed orthographic camera; no pan, zoom or rotation." if c.camera_mode == "fixed"
              else "Translation-only tracking camera follows the action; keep scale constant, without zoom or rotation.")
    if not is_body(kind):  # no pose, stride or ground: the action says how it moves
        keep = (f"Keep the {it}'s colours and {style}. Keep everything inside the frame" if see_through or ending == "hold" else  # it may break or open
                f"Preserve the {it}'s shape, parts, colours and {style}. Keep the whole {it} inside the frame at constant scale")
        end = "" if ending == "vanish" else {"loop": "Complete exactly one cycle and end exactly as it began.",
                                             "return": "Come back to the opening position, angle and shape.", "hold": "Stay as it ends up."}[ending]
        return f"{action.strip()} {keep} on {background_phrase(background_hex)}. {camera} {end or VANISHED}".strip()
    if ending == "vanish":
        return (f"{action.strip()} Keep the {it}'s colours and {style}. Keep everything inside the frame on {background_phrase(background_hex)}. "
                f"{camera} {modes[c.motion_mode]} Start facing {c.facing}. Entry pose: {c.entry_hub or 'unspecified'}. {VANISHED}")
    end = {"loop": "Complete exactly one cycle with compatible opening and closing poses.",
           "return": "Recover to the declared entry pose.", "hold": "Hold the declared exit pose."}[ending]
    return (f"{action.strip()} Preserve {it} identity, anatomy, proportions, colours and {style}. "
            f"Keep the full {it} visible at constant scale on {background_phrase(background_hex)}. {camera} {modes[c.motion_mode]} "
            f"Start facing {c.facing}; finish facing {c.end_facing or c.facing}. "
            f"Entry pose: {c.entry_hub or 'unspecified'}. Exit pose: {c.exit_hub or 'unspecified'}. {end}")


def estimate_camera(settings: Workflow, items: list[dict]) -> tuple[list[list[float]], dict]:
    ids = [i["item_id"] for i in items]
    if settings.controls.camera_mode == "fixed":
        return [[0., 0.] for _ in ids], {"status": "passed", "reason": "Declared fixed camera.", "confidence": 1}
    if settings.motion.unsupported_transform:
        return [[0., 0.] for _ in ids], {"status": "failed", "reason": settings.motion.unsupported_transform}
    offsets = settings.motion.camera_offsets
    if all(i in offsets for i in ids) and settings.motion.camera_provenance in {"authored", "manual"}:
        first = offsets[ids[0]]
        return [[offsets[i].x-first.x, offsets[i].y-first.y] for i in ids], {
            "status": "passed", "reason": "Explicit translation trajectory.", "provenance": settings.motion.camera_provenance}
    features = settings.motion.static_features
    result = []
    residuals = []
    s = settings.calibration.scale*settings.calibration.corrective_scale
    for item_id in ids:
        deltas = [[(points[ids[0]].x-points[item_id].x)*s, (points[ids[0]].y-points[item_id].y)*s]
                  for points in features.values() if ids[0] in points and item_id in points]
        if len(deltas) < 2:
            return [[0., 0.] for _ in ids], {"status": "unchecked", "reason": "Tracking requires two or more static features in every frame, or an authored/manual trajectory."}
        median = np.median(deltas, axis=0)
        residuals.append(float(np.max(np.linalg.norm(np.asarray(deltas)-median, axis=1))))
        result.append(median.tolist())
    residual = max(residuals)
    return result, {"status": "failed" if residual > settings.motion.tracking_tolerance else "passed",
                    "reason": "Static-feature translation consensus; inspect for guide deformation/zoom/rotation.",
                    "residual_pixels": residual, "confidence": 1/(1+residual), "provenance": "estimated"}


def resolve_timing(settings: Workflow, items: list[dict], source: dict) -> tuple[list[dict], list[float]]:
    timing = settings.timing
    source_duration = source.get("duration_seconds", 0)
    end = timing.trim_end if timing.trim_end is not None else (source_duration or timing.duration_seconds or 0)
    span = end-timing.trim_start
    if span <= 0:
        raise ValueError("Source timing is unavailable. Supply an explicit retiming duration.")
    trimmed = timing.trim_start > 0 or timing.trim_end is not None
    if trimmed and any(i.get("source_timestamp") is None for i in items):
        raise ValueError("Trimming requires a source timestamp for every selected frame; clear the trim or re-import the source.")
    items = [i for i in items if i.get("source_timestamp") is None or timing.trim_start <= i["source_timestamp"] < end]
    if not items:
        raise ValueError("No enabled frames lie inside the trim interval.")
    if timing.frame_count and timing.frame_count != len(items):
        if timing.interpolation != "hold":
            raise ValueError("Requested frame count differs from selection. Choose hold resampling explicitly, or curate/generate the required frames.")
        picks = [min(len(items)-1, int(i*len(items)/timing.frame_count)) for i in range(timing.frame_count)]
        seen: dict[int, int] = {}
        selected, items = items, []
        for pick in picks:
            # Held repeats keep their item_id; "occurrence" tells them apart.
            items.append(selected[pick] | {"occurrence": seen.get(pick, 0)})
            seen[pick] = seen.get(pick, 0)+1
    target = timing.duration_seconds or span
    if timing.policy == "preserve_source" and abs(target-span) > 1e-6:
        raise ValueError("Preserve-source timing cannot change duration. Select retime explicitly.")
    if timing.policy == "uniform":
        uniform_duration = len(items)/timing.fps
        if timing.duration_seconds is not None and abs(uniform_duration-target) > 1e-6:
            raise ValueError("Uniform count/rate/duration conflict.")
        if timing.duration_seconds is None and abs(uniform_duration-span) > 1e-6 and timing.interpolation == "none":
            raise ValueError("Uniform playback would change source duration. Choose retime or explicit hold resampling.")
        target = uniform_duration
    if timing.durations:
        def duration_key(i):
            keyed = f'{i["item_id"]}#{i.get("occurrence", 0)}'
            return keyed if keyed in timing.durations else i["item_id"]
        if any(duration_key(i) not in timing.durations for i in items):
            raise ValueError("Explicit durations must cover every selected frame occurrence (use item_id#n keys for held repeats).")
        durations = [timing.durations[duration_key(i)] for i in items]
        if abs(sum(durations)-target) > 1e-6:
            raise ValueError("Explicit frame durations must sum to the declared action duration.")
    elif timing.policy == "uniform" or timing.interpolation == "hold":
        durations = [target/len(items)]*len(items)
    else:
        # Voronoi sample intervals preserve elapsed source time; arbitrary curation
        # order carries each occurrence's weight rather than stale output indices.
        unique = sorted(set(i["source_timestamp"] for i in items if i.get("source_timestamp") is not None))
        if not unique:
            durations = [target/len(items)]*len(items)
        else:
            # Hidden frames at either end shorten the clip: the first and last kept frames
            # get half a source step beyond them, not the time back to the clip's start/end
            # (which would freeze them). Hidden frames in the middle are held over.
            stamps = sorted(set(source.get("selected_timestamps") or []) | set(unique))
            step = float(np.median(np.diff(stamps))) if len(stamps) > 1 else span
            first = max(timing.trim_start, unique[0]-step/2) if stamps[0] < unique[0] else timing.trim_start
            last = min(end, unique[-1]+step/2) if stamps[-1] > unique[-1] else end
            edges = [first]+[(a+b)/2 for a, b in zip(unique, unique[1:])]+[last]
            weights = {t: edges[n+1]-edges[n] for n, t in enumerate(unique)}
            counts = {t: sum(i.get("source_timestamp") == t for i in items) for t in unique}
            durations = [weights[i["source_timestamp"]]/counts[i["source_timestamp"]] if i.get("source_timestamp") in weights else span/max(1, len(items)) for i in items]
            target = timing.duration_seconds or (last-first)
            durations = [v*target/sum(durations) for v in durations]
    return items, durations


def selected_sources(job: Path):
    from .pipeline import ensure_frame_sources, load_curation
    source = read_json(job / "source.json", {})
    mapping = {s["source_id"]: s for s in ensure_frame_sources(job)}
    indices = source.get("selected_indices", [])
    timestamps = source.get("selected_timestamps", [])
    result = []
    for item in load_curation(job):
        if not item["enabled"]:
            continue
        frame = mapping[item["source_id"]]
        n = frame.get("original_index")
        generation_source = {}
        if n is None:
            history = read_json(job / "generated_frames" / f"{item['source_id']}.json", {})
            if history.get("source_video"):
                generation_source = history
            seen = set()
            while history.get("parent_source_id") in mapping and history["parent_source_id"] not in seen:
                parent_id = history["parent_source_id"]
                seen.add(parent_id)
                n = mapping[parent_id].get("original_index")
                if n is not None:
                    break
                history = read_json(job / "generated_frames" / f"{parent_id}.json", {})
        source_index = indices[n] if n is not None and n < len(indices) else None
        timestamp = timestamps[n] if n is not None and n < len(timestamps) else (
            source_index/source["source_fps"] if source_index is not None and source.get("source_fps") else None)
        result.append(item | {"url": frame["url"], "source_index": source_index, "source_timestamp": timestamp,
                              "kind": frame.get("kind", "original"), **({"generation_source": generation_source} if generation_source else {})})
    return result, source


def logical_frames(job: Path, settings: Workflow, items: list[dict]):
    s = settings.calibration.scale*settings.calibration.corrective_scale
    camera, tracking = estimate_camera(settings, items)
    landmarks = {(p.item_id, p.name): p for p in settings.landmarks if p.confirmed}
    roots, root_points = [], []
    for item, offset in zip(items, camera):
        point = landmarks.get((item["item_id"], "root"))
        roots.append([point.position.x*s+offset[0], point.position.y*s+offset[1]]
                     if point and point.coordinate_space == "render" else None)
        root_points.append(point.position if point and point.coordinate_space == "render" else None)
    require_root = settings.motion.policy != "preserve"
    if require_root and tracking["status"] != "passed":
        raise ValueError("Root-local tracking export requires resolved translation-only camera motion. Correct tracking or export a draft with preserve placement.")
    if require_root and any(p is None for p in roots):
        raise ValueError("Root-local playback requires confirmed render-space root landmarks in every selected frame.")
    root_offsets = [[p[0]-roots[0][0], p[1]-roots[0][1]] if p is not None and roots[0] is not None else None for p in roots]
    anchor, anchor_provenance = settings.calibration.anchor, "calibration.anchor"
    if anchor is None:
        with Image.open(job / items[0]["url"]) as opened:
            box = canonical_rgba(opened).getchannel("A").getbbox()
        anchor = Point(x=(box[0]+box[2])/2, y=box[3]) if box else Point(x=0, y=0)
        anchor_provenance = "fallback: bottom-centre of first frame's alpha bounds; set calibration.anchor"
    images, translations, extent = [], [], [0., 0., 0., 0.]
    residuals = []
    for item, offset, root in zip(items, camera, root_offsets):
        with Image.open(job / item["url"]) as opened:
            image = canonical_rgba(opened)
        size = (max(1, round(image.width*s)), max(1, round(image.height*s)))
        if size != image.size:
            from .pipeline import _premultiplied_resize
            image = canonical_rgba(_premultiplied_resize(image, size, Image.Resampling.LANCZOS))
        tx, ty = offset
        if require_root:
            tx, ty = tx-root[0], ty-root[1]
        # Raster translations are explicit integers; retain the measured float
        # trajectory separately, and record the exact transform used for pixels.
        residuals.append([tx-round(tx), ty-round(ty)])
        tx, ty = round(tx), round(ty)
        translations.append([tx, ty])
        images.append(image)
        extent = [min(extent[0], tx), min(extent[1], ty), max(extent[2], tx+image.width), max(extent[3], ty+image.height)]
    origin = [-extent[0], -extent[1]]
    width = max(math.ceil(extent[2]-extent[0]), settings.logical_width or 0, settings.master_width or 0)
    height = max(math.ceil(extent[3]-extent[1]), settings.logical_height or 0, settings.master_height or 0)
    if width > 16383 or height > 16383 or width*height*len(images) > NATIVE_FRAME_BUDGET:
        raise ValueError("Logical frames exceed the frame pixel budget or 16383 dimension limit; trim the source or explicitly change calibration.")
    result, transforms, pivots = [], [], []
    for n, (image, translation, root_point) in enumerate(zip(images, translations, root_points)):
        tx, ty = translation[0]+origin[0], translation[1]+origin[1]
        canvas = Image.new("RGBA", (width, height))
        canvas.paste(image, (int(tx), int(ty)))
        result.append(canvas)
        with Image.open(job / items[n]["url"]) as source_image:
            source_size = list(source_image.size)
        raster_scale = [image.width/source_size[0], image.height/source_size[1]]
        transforms.append({"scale": s, "source_dimensions": source_size, "raster_dimensions": list(image.size),
                           "raster_scale": raster_scale,
                           "translation": [tx, ty], "translation_subpixel_residual": residuals[n],
                           "camera_compensation": camera[n],
                           "root_removal": root_offsets[n] if require_root else [0, 0],
                           "pivot_provenance": "root landmark" if root_point is not None else anchor_provenance})
        # Pivots follow the pixels actually placed (raster scale), as floats.
        point = root_point if root_point is not None else anchor
        pivots.append({"x": point.x*raster_scale[0]+tx, "y": point.y*raster_scale[1]+ty})
    if settings.controls.motion_mode == "in_place_gait" and settings.motion.reference_travel:
        travel = settings.motion.reference_travel
        if not all(i["item_id"] in travel for i in items):
            raise ValueError("Reference gait travel must cover every selected occurrence.")
        first = travel[items[0]["item_id"]]
        root_offsets = [[travel[i["item_id"]].x-first.x, travel[i["item_id"]].y-first.y] for i in items]
    return result, transforms, pivots, camera, root_offsets, tracking


def annotation_output(settings: Workflow, items, transforms, durations):
    by_id = {}
    for i, item in enumerate(items):
        by_id.setdefault(item["item_id"], []).append(i)
    events, invalid, points = [], [], []
    for event in settings.events:
        indices = by_id.get(event.item_id, [])
        if not indices:
            invalid.append({"event_id": event.event_id, "item_id": event.item_id, "reason": "Event occurrence removed or hidden; review required."})
        else:
            # Held repeats of one frame: the event fires on its first occurrence.
            events.append(event.model_dump() | {"output_index": indices[0], "time_seconds": sum(durations[:indices[0]])})
    for point in settings.landmarks:
        if not point.confirmed:
            continue  # Unconfirmed proposals are never published as observations.
        for index in by_id.get(point.item_id, []):
            t = transforms[index]
            x, y = point.position.x, point.position.y
            if point.coordinate_space == "render":
                x, y = x*t["raster_scale"][0]+t["translation"][0], y*t["raster_scale"][1]+t["translation"][1]
            points.append(point.model_dump() | {"output_index": index, "logical_position": {"x": x, "y": y}})
    phases = []
    for phase in settings.phases:
        start, end = by_id.get(phase.start_item_id, []), by_id.get(phase.end_item_id, [])
        if not start or not end or end[-1] < start[0]:
            invalid.append({"phase": phase.name, "reason": "Phase boundaries changed; review required."})
        else:
            phases.append(phase.model_dump() | {"start_index": start[0], "end_index": end[-1],
                "start_seconds": sum(durations[:start[0]]), "end_seconds": sum(durations[:end[-1]+1]),
                "events": [e for e in events if start[0] <= e["output_index"] <= end[-1]]})
    return events, points, phases, invalid


def validate(job, settings, profile, items, frames, transforms, camera, roots, tracking, points, invalid, durations, source=None, pivots=None):
    checks = {}
    def check(name, status, reason, evidence=None):
        checks[name] = {"status": status, "reason": reason, "evidence": evidence}
    cal = settings.calibration
    measured = cal.standing_height_source_pixels
    if measured is not None and cal.standing_source_id not in {i["source_id"] for i in items}:
        check("calibration", "unchecked", "Standing measurement frame is not in this export; inherited provenance only.")
    elif measured is not None:
        height = measured*cal.scale*cal.corrective_scale
        target = target_standing_height(settings, profile)[0]
        deviation = abs(height-target)/target
        check("calibration", "passed" if deviation <= profile.scale_tolerance else "failed", "Measured standing scale.",
              {"height": height, "relative_deviation": deviation, "method": cal.measurement_method, "source_id": cal.standing_source_id})
    else:
        check("calibration", "unchecked", "No standing pose measured; calibration provenance: "+cal.provenance)
    measurements = [m for m in cal.standing_measurements if m.source_id in {i["source_id"] for i in items}]
    target = target_standing_height(settings, profile)[0]
    deviations = [abs(m.height_source_pixels*cal.scale*cal.corrective_scale-target)/target for m in measurements]
    check("scale_consistency", "failed" if any(d > profile.scale_tolerance for d in deviations) else ("passed" if len({m.source_id for m in measurements}) >= 2 else "unchecked"),
          "Compare explicitly measured standing frames; other poses are never treated as standing height. Review scale drift where measurements are missing.",
          {"measurements": [m.model_dump() for m in measurements], "relative_deviations": deviations, "tolerance": profile.scale_tolerance})
    check("tracking", tracking["status"], tracking["reason"], tracking)
    check("annotations", "failed" if invalid else "passed", "Removed/ambiguous markers require correction." if invalid else "Markers map to exported occurrences.", invalid)
    edge_frames = []
    for i, frame in enumerate(frames):
        a = np.asarray(frame)[:, :, 3]
        if np.any(a[0]) or np.any(a[-1]) or np.any(a[:, 0]) or np.any(a[:, -1]):
            edge_frames.append(i)
    clipped_sources = source_edge_clipping(job, items, source or {})
    if cut_of(job)[1]:  # sparks and smoke may leave the frame
        edge_frames, clipped_sources = sorted({*edge_frames, *clipped_sources}), []
    check("clipping", "failed" if clipped_sources else ("unchecked" if edge_frames else "passed"),
          "Artwork touches the edge of its source frame; it is likely clipped. Re-render with more framing or override with evidence." if clipped_sources else (
              "Artwork touches a logical frame edge; inspect source clipping." if edge_frames else "No visible pixels touch source or logical edges."),
          {"source_edge_frames": clipped_sources, "logical_edge_frames": edge_frames})
    source = source or {}
    source_span = (settings.timing.trim_end if settings.timing.trim_end is not None else (source.get("duration_seconds") or 0))-settings.timing.trim_start
    output_duration = sum(durations)
    speed = source_span/output_duration if source_span > 0 and output_duration else None
    retimed = speed is None or abs(speed-1) > 1e-6
    check("timing", "unchecked" if retimed else "passed",
          ("Action duration differs from the source interval (or the source duration is unknown); confirm the retiming is intended." if retimed
           else "Output duration equals the trimmed source interval."),
          {"output_duration_seconds": output_duration, "source_interval_seconds": source_span if source_span > 0 else None,
           "playback_speed_factor": speed, "policy": settings.timing.policy, "interpolation": settings.timing.interpolation,
           "frame_count": len(items), "held_repeats": sum(1 for i in items if i.get("occurrence"))})
    pivot_sources = sorted({t.get("pivot_provenance", "unknown") for t in transforms})
    fallback = [p for p in pivot_sources if p.startswith("fallback")]
    anchor = settings.calibration.anchor
    origin_anchor = "calibration.anchor" in pivot_sources and anchor is not None and anchor.x == 0 and anchor.y == 0
    check("anchor", "unchecked" if fallback or origin_anchor else "passed",
          "No calibration.anchor or root landmarks; pivots use a fallback derived from alpha bounds." if fallback else (
              "calibration.anchor is (0, 0), the old default; confirm the pivot really is the frame's top-left corner." if origin_anchor
              else "Pivots come from calibration.anchor or confirmed root landmarks."),
          {"pivot_provenance": pivot_sources})
    contacts = []
    travel_applied = settings.controls.motion_mode == "in_place_gait" and bool(settings.motion.reference_travel)
    point_map = {(p["item_id"], p["name"]): p for p in points if p["confirmed"]}
    ids = [i["item_id"] for i in items]
    for support in settings.supports:
        if support.start_item_id not in ids or support.end_item_id not in ids:
            contacts.append(support.model_dump() | {"status": "unchecked", "reason": "Support boundary is missing."})
            continue
        start, end = ids.index(support.start_item_id), len(ids)-1-ids[::-1].index(support.end_item_id)
        positions = []
        for n in range(start, end+1):
            p = point_map.get((ids[n], support.anatomy))
            if p:
                xy = p["logical_position"]
                # Logical root-local sprites omit authored travel; restore it once.
                r = roots[n] if (settings.motion.policy != "preserve" or travel_applied) else [0, 0]
                positions.append([xy["x"]+(r[0] if r else 0), xy["y"]+(r[1] if r else 0)])
        if end < start or len(positions) != end-start+1:
            contacts.append(support.model_dump() | {"status": "unchecked", "reason": "Missing confirmed support landmarks."})
            continue
        slide = [float(np.linalg.norm(np.asarray(b)-a)) for a, b in zip(positions, positions[1:])]
        elapsed = sum(durations[start:end])
        in_place_unmeasured = settings.controls.motion_mode == "in_place_gait" and not settings.motion.reference_travel
        backward = -1 if str(settings.controls.facing).lower() == "left" else 1  # support foot moves opposite the facing direction
        inferred_speed = float(np.median([backward*(a[0]-b[0])/durations[start+n] for n, (a,b) in enumerate(zip(positions, positions[1:]))])) if len(positions)>1 else None
        contacts.append(support.model_dump() | {"status": "unchecked" if in_place_unmeasured else ("passed" if max(slide, default=0) <= profile.contact_tolerance else "failed"),
            "pixels_per_frame": slide, "pixels_per_second": sum(slide)/elapsed if elapsed else 0,
            "interval": [start, end], "coordinate_space": "export_pixel_image" if in_place_unmeasured else "export_pixel_world", "provenance": "manual landmarks", "confidence": None,
            "inferred_reference_speed_pixels_per_second": inferred_speed if in_place_unmeasured else None,
            "reason": "World support needs reference travel; backward image-space motion is expected for in-place gaits." if in_place_unmeasured else "World motion includes camera and root travel exactly once."})
    modules = active_modules(settings)
    if "locomotion" in modules:
        gait = settings.controls.motion_mode == "in_place_gait"
        needs_contacts = gait or settings.controls.motion_mode in {"travelling_interaction", "foot_pivot_turn", "jump", "fall"}
        check("contacts", "failed" if any(c["status"] == "failed" for c in contacts) else (
              "unchecked" if (needs_contacts and not contacts) or any(c["status"] == "unchecked" for c in contacts) else "passed"),
              "Support intervals evaluated in world coordinates; missing observations remain unchecked.", contacts)
    facing = settings.controls.observed_facing
    turn_declared = settings.controls.end_facing is not None and settings.controls.end_facing != settings.controls.facing
    if facing is not None or turn_declared:  # facing only matters when a turn is declared or observed
        check("facing", "unchecked" if facing is None else ("passed" if facing == (settings.controls.end_facing or settings.controls.facing) else "failed"),
              "Observed facing must match the declared action.", {"intended": settings.controls.end_facing or settings.controls.facing, "observed": facing})
    if settings.timing.playback == "loop":
        seam = loop_seam_metrics(frames, pivots)
        check("loop_seam", "failed" if seam["duplicate_closing_frame"] or seam["jump"] else "unchecked",
              "Closing frame duplicates the opening frame; remove it." if seam["duplicate_closing_frame"] else (
                  "Closing-to-opening step is much larger than normal frame-to-frame motion." if seam["jump"] else
                  "No duplicate or jump detected; review anatomical steps and contact labels."), seam)
    if "locomotion" in modules and settings.controls.motion_mode in {"travelling_interaction", "fall", "jump"}:
        check("interaction_geometry", "unchecked", "Review measured ground/ledge/landing geometry and grip/takeoff/landing/recovery events.")
    analysis = motion_analysis(job, settings, profile, items, frames, pivots, points, durations, contacts)
    for name, value in analysis.pop("checks").items():
        check(name, value["status"], value["reason"], value.get("evidence"))
    key, key_source = key_colour_for(job)
    if key:
        from .continuity import fringe_fraction, FRINGE_LIMIT
        from .continuity import key_residue_fraction, residue_report
        rgb = tuple(int(key.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
        fractions = [fringe_fraction(frame, rgb) for frame in frames]
        endpoints = [0, len(items)-1] if (len(items) > 2 and items[0].get("kind") == "original" and items[-1].get("kind") == "original"
                                          and any(i.get("kind") != "original" for i in items[1:-1])) else []
        residue = residue_report([key_residue_fraction(frame, rgb) for frame in frames], endpoints)
        bad = [n for n, f in enumerate(fractions) if f > FRINGE_LIMIT and n not in endpoints]
        inherited_fringe = [n for n in endpoints if fractions[n] > FRINGE_LIMIT]
        problems = []
        if bad:
            problems.append(f"key-colour fringe above {FRINGE_LIMIT:.0%} of edge pixels on frames {bad}")
        if residue["frames"]:
            problems.append(f"key-colour residue on frames {residue['frames']} above {residue['limit']:.2%} of the subject (endpoints: {residue['baseline']:.2%})")
        check("alpha_contamination", "failed" if problems else "passed",
              ("; ".join(problems).capitalize()+"." if problems else
               f"Edge fringe at most {max(fractions, default=0):.1%}; no generated frame carries more key residue than the endpoints.")
              + (f" Endpoint artwork has its own fringe on frames {inherited_fringe}." if inherited_fringe else ""),
              {"key": key, "fringe_per_frame": fractions, "fringe_limit": FRINGE_LIMIT, "residue": residue})
    elif key_source == "not chroma keyed":
        check("alpha_contamination", "passed", "Pixels were not chroma keyed by SpriteTake Studio; no key-colour fringe to measure.")
    else:
        check("alpha_contamination", "unchecked", "Chroma key colour was estimated per frame; record background_hex to measure fringe.")
    from .continuity import enclosed_hole_fraction, hole_report
    exact_ends = [0, len(items)-1] if (len(items) > 2 and items[0].get("kind") == "original" and items[-1].get("kind") == "original"
                                       and any(i.get("kind") != "original" for i in items[1:-1])) else []
    holes = hole_report([enclosed_hole_fraction(frame) for frame in frames], exact_ends)
    check("alpha_holes", "failed" if holes["frames"] else "passed",
          (f"Frames {holes['frames']} have more enclosed transparent area than the reference ({holes['limit']:.2%} of the body); "
           "keying has likely eaten into the subject." if holes["frames"] else "No frame has more enclosed holes than the reference."), holes)
    check("guide_removal", "unchecked" if settings.guide.poses or settings.guide.ledge else "passed", "Inspect guide residue and overlapping contact artwork.")
    # Manual reviews are valid only for this exact workflow and curation fingerprint.
    fingerprint = review_fingerprint(job)
    recorded = read_json(job / "review_fingerprint.json", {})
    for name, review in settings.reviews.items():
        if name in checks and recorded.get("fingerprint") == fingerprint and review.status != "unchecked":
            if review.status in {"passed", "overridden"} and not (review.reason.strip() and review.evidence.strip()):
                continue
            if checks[name]["status"] == "failed" and review.status == "passed":
                continue  # Automated failures require an explicit override.
            checks[name] = review.model_dump() | {"automatic_result": checks[name]}
    for name in ADVISORY_CHECKS & checks.keys():
        checks[name]["advisory"] = True  # pixel cleanup belongs to post-production
    passed = all(c["status"] in {"passed", "overridden"} for name, c in checks.items() if name not in ADVISORY_CHECKS)
    return {"schema_version": 1, "status": "validated" if passed else "draft", "checks": checks, "fingerprint": fingerprint,
            "advisory_checks": sorted(ADVISORY_CHECKS & checks.keys())}, contacts, analysis


# Image-cleanup findings (key-colour fringe, residue, small holes) are reported for
# post-production but never block delivery: they are cheap to fix in an image editor,
# unlike motion, which is what generation and frame choice must get right.
ADVISORY_CHECKS = {"alpha_contamination", "alpha_holes"}


def target_standing_height(settings, profile) -> tuple[float, str]:
    """The clip's target standing height in export pixels and where it comes from."""
    cal = settings.calibration
    if cal.target_standing_height is not None:
        return cal.target_standing_height, f"clip override: {cal.target_standing_height_provenance}"
    return profile.standing_height, f"profile {profile.profile_id} revision {profile.revision}"


def pixels_per_metre(settings, profile):
    cal = settings.calibration
    observed = cal.standing_height_source_pixels*cal.scale*cal.corrective_scale if cal.standing_height_source_pixels else None
    if not profile.physical_height_metres:
        return None, "profile has no physical height"
    target, source = target_standing_height(settings, profile)
    return ((observed or target)/profile.physical_height_metres,
            "measured standing pixels / profile physical height" if observed else f"target standing height ({source}) / profile physical height")


def linked_manifest(job: Path, job_id: str | None):
    """Latest exported manifest of a linked SpriteTake Studio job, or a reason."""
    if not job_id:
        return None, "not linked"
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        return None, f"invalid job ID {job_id}"
    export = read_json(job.parent / job_id / "game_export.json")
    if not export:
        return None, f"job {job_id} has no game export yet"
    manifest = read_json(Path(export["asset_path"]) / "animation.json")
    if not manifest:
        return None, f"job {job_id} export {export.get('export_id')} has no manifest"
    return manifest | {"_export_id": export.get("export_id"), "_job_id": job_id}, None


def active_modules(settings) -> set[str]:
    """Optional check modules for a clip: declared, or inferred from what it uses."""
    if settings.modules is not None:
        return set(settings.modules)
    modules = set()
    if (settings.supports or settings.controls.motion_mode in {"in_place_gait", "travelling_interaction", "foot_pivot_turn"}
            or settings.continuity.entry_speed_job_id or settings.continuity.exit_speed_job_id):
        modules.add("locomotion")
    if settings.controls.entry_hub or settings.controls.exit_hub or settings.graph.windows or settings.graph.interrupts:
        modules.add("pose_graph")
    return modules


def tracking_region(settings, profile=None) -> str:
    """Upper band for bipeds (locomotion on, or hub poses described by their
    upper body); the whole silhouette for anything else."""
    region = settings.continuity.region
    if region == "auto":
        hub_upper = profile is not None and any(h.pose and h.pose.upper_body for h in profile.hubs)
        return "upper" if "locomotion" in active_modules(settings) or hub_upper else "whole"
    return region


def clip_track(job: Path, job_id: str, region: str):
    """Tracked-centre positions, durations and graph of a linked clip, measured live."""
    linked = job.parent / job_id
    settings, _ = load_workflow(linked)
    items, source = selected_sources(linked)
    items, durations = resolve_timing(settings, items, source)
    measuring = settings.model_copy(deep=True)
    measuring.motion.policy = "preserve"
    measuring.motion.reference_travel = {}
    frames, _, pivots, *_ = logical_frames(linked, measuring, items)
    from .continuity import local_positions
    manifest, _ = linked_manifest(job, job_id)
    graph = (manifest or {}).get("graph") or {}
    return local_positions(frames, pivots, region=region), durations, graph | {"_items": items}, settings


def hub_window(graph: dict, hub: str | None, clip: Path | None = None, items: list[dict] | None = None) -> int | None:
    """Output frame where a clip passes through `hub` (its declared window, or frame 0
    when the clip starts on that hub). With the clip and its items, a hub added to the
    profile after the clip was last exported is found by its frame in this clip."""
    window = next((w["output_index"] for w in graph.get("windows", []) if w.get("hub") == hub and w.get("output_index") is not None), None)
    if window is None and hub and graph.get("entry_hub") == hub:
        window = 0
    items = items if items is not None else graph.get("_items")
    if window is None and hub and clip is not None and items:
        try:
            settings, _ = load_workflow(clip)
            profile = get_profile(clip.parent.parent, settings.profile_id)
        except (ValueError, OSError):
            return None
        entry = next((h for h in profile.hubs if h.name == hub and h.job_id == clip.name), None)
        if entry is not None:
            window = next((n for n, item in enumerate(items) if item["source_id"] == entry.source_id), None)
    return window


def natural_velocity_change(positions: list[dict], durations: list[float], loop: bool) -> float | None:
    """How much a clip's own centre velocity typically changes between consecutive steps
    (median, px/s). A join need not be smoother than a typical step of the clip it joins:
    a run's bob swings the centre far more per frame than a fixed allowance."""
    from . import continuity as cont
    n = len(positions)
    velocities = [cont.centroid_velocity(positions, k, durations, "leaving", loop) for k in range(n if loop else n-1)]
    pairs = list(zip(velocities, velocities[1:]+(velocities[:1] if loop else [])))
    changes = [float(np.hypot(b[0]-a[0], b[1]-a[1])) for a, b in pairs if a is not None and b is not None]
    return float(np.median(changes)) if len(changes) >= 3 else None


def join_targets(job: Path, settings, region: str) -> dict:
    """Neighbouring clips' centre velocity at each join, for any subject.

    entry: the step the clip before takes out of the shared hub window (or its
    last step when it plays once); exit: the step the clip after takes into
    the window (or its first step). {side: {"velocity", "where"} | {"reason"}}."""
    from . import continuity as cont
    linked_ids = settings.continuity.linked_job_ids
    targets = {}
    if not linked_ids or settings.timing.playback == "loop":
        return targets
    for side, job_id, hub in (("entry", linked_ids[0], settings.controls.entry_hub), ("exit", linked_ids[-1], settings.controls.exit_hub)):
        try:
            their_positions, their_durations, their_graph, their_settings = clip_track(job, job_id, region)
        except (ValueError, OSError) as exc:
            targets[side] = {"velocity": None, "where": None, "reason": f"Linked clip {job_id} cannot be measured: {exc}"}
            continue
        window = hub_window(their_graph, hub, job.parent / job_id)
        their_loop = their_settings.timing.playback == "loop"
        last = len(their_positions)-1
        if side == "entry":
            if window is not None and (their_loop or window < last):
                velocity = cont.centroid_velocity(their_positions, window, their_durations, "leaving", their_loop)
                where = f"{job_id} step leaving the {hub} window"
            else:  # a clip that plays once hands over at its last frame
                velocity = cont.centroid_velocity(their_positions, last, their_durations, "arriving")
                where = f"{job_id} last step"
        else:
            if window is not None and (their_loop or window > 0):
                velocity = cont.centroid_velocity(their_positions, window, their_durations, "arriving", their_loop)
                where = f"{job_id} step arriving at the {hub} window"
            else:  # a clip that plays once takes over from its first frame
                velocity = cont.centroid_velocity(their_positions, 0, their_durations, "leaving")
                where = f"{job_id} first step"
        targets[side] = {"velocity": velocity, "where": where,
                         "natural_change": natural_velocity_change(their_positions, their_durations, their_loop)}
    return targets


def key_colour_for(job: Path):
    """(hex, provenance) of the chroma key used for this job's pixels, if any."""
    generation = read_json(job / "generation.json") or {}
    if generation.get("background_hex"):
        return generation["background_hex"], "generation"
    processing = (read_json(job / "source.json") or {}).get("processing_settings") or {}
    if processing.get("background_mode") in ("chroma", "video_matte", "character_only"):  # the clip modes key against it too
        return (processing.get("background_hex") or None), "import"
    return None, "not chroma keyed"


def linked_pose_reference(job: Path, job_id: str | None) -> float | None:
    """Largest adjacent silhouette change of a linked clip.

    Read from its latest export when present; older exports predate the
    measurement, so it is then computed from the linked job's own frames."""
    if not job_id:
        return None
    manifest, _ = linked_manifest(job, job_id)
    value = ((manifest or {}).get("continuity") or {}).get("pose", {}).get("largest_change")
    if value is not None:
        return value
    linked = job.parent / job_id
    try:
        settings, _ = load_workflow(linked)
        items, source = selected_sources(linked)
        items, _ = resolve_timing(settings, items, source)
        measuring = settings.model_copy(deep=True)
        measuring.motion.policy = "preserve"
        measuring.motion.reference_travel = {}
        frames, _, pivots, *_ = logical_frames(linked, measuring, items)
    except (ValueError, OSError):
        return None
    from .continuity import pose_steps
    return pose_steps(frames, pivots, settings.timing.playback == "loop")["largest_change"]


def linked_loop_phase(job: Path, frames, pivots, linked_ids: list[str]) -> dict:
    """Loop-phase evidence for a clip between linked looping clips (see continuity.loop_phase_report)."""
    from . import continuity as cont
    from .guides import clip_frames
    loops = []
    for job_id in dict.fromkeys(linked_ids):
        try:
            linked_frames, linked_pivots, looping, _ = clip_frames(job.parent / job_id)
        except (ValueError, OSError):
            continue
        if looping:
            loops.append({"job_id": job_id, "frames": linked_frames, "pivots": linked_pivots})
    return cont.loop_phase_report(frames, pivots, loops)


def motion_analysis(job, settings, profile, items, frames, pivots, points, durations, contacts):
    """Positional continuity, pose graph and root travel."""
    from . import continuity as cont
    from .pose_graph import clip_graph
    px_m, px_m_provenance = pixels_per_metre(settings, profile)
    feet = {}
    for p in points:
        if p["name"] in ("left_foot", "right_foot"):
            feet.setdefault(p["output_index"], {})[p["name"]] = (p["logical_position"]["x"], p["logical_position"]["y"])
    region = tracking_region(settings, profile)
    modules = active_modules(settings)
    positions = cont.local_positions(frames, pivots, feet, region)
    loop = settings.timing.playback == "loop"
    steps = cont.positional_steps(positions, loop)
    checks = {}

    # Compare with the neighbouring clips, usually the linked loop.
    links = []
    for job_id in settings.continuity.linked_job_ids:
        manifest, reason = linked_manifest(job, job_id)
        linked = (manifest or {}).get("continuity", {})
        largest = linked.get("largest_step_px")
        if largest is not None and linked.get("axis", "both") != settings.continuity.axis:
            from .continuity import largest_step
            largest = largest_step({"steps": linked.get("steps", [])}, settings.continuity.axis)[0]
        links.append({"job_id": job_id, "export_id": (manifest or {}).get("_export_id"), "largest_step_px": largest,
                      "unavailable_reason": reason or (None if largest is not None else "linked export has no continuity measurement")})
    candidates = [l["largest_step_px"] for l in links if l["largest_step_px"] is not None]
    reference = None
    if settings.continuity.reference_max_step_px is not None:
        reference = {"largest_step_px": settings.continuity.reference_max_step_px, "provenance": settings.continuity.reference_provenance, "linked": links}
    elif candidates:
        reference = {"largest_step_px": max(candidates), "provenance": "largest step of the linked clips' exports", "linked": links}
    elif links:
        reference = {"largest_step_px": None, "linked": links}
    factor = settings.continuity.factor or profile.continuity_factor
    exact = any(i.get("kind") != "original" for i in items[1:-1]) and items[0].get("kind") == "original" and items[-1].get("kind") == "original"
    report = cont.continuity_report(positions, steps, reference, factor, px_m, exact, settings.continuity.axis)
    differences = cont.image_differences(frames)
    report["image_difference"] = {"metric": "mean absolute RGBA difference over visible pixels; separate from position",
                                  "adjacent": differences, "maximum": max(differences, default=None)}
    report["px_per_metre_provenance"] = px_m_provenance
    linked_ids = settings.continuity.linked_job_ids
    pose_references = [linked_pose_reference(job, linked_ids[0] if linked_ids else None),
                       linked_pose_reference(job, linked_ids[-1] if linked_ids else None)]
    pose = cont.pose_report(cont.pose_steps(frames, pivots, loop), *pose_references)
    pose["advisory"] = ("Silhouette change does not separate pops from normal motion reliably; it is evidence for review, "
                        "not a pass/fail rule.")
    report["pose"] = pose
    report["region"] = region
    if pose["offending_steps"]:
        report["reason"] = report["reason"]+f" Advisory: large silhouette changes at {[(s['from'], s['to']) for s in pose['offending_steps']]}."
    phase = linked_loop_phase(job, frames, pivots, linked_ids) if not loop else {"frames": [], "findings": []}
    if phase["findings"]:
        report["reason"] = report["reason"]+f" Advisory: loop-phase pops at {[(f['from'], f['to'], f['kind']) for f in phase['findings']]}."
    checks["continuity"] = {"status": report["status"], "reason": report["reason"],
                            "evidence": {k: report[k] for k in ("largest_step_px", "largest_step_metres", "largest_step_frames",
                                                                 "limit_px", "offending_steps", "endpoint_steps", "reference")
                                         if k in report} | {"advisory_silhouette_changes": pose["offending_steps"],
                                                             "advisory_phase_pops": phase["findings"],
                                                             "pose_references": pose_references, "region": region}}

    # Generic motion at joins: the subject's centre velocity across each join
    # against the neighbouring clip's at the same point.
    joins = {}
    targets_at_joins = join_targets(job, settings, region)
    if targets_at_joins:
        uncertainty = 2*profile.contact_tolerance
        for side, target in targets_at_joins.items():
            if target.get("reason"):
                joins[side] = {"status": "unchecked", "reason": target["reason"]}
                continue
            if side == "entry":
                measured = cont.centroid_velocity(positions, 0, durations, "leaving")
                step_duration = durations[0] if durations else None
            else:
                measured = cont.centroid_velocity(positions, len(positions)-1, durations, "arriving")
                step_duration = durations[-2] if len(durations) > 1 else None
            joins[side] = cont.join_velocity_report(measured, target["velocity"], speed_tolerance(profile),
                                                    uncertainty/step_duration if step_duration else 0.0, target["where"],
                                                    target.get("natural_change"))
        statuses = [j["status"] for j in joins.values()]
        checks["join_motion"] = {"status": "failed" if "failed" in statuses else ("passed" if statuses and all(s == "passed" for s in statuses) else "unchecked"),
                                 "reason": "Centre velocity across each join against the neighbouring clip at the same point.",
                                 "evidence": joins | {"region": region}}
    report["joins"] = joins

    # Hubs, windows and interrupt policy.
    graph, graph_check = clip_graph(settings, profile, items, positions, settings.timing.playback)
    if not (settings.controls.entry_hub and settings.controls.exit_hub):
        graph_check = {"status": "unchecked", "reason": "Declare the clip's entry and exit hubs (controls.entry_hub / exit_hub).",
                       "evidence": graph_check["evidence"]}
    if "pose_graph" in modules:
        checks["pose_graph"] = graph_check

    # Per-frame root travel from planted feet.
    ids = [i["item_id"] for i in items]
    supports = []
    for support in settings.supports:
        if support.anatomy in ("left_foot", "right_foot") and support.start_item_id in ids and support.end_item_id in ids:
            supports.append((support.anatomy, ids.index(support.start_item_id), len(ids)-1-ids[::-1].index(support.end_item_id)))
    # Neighbouring gaits: their steps beside the join window bracket flight at
    # this clip's edges, and their phase-matched steps are the speed targets.
    stationary = {"speed_px_per_second": 0.0, "source": "stationary"}
    neighbours = {}
    for side, job_id, hub in (("entry", settings.continuity.entry_speed_job_id, settings.controls.entry_hub),
                              ("exit", settings.continuity.exit_speed_job_id, settings.controls.exit_hub)):
        if not job_id or loop:
            continue
        if job_id == "stationary":
            neighbours[side] = {"boundary": stationary, "target": 0.0, "target_source": "stationary", "reason": None}
            continue
        manifest, reason = linked_manifest(job, job_id)
        if manifest is None:
            neighbours[side] = {"boundary": None, "target": None, "target_source": None, "reason": reason}
            continue
        # Entry: the loop arrives at the window, then this clip's first step follows
        # in its place. Exit: this clip's last step arrives where the loop resumes.
        boundary_speed, boundary_source = cont.loop_phase_speed(manifest, hub, "arriving" if side == "entry" else "leaving")
        target, target_source = cont.loop_phase_speed(manifest, hub, "leaving" if side == "entry" else "arriving")
        neighbours[side] = {"boundary": {"speed_px_per_second": boundary_speed, "source": f"{job_id}: {boundary_source}"} if boundary_speed is not None else None,
                            "target": target, "target_source": f"{job_id}: {target_source}",
                            "reason": None if target is not None else target_source}
    travel = cont.root_travel(positions, supports, durations, settings.controls.facing, loop, px_m,
                              before=(neighbours.get("entry") or {}).get("boundary"),
                              after=(neighbours.get("exit") or {}).get("boundary"))
    travel["motion_policy"] = settings.motion.policy
    travel["use"] = {"authored_root": "Move the root by these steps while playing the frames.",
                     "physics_controlled": "Target velocity curve; the game positions the root and must not add the steps again.",
                     "preserve": "Frames keep any image-space travel; move the root by these steps to keep planted feet fixed."}[settings.motion.policy]
    travel["px_per_metre_provenance"] = px_m_provenance
    contract = cont.speed_contract(travel)
    tolerance = speed_tolerance(profile)
    results = []
    if loop and travel["complete"] and settings.motion.reference_travel:
        # Only an independent source can check a loop: its drawn ground speed is
        # defined as this cycle's travel (stride / cycle time).
        first, last = items[0]["item_id"], items[-1]["item_id"]
        travel_points = settings.motion.reference_travel
        span = travel_points[last].x-travel_points[first].x if first in travel_points and last in travel_points else None
        elapsed = sum(durations[:-1])
        reference_speed = abs(span)/elapsed if span is not None and elapsed else None
        results.append({"comparison": "cycle travel vs authored reference travel", "measured_px_per_second": travel["mean_speed_px_per_second"],
                        "target_px_per_second": reference_speed, "agrees": cont.within(travel["mean_speed_px_per_second"], reference_speed, tolerance)})
    for side in ("entry", "exit"):
        neighbour = neighbours.get(side)
        if neighbour is None:
            continue
        value = contract[f"{side}_speed_measured_px_per_second"]
        target = neighbour["target"]
        reason = neighbour["reason"]
        if value is None and reason is None:
            reason = (f"The {side} step has no planted foot ({contract[f'{side}_provenance'] or 'unavailable'}); "
                      "borrowed or interpolated speeds are never compared.")
        stationary_tolerance = tolerance*(px_m or 1)  # 0 target: absolute tolerance in m/s
        # A contact position is only known to about contact_tolerance pixels, so a
        # difference smaller than that per step cannot be distinguished from zero.
        step_duration = durations[0] if side == "entry" else durations[len(travel["steps"])-1] if travel["steps"] else None
        uncertainty = profile.contact_tolerance/step_duration if step_duration else None
        agree = (None if value is None or target is None else
                 abs(value) <= max(stationary_tolerance, uncertainty or 0) if target == 0 else
                 bool(cont.within(value, target, tolerance) or (uncertainty is not None and abs(value-target) <= uncertainty)))
        results.append({"comparison": f"{side} speed vs phase-matched neighbouring step", "linked_job_id": getattr(settings.continuity, f"{side}_speed_job_id"),
                        "measured_px_per_second": value, "target_px_per_second": target, "target_source": neighbour["target_source"],
                        "relative_tolerance": tolerance, "measurement_uncertainty_px_per_second": uncertainty,
                        "agrees": agree, "unavailable_reason": reason})
    contract["comparisons"] = results
    contract["tolerance"] = tolerance
    contract["quality_standard"] = profile.quality_standard
    if loop:
        contract["drawn_ground_speed_px_per_second"] = travel["mean_speed_px_per_second"]
        contract["drawn_ground_speed_definition"] = "cycle stride / cycle time from root travel"
        contract["planted_mean_speed_px_per_second"] = travel["planted_mean_speed_px_per_second"]  # diagnostic: speed varies within a cycle
    if not supports:
        status, reason = "unchecked", "No annotated foot support intervals; root travel unavailable."
    elif any(r["agrees"] is False for r in results):
        # An unavailable boundary must not hide an observed speed failure.
        status, reason = "failed", "A measured boundary speed disagrees with the phase-matched neighbouring step beyond tolerance."
    elif any(r["agrees"] is None for r in results):
        status, reason = "unchecked", "; ".join(r["unavailable_reason"] for r in results if r["agrees"] is None and r.get("unavailable_reason")) or "A speed comparison is unavailable."
    elif not travel["complete"]:
        status, reason = "unchecked", "Some steps have no planted foot to measure or interpolate from."
    elif results:
        status, reason = "passed", "Measured boundary speeds agree with the phase-matched neighbouring steps."
    elif loop:
        status, reason = "passed", "Cycle travel is complete; the drawn ground speed is this cycle's stride / cycle time."
    else:
        status, reason = "unchecked", "Root travel measured; link neighbouring gaits (continuity.entry/exit_speed_job_id) to check its speeds."
    if "locomotion" in modules:
        checks["root_travel"] = {"status": status, "reason": reason, "evidence": {"comparisons": results, "complete": travel["complete"]}}
    return {"checks": checks, "continuity": report, "graph": graph, "root_travel": travel, "speed_contract": contract}


def frame_distance(a, b) -> float:
    """Mean absolute RGBA difference over pixels visible in either frame (0-255)."""
    x, y = np.asarray(a.convert("RGBA"), dtype=np.float32), np.asarray(b.convert("RGBA"), dtype=np.float32)
    mask = (x[:, :, 3] > 0) | (y[:, :, 3] > 0)
    return float(np.abs(x-y)[mask].mean()) if mask.any() else 0.0


def loop_seam_metrics(frames, pivots=None) -> dict:
    """Compare the closing step with ordinary steps on pivot-aligned (local) poses.

    A duplicate closing frame has almost no step compared with the steps beside
    the loop point; a jump is much larger than the clip's typical step."""
    if pivots:
        base = pivots[0]
        aligned = []
        for frame, pivot in zip(frames, pivots):
            canvas = Image.new("RGBA", frame.size)
            canvas.paste(frame, (round(base["x"]-pivot["x"]), round(base["y"]-pivot["y"])))
            aligned.append(canvas)
        frames = aligned
    steps = [frame_distance(a, b) for a, b in zip(frames, frames[1:])]
    seam = frame_distance(frames[-1], frames[0]) if len(frames) > 1 else 0.0
    typical = float(np.median(steps)) if steps else 0.0
    local = float(np.median([steps[0], steps[-1]])) if steps else 0.0
    return {"seam_distance": seam, "median_adjacent_distance": typical, "loop_point_adjacent_distance": local,
            "duplicate_closing_frame": len(frames) > 2 and local > 0 and seam <= 0.2*local,
            "jump": len(frames) > 2 and typical > 0 and seam > 2.5*typical,
            "metric": "mean absolute RGBA difference over visible pixels, pivot-aligned"}


def source_edge_clipping(job: Path, items, source: dict) -> list[int]:
    """Output indices whose artwork touches the native source frame boundary."""
    result = []
    for index, item in enumerate(items):
        with Image.open(job / item["url"]) as opened:
            alpha = np.asarray(canonical_rgba(opened))[:, :, 3]
        height, width = alpha.shape
        if item.get("kind", "original") == "original":
            width, height = min(width, source.get("width") or width), min(height, source.get("height") or height)
        alpha = alpha[:height, :width] >= 128
        border = int(alpha[0].sum()+alpha[-1].sum()+alpha[1:-1, 0].sum()+alpha[1:-1, -1].sum())
        if border >= 4:  # isolated keying specks are not a clipped character
            result.append(index)
    return result


def review_fingerprint(job):
    payload = read_json(job / "game_workflow.json", {})
    payload.pop("reviews", None)
    assets = []
    from .pipeline import ensure_frame_sources
    for source in ensure_frame_sources(job):
        path = job / source["url"]
        assets.append([source["source_id"], hashlib.sha256(path.read_bytes()).hexdigest()])
    value = [payload, read_json(job / "curation.json", {}), read_json(job / "profile_snapshot.json", {}), assets]
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def record_reviews(job: Path, reviews: dict):
    settings, profile = load_workflow(job)
    settings.reviews.update(reviews)
    # Reviews are the only mutable fields here; save_workflow invalidates on edits.
    write_json(job / "game_workflow.json", settings.model_dump())
    write_json(job / "review_fingerprint.json", {"fingerprint": review_fingerprint(job)})


def build_export(job: Path, options: GameExport) -> dict:
    with LOCK:
        settings, profile = load_workflow(job)
        items, source = selected_sources(job)
        items, durations = resolve_timing(settings, items, source)
        frames, transforms, pivots, camera, roots, tracking = logical_frames(job, settings, items)
        events, points, phases, invalid = annotation_output(settings, items, transforms, durations)
        validation, contacts, analysis = validate(job, settings, profile, items, frames, transforms, camera, roots, tracking, points, invalid, durations, source, pivots)
        if options.strict and validation["status"] != "validated":
            raise ValueError("Strict delivery blocked: "+", ".join(k for k, v in validation["checks"].items() if v["status"] not in {"passed", "overridden"}))
        stage = job / f".game-export-{uuid.uuid4().hex}"
        stage.mkdir()
        try:
            packing = pack_frames(frames, pivots, stage, options.page_size, options.gutter) if options.mode == "atlas" else uniform_sheet(frames, pivots, stage, options)
            if options.individual_frames:
                (stage / "frames").mkdir()
                for i, frame in enumerate(frames):
                    frame.save(stage / "frames" / f"frame_{i:03d}.png")
            preview_durations = milliseconds(durations)
            frames[0].save(stage / "preview.webp", save_all=True, append_images=frames[1:], lossless=True,
                           duration=preview_durations, loop=0 if settings.timing.playback == "loop" else 1)
            observed_height = settings.calibration.standing_height_source_pixels*settings.calibration.scale*settings.calibration.corrective_scale if settings.calibration.standing_height_source_pixels else None
            px_m = pixels_per_metre(settings, profile)[0]
            target_height, target_source = target_standing_height(settings, profile)
            root_distance = sum(float(np.linalg.norm(np.asarray(b)-a)) for a, b in zip(roots, roots[1:]) if a is not None and b is not None)
            gait_speeds = [c["inferred_reference_speed_pixels_per_second"] for c in contacts if c.get("inferred_reference_speed_pixels_per_second") is not None]
            measured_elapsed = sum(durations[:-1])
            reference_speed = float(np.median(gait_speeds)) if gait_speeds else (
                root_distance/measured_elapsed if measured_elapsed and tracking["status"] == "passed" and all(r is not None for r in roots) else None)
            manifest = {
                "schema_version": 1, "coordinates": COORDINATES, "delivery_status": validation["status"],
                "identity": {"clip_id": job.name, "clip_name": options.clip_name, "character_id": profile.character_id,
                             "profile_id": profile.profile_id, "profile_revision": profile.revision, "assets": [p["asset"] for p in packing["pages"]]},
                "calibration": settings.calibration.model_dump() | {"target_standing_height": target_height,
                    "target_standing_height_source": target_source, "profile_standing_height": profile.standing_height,
                    "standing_measurement_present_in_export": settings.calibration.standing_source_id in {i['source_id'] for i in items},
                    "observed_standing_height": (settings.calibration.standing_height_source_pixels*settings.calibration.scale*settings.calibration.corrective_scale if settings.calibration.standing_height_source_pixels else None),
                    "standing_unavailable_reason": None if settings.calibration.standing_height_source_pixels else "No standing frame was measured.",
                    "physical_height_metres": profile.physical_height_metres, "pixels_per_metre": px_m,
                    "physical_conversion_provenance": "measured standing pixels / profile physical height" if observed_height else "declared profile calibration; standing output not measured",
                    "reference_transform": (settings.calibration.reference_transform or profile.reference_transform).model_dump() if (settings.calibration.reference_transform or profile.reference_transform) else None,
                    "native_resolution": {"width": source.get("width"), "height": source.get("height")},
                    "master_resolution": {"width": source.get("master_width"), "height": source.get("master_height")},
                    "export_resolution": packing["frames"][0]["logical_size"],
                    "upscaled": settings.calibration.scale*settings.calibration.corrective_scale > 1},
                "timing": {"source_fps": source.get("source_fps"), "source_duration_seconds": source.get("duration_seconds"),
                           "frames": [i | {"output_index": n, "duration_seconds": d} for n, (i, d) in enumerate(zip(items, durations))],
                           "duration_seconds": sum(durations), "frame_count": len(items), "settings": settings.timing.model_dump(),
                           "uniform_playback": settings.timing.policy == "uniform", "preview_duration_ms": preview_durations},
                "packing": packing, "poses": settings.controls.model_dump() | {
                    "compatible_exit_frames": None, "compatible_exit_frames_unavailable_reason": "Confirm endpoint and adjacent-motion comparisons against named hubs."},
                "contacts": {"landmarks": points, "support_intervals": contacts, "initial_foot_positions": [p for p in points if p["output_index"] == 0 and p["name"] in {"left_foot", "right_foot"}],
                    "reference_speed_pixels_per_second": reference_speed,
                    "reference_speed_metres_per_second": reference_speed/px_m if px_m and reference_speed is not None else None,
                    "reference_speed_provenance": "support-foot image velocity; stationary-world-support assumption requires review" if gait_speeds else "annotated/authored root travel",
                    "reference_speed_interval": [0, len(items)-1], "reference_speed_elapsed_seconds": measured_elapsed,
                    "reference_speed_coordinate_space": "export_pixel_image" if gait_speeds else "export_pixel_world",
                    "reference_speed_status": "unchecked" if gait_speeds else ("passed" if reference_speed is not None else "unchecked"),
                    "unavailable_reason": None if reference_speed is not None else "Root travel was not measured; in-place gait speed requires support intervals or reference travel."},
                "interactions": {"events": events, "invalidated_markers": invalid, "requested_geometry": settings.guide.model_dump(),
                                 "observed_geometry": [p for p in points if p["name"] in {"ground", "ledge_corner", "ledge_top", "landing_floor"}]},
                "motion": {"policy": settings.motion.policy, "apply_authored_travel": settings.motion.policy == "authored_root" or (
                               settings.motion.policy == "preserve" and settings.controls.motion_mode == "in_place_gait" and bool(settings.motion.reference_travel)),
                           "root_offsets_note": "Consumer applies root_offsets only when apply_authored_travel is true; otherwise travel is already in the pixels (preserve) or the game positions the root (physics_controlled).",
                           "camera_mode": settings.controls.camera_mode,
                           "camera_offsets": camera, "root_offsets": roots, "render_to_logical": transforms, "tracking": tracking,
                           "trajectory_status": "resolved" if tracking["status"] == "passed" and all(r is not None for r in roots) else "unavailable"},
                "continuity": analysis["continuity"], "graph": analysis["graph"], "root_travel": analysis["root_travel"],
                "speed_contract": analysis["speed_contract"],
                "phases": phases, "provenance": {"generation": read_json(job / "generation.json", {}), "profile_snapshot": profile.model_dump(),
                    "source_processing": source.get("processing_settings"), "timestamp_provenance": source.get("timestamp_provenance"),
                    "workflow": settings.model_dump(), "unconfirmed_landmarks_excluded": sum(1 for p in settings.landmarks if not p.confirmed),
                    "export_settings": options.model_dump(),
                    "deviations": settings.deviations + ([f"Target standing height {target_height:g} px overrides profile {profile.standing_height:g} px: {settings.calibration.target_standing_height_provenance}"]
                                                         if settings.calibration.target_standing_height is not None else []),
                    "converted_from": read_json(job / "conversion.json"), "transparent_rgb": "zero where alpha is zero"}}
            drawn = analysis["speed_contract"].get("drawn_ground_speed_px_per_second")
            if drawn is not None:
                manifest["contacts"].update(
                    planted_support_median_speed_pixels_per_second=manifest["contacts"]["reference_speed_pixels_per_second"],
                    reference_speed_pixels_per_second=drawn,
                    reference_speed_metres_per_second=drawn/px_m if px_m else None,
                    reference_speed_provenance="cycle root travel: stride / cycle time (the drawn ground speed)",
                    reference_speed_coordinate_space="export_pixel_world", reference_speed_status="passed", unavailable_reason=None)
            write_json(stage / "animation.json", manifest)
            write_json(stage / "validation.json", validation)
            if options.export_phases:
                for phase in phases:
                    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", phase["name"])
                    target = stage / "phases" / safe_name
                    target.mkdir(parents=True, exist_ok=False)
                    a, b = phase["start_index"], phase["end_index"]+1
                    phase_manifest = json.loads(json.dumps(manifest))
                    phase_manifest["timing"]["frames"] = [f | {"output_index": n} for n, f in enumerate(manifest["timing"]["frames"][a:b])]
                    phase_manifest["timing"].update(frame_count=b-a, duration_seconds=sum(durations[a:b]), playback=phase["playback"])
                    phase_manifest["packing"] = pack_frames(frames[a:b], pivots[a:b], target, options.page_size, options.gutter)
                    phase_manifest["interactions"]["events"] = [e | {"output_index": e["output_index"]-a, "time_seconds": e["time_seconds"]-phase["start_seconds"]} for e in phase["events"]]
                    phase_manifest["motion"]["render_to_logical"] = transforms[a:b]
                    phase_manifest["motion"]["camera_offsets"] = [[v[0]-camera[a][0], v[1]-camera[a][1]] for v in camera[a:b]]
                    phase_manifest["motion"]["root_offsets"] = [[v[0]-roots[a][0], v[1]-roots[a][1]] if v is not None and roots[a] is not None else None for v in roots[a:b]]
                    phase_manifest["timing"]["settings"]["playback"] = phase["playback"]
                    phase_manifest["timing"]["preview_duration_ms"] = milliseconds(durations[a:b])
                    phase_manifest["contacts"]["landmarks"] = [p | {"output_index": p["output_index"]-a} for p in points if a <= p["output_index"] < b]
                    phase_manifest["contacts"]["initial_foot_positions"] = [p for p in phase_manifest["contacts"]["landmarks"] if p["output_index"] == 0 and p["name"] in {"left_foot", "right_foot"}]
                    phase_contacts = []
                    for contact in contacts:
                        interval = contact.get("interval")
                        if not interval or interval[0] >= b or interval[1] < a:
                            continue
                        lo, hi = max(interval[0], a), min(interval[1], b-1)
                        speeds = contact["pixels_per_frame"][lo-interval[0]:hi-interval[0]]
                        elapsed = sum(durations[lo:hi])
                        phase_contacts.append(contact | {"interval": [lo-a, hi-a], "pixels_per_frame": speeds,
                            "pixels_per_second": sum(speeds)/elapsed if elapsed else 0,
                            "start_item_id": items[lo]["item_id"], "end_item_id": items[hi]["item_id"]})
                    phase_manifest["contacts"]["support_intervals"] = phase_contacts
                    phase_roots = phase_manifest["motion"]["root_offsets"]
                    phase_elapsed = sum(durations[a:b-1])
                    phase_speed = (sum(float(np.linalg.norm(np.asarray(v)-u)) for u,v in zip(phase_roots, phase_roots[1:])) / phase_elapsed
                        if phase_elapsed and tracking["status"] == "passed" and all(r is not None for r in phase_roots) else None)
                    phase_manifest["contacts"].update(reference_speed_pixels_per_second=phase_speed,
                        reference_speed_metres_per_second=phase_speed/px_m if phase_speed is not None and px_m else None,
                        reference_speed_interval=[0, b-a-1], reference_speed_elapsed_seconds=phase_elapsed,
                        reference_speed_status="passed" if phase_speed is not None else "unchecked",
                        reference_speed_provenance="annotated/authored phase root travel",
                        unavailable_reason=None if phase_speed is not None else "Phase has insufficient root or timing observations.")
                    phase_manifest["calibration"]["standing_measurement_present_in_export"] = settings.calibration.standing_source_id in {i['source_id'] for i in items[a:b]}
                    phase_manifest["identity"]["assets"] = [p["asset"] for p in phase_manifest["packing"]["pages"]]
                    phase_manifest["interactions"]["observed_geometry"] = [p for p in phase_manifest["contacts"]["landmarks"] if p["name"] in {"ground", "ledge_corner", "ledge_top", "landing_floor"}]
                    phase_manifest["phases"] = []
                    from .continuity import speed_contract
                    phase_travel = phase_manifest["root_travel"]
                    phase_travel["steps"] = [st | {"from": st["from"]-a, "to": st["to"]-a} for st in manifest["root_travel"]["steps"]
                                             if a <= st["from"] and st["to"] < b and st["to"] > st["from"]]
                    phase_travel["complete"] = bool(phase_travel["steps"]) and all(st["forward_px"] is not None for st in phase_travel["steps"])
                    phase_travel["cycle"] = False
                    for key in ("total_forward_px", "total_forward_metres", "mean_speed_px_per_second", "mean_speed_metres_per_second"):
                        phase_travel[key] = None  # whole-clip totals do not describe a phase
                    phase_manifest["speed_contract"] = speed_contract(phase_travel)
                    phase_manifest["continuity"]["scope"] = "whole parent clip"
                    phase_manifest["graph"]["scope"] = "whole parent clip"
                    write_json(target / "animation.json", phase_manifest)
                    write_json(target / "validation.json", validation | {"phase": phase["name"], "parent_clip_id": job.name})
                    frames[a].save(target / "preview.webp", save_all=True, append_images=frames[a+1:b], lossless=True,
                                   duration=milliseconds(durations[a:b]), loop=0 if phase["playback"] == "loop" else 1)
            # Immutable export directories make publication a single atomic pointer.
            export_id = uuid.uuid4().hex[:16]
            final = job / "game_exports" / export_id
            final.parent.mkdir(exist_ok=True)
            destinations = [Path(r).expanduser().resolve() for r in dict.fromkeys(
                ([options.delivery_root] if options.delivery_root else []) + options.additional_delivery_roots + profile.delivery_roots)] if options.deliver else []
            deliveries = [d / "clips" / options.clip_name / export_id for d in destinations]
            if any(d.exists() for d in deliveries):
                raise ValueError("Delivery destination already exists.")
            # Build the uniform sheet before anything is published or delivered.
            sheet_stage = job / f".delivery-sheet-{uuid.uuid4().hex}"
            sheet_stage.mkdir()
            sheet_relative = profile.uniform_sheet_path.replace("\\", "/").format(
                character_id=profile.character_id, profile_id=profile.profile_id, clip_name=options.clip_name)
            if validation["status"] != "validated":
                sheet_relative = sheet_relative[:-4]+".draft.png"  # Drafts never replace a validated delivery sheet.
            sheet_folder, sheet_name = Path(sheet_relative).parent, Path(sheet_relative).name
            published, copied, sheets, replaced = False, [], [], []  # replaced: (target, backup or None)
            temporaries = []
            try:
                if destinations:
                    uniform_sheet(frames, pivots, sheet_stage, options)
                os.replace(stage, final)
                published = True
                for delivery in deliveries:
                    delivery.parent.mkdir(parents=True, exist_ok=True)
                    temporary = delivery.with_name(f".{delivery.name}-{uuid.uuid4().hex}.tmp")
                    temporaries.append(temporary)
                    shutil.copytree(final, temporary)
                    os.replace(temporary, delivery)
                    copied.append(delivery)
                for destination in destinations:
                    uniform = destination / sheet_folder
                    uniform.mkdir(parents=True, exist_ok=True)
                    target = uniform / sheet_name
                    temp_file = uniform / f".{sheet_name}-{uuid.uuid4().hex}.tmp"
                    temporaries.append(temp_file)
                    shutil.copy2(sheet_stage / "sprite_sheet.png", temp_file)
                    backup = None
                    if target.exists():
                        backup = uniform / f".{sheet_name}-{uuid.uuid4().hex}.bak"
                        os.replace(target, backup)
                    replaced.append((target, backup))
                    os.replace(temp_file, target)
                    sheets.append(str(target))
            except Exception:
                for target, backup in reversed(replaced):
                    try:  # keep restoring the other sheets even if one restore fails
                        if backup is not None:
                            os.replace(backup, target)
                        else:
                            target.unlink(missing_ok=True)
                    except OSError:
                        pass
                for delivery in copied:
                    shutil.rmtree(delivery, ignore_errors=True)
                if published:
                    shutil.rmtree(final, ignore_errors=True)
                raise
            finally:
                shutil.rmtree(sheet_stage, ignore_errors=True)
                for temporary in temporaries:
                    if temporary.is_dir():
                        shutil.rmtree(temporary, ignore_errors=True)
                    else:
                        temporary.unlink(missing_ok=True)
            for _, backup in replaced:
                if backup is not None:
                    backup.unlink(missing_ok=True)
            result = {"job_id": job.name, "export_id": export_id, "validation_status": validation["status"],
                      "asset_path": str(final), "animation_url": f"/jobs/{job.name}/game_exports/{export_id}/animation.json",
                      "validation_url": f"/jobs/{job.name}/game_exports/{export_id}/validation.json",
                      "preview_url": f"/jobs/{job.name}/game_exports/{export_id}/preview.webp",
                      "packing": packing, "duration_seconds": sum(durations), "frame_count": len(items), "deviations": settings.deviations}
            if copied:
                result.update(delivery_path=str(copied[-1]), delivery_paths=[str(d) for d in copied], uniform_sheet_paths=sheets)
            write_json(job / "game_export.json", result)
            return result
        finally:
            if stage.exists():
                shutil.rmtree(stage)


def milliseconds(durations):
    # Round cumulative boundaries, avoiding accumulating a per-frame timing error.
    edges = [0]+[round(sum(durations[:i+1])*1000) for i in range(len(durations))]
    values = [b-a for a, b in zip(edges, edges[1:])]
    if any(v < 1 for v in values):
        raise ValueError("WebP preview cannot represent a duration below one millisecond.")
    return values


def uniform_sheet(frames, pivots, directory, options):
    width, height = options.frame_width or frames[0].width, options.frame_height or frames[0].height
    if any(f.width > width or f.height > height for f in frames):
        raise ValueError("Uniform cells are smaller than the logical frame. Increase cells; calibration is never fitted.")
    rows = math.ceil(len(frames)/options.columns)
    if width*height*rows*options.columns > 64_000_000:
        raise ValueError("Uniform sheet exceeds 64 million pixels. Use packed atlas export.")
    sheet = Image.new("RGBA", (width*options.columns, height*rows))
    records = []
    for i, frame in enumerate(frames):
        x, y = i % options.columns*width, i // options.columns*height
        sheet.paste(frame, (x, y))
        records.append({"output_index": i, "page": 0, "atlas_rect": {"x": x, "y": y, "width": frame.width, "height": frame.height},
                        "trim_rect": {"x": 0, "y": 0, "width": frame.width, "height": frame.height},
                        "logical_size": {"width": frame.width, "height": frame.height}, "pivot": pivots[i], "empty": False})
    sheet.save(directory / "sprite_sheet.png")
    return {"mode": "uniform", "columns": options.columns, "cell_width": width, "cell_height": height,
            "pages": [{"page": 0, "asset": "sprite_sheet.png", "width": sheet.width, "height": sheet.height}],
            "frames": records, "stored_pixel_area": sum(f.width*f.height for f in frames), "page_pixel_area": sheet.width*sheet.height}


def guide_assets(job: Path) -> dict:
    import cv2
    settings, profile = load_workflow(job)
    items, source = selected_sources(job)
    items, durations = resolve_timing(settings, items, source)
    width, height = source.get("width", 768), source.get("height", 768)
    directory = job / "guide_layers" / uuid.uuid4().hex[:16]
    directory.mkdir(parents=True)
    scale = settings.calibration.scale*settings.calibration.corrective_scale
    ground = settings.guide.ground_y
    ledge = settings.guide.ledge
    if settings.guide.height_metres and ground is not None and profile.physical_height_metres:
        ledge_y = ground-settings.guide.height_metres*target_standing_height(settings, profile)[0]/profile.physical_height_metres/scale
    else:
        ledge_y = ledge.y if ledge else None
    tiers = []
    if ground is not None and profile.physical_height_metres:
        # Tier heights at the calibrated scale, in render pixels above the ground line.
        tiers = [(h, ground-h*target_standing_height(settings, profile)[0]/profile.physical_height_metres/scale)
                 for h in settings.guide.height_tiers_metres]
    coordinates = [(0, 0), (width, height)]
    coordinates.extend((0, y) for _, y in tiers)
    if ground is not None:
        coordinates.append((0, ground))
    if ledge is not None and ledge_y is not None:
        coordinates.append((ledge.x, ledge_y))
    coordinates.extend((p.x, p.y) for pose in settings.guide.poses.values() for p in pose.values())
    coordinates.extend((p.x, p.y) for p in settings.guide.trajectories.values())
    ox, oy = -math.floor(min(p[0] for p in coordinates)), -math.floor(min(p[1] for p in coordinates))
    width, height = math.ceil(max(p[0] for p in coordinates))+ox, math.ceil(max(p[1] for p in coordinates))+oy
    width, height = width+width%2, height+height%2  # Explicit transparent/even codec padding, no fitting.
    if width*height*len(items) > NATIVE_FRAME_BUDGET:
        raise ValueError("Authored guide exceeds the frame memory limit; reduce duration or explicitly change calibration.")
    assets = []
    canvases = []
    for n, item in enumerate(items):
        image = Image.new("RGBA", (width, height))
        draw = ImageDraw.Draw(image)
        if ground is not None:
            draw.line((0, ground+oy, width, ground+oy), fill=(20, 200, 255, 255), width=2)
        if ledge is not None and ledge_y is not None:
            draw.line((ledge.x+ox, height, ledge.x+ox, ledge_y+oy, width, ledge_y+oy), fill=(20, 200, 255, 255), width=2)
        for _, tier_y in tiers:
            for x in range(0, width, 16):
                draw.line((x, tier_y+oy, x+8, tier_y+oy), fill=(20, 200, 255, 160), width=1)
        pose = settings.guide.poses.get(item["item_id"], {})
        for a, b in [("root", "head"), ("root", "left_hand"), ("root", "right_hand"), ("root", "left_foot"), ("root", "right_foot")]:
            if a in pose and b in pose:
                draw.line((pose[a].x+ox, pose[a].y+oy, pose[b].x+ox, pose[b].y+oy), fill=(255, 80, 180, 255), width=3)
        trajectory = settings.guide.trajectories.get(item["item_id"])
        if trajectory:
            draw.ellipse((trajectory.x+ox-4, trajectory.y+oy-4, trajectory.x+ox+4, trajectory.y+oy+4), fill=(255, 240, 20, 255))
        for polygon in settings.guide.masks.get(item["item_id"], []):
            if len(polygon) >= 3:  # Editable masks erase guide pixels only; character art is a separate layer.
                draw.polygon([(p.x+ox, p.y+oy) for p in polygon], fill=(0, 0, 0, 0))
        name = f"guide_{n:03d}.png"
        image.save(directory / name)
        assets.append(f"/jobs/{job.name}/guide_layers/{directory.name}/{name}")
        background = Image.new("RGBA", image.size, (128, 128, 128, 255))
        background.alpha_composite(image)
        canvases.append(np.asarray(background.convert("RGB")))
    video_path = directory / "guide.mp4"
    rate = settings.timing.fps
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), rate, (width, height))
    if not writer.isOpened():
        raise ValueError("The local video encoder could not create the authored guide clip; PNG layers remain available.")
    try:
        boundaries = [0]+[round(sum(durations[:i+1])*rate) for i in range(len(durations))]
        for n, canvas in enumerate(canvases):
            for _ in range(boundaries[n+1]-boundaries[n]):
                writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    write_json(directory / "guide.json", {"settings": settings.guide.model_dump(), "layers": assets, "separate_from_character": True,
                                           "render_to_guide": {"scale": 1, "translation": [ox, oy]}, "canvas_dimensions": [width, height],
                                           "height_to_standing_ratio": settings.guide.height_metres/profile.physical_height_metres if settings.guide.height_metres and profile.physical_height_metres else None,
                                           "height_tiers": [{"metres": h, "render_y": y, "height_to_standing_ratio": h/profile.physical_height_metres} for h, y in tiers]})
    return {"layers": assets, "video_path": str(video_path), "video_url": f"/jobs/{job.name}/guide_layers/{directory.name}/guide.mp4",
            "metadata_url": f"/jobs/{job.name}/guide_layers/{directory.name}/guide.json",
            "duration_seconds": sum(durations), "fps": rate,
            "control_strength": "Authored geometry/pose guide; provider interpretation still requires visual review."}


def landmark_proposals(job):
    items, _ = selected_sources(job)
    proposals, contact_candidates = [], []
    for item in items:
        with Image.open(job / item["url"]) as image:
            box = image.convert("RGBA").getchannel("A").getbbox()
        if box:
            x0, y0, x1, y1 = box
            for name, x, y in [("head", (x0+x1)/2, y0), ("root", (x0+x1)/2, y1), ("ground", (x0+x1)/2, y1)]:
                proposals.append({"item_id": item["item_id"], "name": name, "position": {"x": x, "y": y},
                                  "coordinate_space": "render", "provenance": "alpha-bounds proposal; anatomy unverified", "confidence": .25, "confirmed": False})
            contact_candidates.append({"item_id": item["item_id"], "position": {"x": (x0+x1)/2, "y": y1},
                "name": "possible_ground_contact", "anatomy": None, "coordinate_space": "render", "confidence": .1,
                "confirmed": False, "reason": "Lowest visible boundary only; ground, support and anatomical identity require manual confirmation."})
    return {"proposals": proposals, "contact_candidates": contact_candidates, "requires_user_acceptance": True}
