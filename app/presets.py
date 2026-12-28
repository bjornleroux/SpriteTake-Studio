from __future__ import annotations

import json
import os
import threading
import uuid
from copy import deepcopy
from pathlib import Path

from .subjects import NOUNS

ROOT = Path(__file__).resolve().parents[1]
CUSTOM_PRESETS_PATH = ROOT / "data" / "custom_prompt_presets.json"
_LOCK = threading.Lock()


def _preset(
    preset_id: str,
    name: str,
    group: str,
    prompt: str,
    ending_behavior: str,
    orientation: str,
    video_frames: int,
    sprite_frames: int,
    fps: float,
) -> dict:
    return {
        "id": preset_id,
        "name": name,
        "group": group,
        "prompt": prompt,
        "ending_behavior": ending_behavior,
        "orientation": orientation,
        "recommendations": {
            "video_frames": video_frames,
            "frame_count": sprite_frames,
            "fps": fps,
        },
        "built_in": True,
    }


BUILT_IN_PRESETS = [
    _preset(
        "idle", "Idle", "Idle", "The character stands still, relaxed and calm, taking slow, even breaths. Only the shoulders and arms move with each breath, rising and falling very slightly, while hair and loose clothing drift softly. The legs, hips and feet hold exactly the stance in the picture and the head stays at the same height.",
        "loop", "Match the intended in-game facing direction", 124, 12, 8,
    ),
    _preset(
        "walk_left", "Walk left", "Ground movement", "In strict left-facing side profile, the character performs one complete walk cycle in place. The left and right legs alternate through contact, passing, lift, and reach poses; the arms swing opposite the legs, the torso has a restrained vertical bob, and both feet repeatedly meet the same ground line.",
        "loop", "Start with a left-facing side-profile image", 124, 12, 10,
    ),
    _preset(
        "walk_right", "Walk right", "Ground movement", "In strict right-facing side profile, the character performs one complete walk cycle in place. The left and right legs alternate through contact, passing, lift, and reach poses; the arms swing opposite the legs, the torso has a restrained vertical bob, and both feet repeatedly meet the same ground line.",
        "loop", "Start with a right-facing side-profile image", 124, 12, 10,
    ),
    _preset(
        "run_left", "Run left", "Ground movement", "In strict left-facing side profile, the character performs one energetic run cycle in place. The body leans slightly forward, the legs alternate through drive, airborne, reach, and contact poses, the arms pump opposite the legs, and a clear airborne interval separates the foot contacts while the character stays centered.",
        "loop", "Start with a left-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "run_right", "Run right", "Ground movement", "In strict right-facing side profile, the character performs one energetic run cycle in place. The body leans slightly forward, the legs alternate through drive, airborne, reach, and contact poses, the arms pump opposite the legs, and a clear airborne interval separates the foot contacts while the character stays centered.",
        "loop", "Start with a right-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "jump_in_place", "Jump in place", "Air movement", "The character bends at the knees into a clear anticipation pose, pushes upward with both feet, rises into the air, reaches a readable apex with the legs tucked slightly, descends, lands on the same ground position with bent knees, then settles back into the starting stance.",
        "return", "Any full-body orientation", 124, 12, 12,
    ),
    _preset(
        "walking_jump_left", "Walking jump left", "Air movement", "In strict left-facing side profile, the character begins from a walking stride, plants the leading foot, compresses into anticipation, jumps forward in a compact arc, passes through a clear airborne pose, lands left foot then right foot on the same visual ground line, and recovers into a walking stance while remaining centered in frame.",
        "return", "Start with a left-facing side-profile image", 192, 16, 12,
    ),
    _preset(
        "walking_jump_right", "Walking jump right", "Air movement", "In strict right-facing side profile, the character begins from a walking stride, plants the leading foot, compresses into anticipation, jumps forward in a compact arc, passes through a clear airborne pose, lands right foot then left foot on the same visual ground line, and recovers into a walking stance while remaining centered in frame.",
        "return", "Start with a right-facing side-profile image", 192, 16, 12,
    ),
    _preset(
        "running_jump_left", "Running jump left", "Air movement", "In strict left-facing side profile, the character enters a powerful running stride, drives off the rear foot, extends into a fast forward leap, reaches a strong airborne silhouette, brings the leading leg forward for landing, absorbs the impact with bent knees, and recovers into a running-ready stance while remaining centered.",
        "return", "Start with a left-facing side-profile image", 192, 16, 12,
    ),
    _preset(
        "running_jump_right", "Running jump right", "Air movement", "In strict right-facing side profile, the character enters a powerful running stride, drives off the rear foot, extends into a fast forward leap, reaches a strong airborne silhouette, brings the leading leg forward for landing, absorbs the impact with bent knees, and recovers into a running-ready stance while remaining centered.",
        "return", "Start with a right-facing side-profile image", 192, 16, 12,
    ),
    _preset(
        "fall_left", "Fall left", "Air movement", "In strict left-facing side profile, the character is already airborne and falls downward with no jump takeoff. The body and loose clothing lift subtly from the downward motion, the arms and legs react naturally to gravity, and the character finishes in a clear descending pose without landing or returning to the start.",
        "hold", "Start with a left-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "fall_right", "Fall right", "Air movement", "In strict right-facing side profile, the character is already airborne and falls downward with no jump takeoff. The body and loose clothing lift subtly from the downward motion, the arms and legs react naturally to gravity, and the character finishes in a clear descending pose without landing or returning to the start.",
        "hold", "Start with a right-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "land_left", "Land left", "Air movement", "In strict left-facing side profile, the character drops a short distance, contacts the ground with both feet, compresses deeply through the knees and hips to absorb the impact, lets the arms counterbalance the force, then finishes in a stable low landing pose on the same ground line.",
        "hold", "Start with a left-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "land_right", "Land right", "Air movement", "In strict right-facing side profile, the character drops a short distance, contacts the ground with both feet, compresses deeply through the knees and hips to absorb the impact, lets the arms counterbalance the force, then finishes in a stable low landing pose on the same ground line.",
        "hold", "Start with a right-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "attack_left", "Attack left", "Combat and reactions", "In strict left-facing side profile, the character draws back into a brief anticipation, steps or shifts weight forward, performs one fast readable close-range attack toward the left with a strong extended key pose, follows through without adding a weapon or effect not present in the reference, then recovers to the original ready stance.",
        "return", "Start with a left-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "attack_right", "Attack right", "Combat and reactions", "In strict right-facing side profile, the character draws back into a brief anticipation, steps or shifts weight forward, performs one fast readable close-range attack toward the right with a strong extended key pose, follows through without adding a weapon or effect not present in the reference, then recovers to the original ready stance.",
        "return", "Start with a right-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "hit_left", "Hit reaction left", "Combat and reactions", "In strict left-facing side profile, the character receives a single invisible impact from the left-front direction. The torso snaps back, the head and shoulders lag slightly, the arms react defensively, the knees flex to retain balance, then the character settles back into the original ready stance without falling or changing position.",
        "return", "Start with a left-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "hit_right", "Hit reaction right", "Combat and reactions", "In strict right-facing side profile, the character receives a single invisible impact from the right-front direction. The torso snaps back, the head and shoulders lag slightly, the arms react defensively, the knees flex to retain balance, then the character settles back into the original ready stance without falling or changing position.",
        "return", "Start with a right-facing side-profile image", 124, 12, 12,
    ),
    _preset(
        "death_left", "Death left", "Combat and reactions", "In strict left-facing side profile, the character suffers a decisive invisible impact, loses balance, buckles through the knees, collapses toward the ground in a clear readable sequence, and comes fully to rest in a stable final pose. The character remains motionless in that final pose and does not stand back up.",
        "hold", "Start with a left-facing side-profile image", 192, 16, 12,
    ),
    _preset(
        "death_right", "Death right", "Combat and reactions", "In strict right-facing side profile, the character suffers a decisive invisible impact, loses balance, buckles through the knees, collapses toward the ground in a clear readable sequence, and comes fully to rest in a stable final pose. The character remains motionless in that final pose and does not stand back up.",
        "hold", "Start with a right-facing side-profile image", 192, 16, 12,
    ),
]


FACES = {"left": "Start with a left-facing side-profile image", "right": "Start with a right-facing side-profile image"}
AS_IN_GAME = "Match the intended in-game facing direction"
ONE_VIEW = "One clear picture, seen the way your game shows it"


def _for(kind: str, preset_id: str, name: str, group: str, prompt: str, ending: str, room: str = "auto", side: str = "",
         orientation: str = "", video_frames: int = 124, sprite_frames: int = 12, fps: float = 12, centred: bool = False) -> dict:
    """A preset for anything but a character. {subject} is what the user calls it, or the kind's own word. centred: off the ground."""
    return _preset(f"{kind}_{preset_id}", name, group, prompt, ending, orientation or FACES.get(side) or (AS_IN_GAME if kind in ("creature", "vehicle") else ONE_VIEW),
                   video_frames, sprite_frames, fps) | {"subject": kind, "room": room} | ({"centred": True} if centred else {})


def _both_ways(kind: str, preset_id: str, name: str, group: str, prompt: str, ending: str, **more) -> list[dict]:
    return [_for(kind, f"{preset_id}_{side}", f"{name} {side}", group, prompt.replace("{side}", side), ending, side=side, **more)
            for side in ("left", "right")]


BUILT_IN_PRESETS += [
    _for("creature", "idle", "Idle", "Idle",
         "The {subject} rests in its own natural stance and stays alive and calm: it breathes slowly, sways a little and its weight settles, while it keeps its place and its facing direction.",
         "loop", fps=8),
    *_both_ways("creature", "walk", "Walk", "Movement",
         "In strict {side}-facing side profile, the {subject} walks with the natural gait of its kind, in place as if on a treadmill. Its steps follow each other evenly, its body sways gently with them, and it stays in the centre of the frame.",
         "loop", fps=10),
    *_both_ways("creature", "run", "Run", "Movement",
         "In strict {side}-facing side profile, the {subject} runs at full speed with the natural gait of its kind, in place as if on a treadmill. Its body stretches and gathers with every stride, and it stays in the centre of the frame.",
         "loop"),
    *_both_ways("creature", "fly", "Fly", "Movement",
         "In strict {side}-facing side profile, the {subject} flies in place with full, even wing beats. Its body lifts a little on every downstroke and sinks a little on every upstroke, and it stays in the centre of the frame.",
         "loop", room="some", centred=True),
    *_both_ways("creature", "attack", "Attack", "Combat and reactions",
         "In strict {side}-facing side profile, the {subject} draws back for a moment, then lunges towards the {side} in one fast, readable attack, follows through, and settles back into the stance it started in.",
         "return", room="some"),
    _for("creature", "hurt", "Hurt", "Combat and reactions",
         "The {subject} takes one invisible hit: its whole body flinches away from it, it steadies itself, and it settles back into the stance it started in.",
         "return"),
    _for("creature", "death", "Death", "Combat and reactions",
         "The {subject} takes one decisive invisible hit, loses its balance, sinks to the ground in a clear, readable fall and comes fully to rest, lying still.",
         "hold", video_frames=192, sprite_frames=16),

    _for("vehicle", "hover", "Hover", "Flying",
         "The {subject} hovers in place: it drifts gently up and down, tilts by a few degrees and levels out again, while its engine runs with a steady glow.",
         "loop", fps=10),
    *_both_ways("vehicle", "fly", "Fly", "Flying",
         "In strict {side}-facing side view, the {subject} flies at full speed towards the {side} in place, held at the centre of the frame. Its engine burns at full power with an even, flickering exhaust, and the whole {subject} trembles lightly with the speed.",
         "loop"),
    _for("vehicle", "roll", "Barrel roll", "Flying",
         "The {subject} rolls once around its long axis in one smooth turn, showing its underside and then its top, and levels out exactly as it started.",
         "return", sprite_frames=16),
    *_both_ways("vehicle", "drive", "Drive", "Driving",
         "In strict {side}-facing side view, the {subject} drives towards the {side} in place, as if on a rolling road, held at the centre of the frame. Its wheels turn at an even speed and the whole {subject} rocks lightly on them.",
         "loop"),
    *_both_ways("vehicle", "fire", "Fire", "Combat",
         "In strict {side}-facing side view, the {subject} fires one shot towards the {side}: a short, bright flash at the end of its gun, the whole vehicle kicks back a little, the flash is gone, and it settles where it started.",
         "return", room="some"),
    _for("vehicle", "hit", "Take a hit", "Combat",
         "The {subject} takes one hit: it jolts sideways, a burst of sparks flies from the spot and dies away, and it steadies itself where it started.",
         "return", room="some"),
    _for("vehicle", "destroyed", "Blow up", "Combat",
         "The {subject} blows up where it is: within the first half second a bright flash tears through it, it breaks into large pieces that fly a short way outward and tumble, a compact fireball swells to about twice the length of the {subject} and turns into dark smoke that curls in the same place, and everything thins out and clears, leaving only the plain backdrop.",
         "vanish", room="lots", sprite_frames=16, fps=14),

    # "return" makes one even turn, which still loops; "loop" made several uneven ones. Rendered side by side:
    # "side" for "edge" turned a coin twice, and "thin edge" flattened a crate into a panel.
    _for("object", "spin", "Spin", "Pickups",
         "The {subject} makes exactly one slow, even turn around its upright axis: from its front to its edge, on to its back, to its other edge, and round to its front again, staying upright on the same spot.",
         "return", room="little", sprite_frames=16, orientation="Start with a front-facing image"),
    _for("object", "float", "Float", "Pickups",
         "The {subject} floats in place, drifting slowly up and down in one smooth, even rhythm while it keeps facing the same way.",
         "loop", fps=10),
    _for("object", "shine", "Shine", "Pickups",
         "Bright glints of light sweep slowly across the {subject}, one after another in an even rhythm, while the {subject} keeps its place and its angle.",
         "loop", room="little"),
    _for("object", "bounce", "Bounce", "Movement",
         "The {subject} bounces steadily on the spot: it drops, squashes a little where it lands, springs back up to the same height and slows down at the top, in one even rhythm.",
         "loop"),
    _for("object", "shake", "Shake", "Movement",
         "The {subject} rattles quickly from side to side as if something inside wants to get out, calms down, and stands still where it started.",
         "return"),
    _for("object", "open", "Open", "Changes",
         "The {subject} opens in one smooth movement until it is fully open, and stays open.",
         "hold"),
    _for("object", "break", "Break apart", "Changes",
         "The {subject} cracks, bursts apart into many pieces that fly outward and drop, and the pieces come to rest and lie still.",
         "hold", room="lots", sprite_frames=16),

    _for("effect", "explosion", "Explosion", "One burst",
         "The {subject} explodes where it is, and everything in the explosion has the same art style as the {subject}: within the first half second a white flash swallows it, a small, round fireball in orange and yellow swells to about twice the height of the {subject} and stops growing there, fragments and sparks fly a short way out and slow down, the fire turns into a round cloud of dark smoke in the same place, and the cloud shrinks, thins out and clears, leaving only the plain backdrop.",
         "vanish", room="lots", sprite_frames=16, fps=14),
    _for("effect", "impact", "Impact", "One burst",
         "The {subject} strikes at one point: a sharp, bright flash spreads into a star of sparks that fly outward, slow down, shrink and go out.",
         "vanish", room="lots", fps=16),
    _for("effect", "smoke", "Smoke puff", "One burst",
         "The {subject} disappears in a thick puff of smoke that swells outward, rolls slowly, grows thinner and clears, leaving only the plain backdrop.",
         "vanish", room="lots"),
    _for("effect", "magic", "Magic burst", "One burst",
         "The {subject} glows brighter and brighter, then bursts into a ring of coloured light and sparkles that spreads outward, twinkles and fades away.",
         "vanish", room="lots", sprite_frames=16),
    _for("effect", "splash", "Splash", "One burst",
         "The {subject} bursts into a splash: water shoots up and outward in a crown, breaks into drops, and the drops fall away, leaving only the plain backdrop.",
         "vanish", room="lots"),
    _for("effect", "burn", "Burn", "Keeps going",
         "The {subject} burns steadily in place: the flames lick upward, flicker and curl, and small sparks rise from them and go out.",
         "loop", room="some"),
    _for("effect", "pulse", "Pulse", "Keeps going",
         "The {subject} pulses with energy in place: its glow swells and softens again in one even rhythm.",
         "loop", room="some"),
    *_both_ways("effect", "travel", "Fly", "Keeps going",
         "In side view, the {subject} flies towards the {side} in place, held at the centre of the frame, and its trail streams out behind it, flickering evenly.",
         "loop", room="some"),
]
for _built_in in BUILT_IN_PRESETS:
    _built_in.setdefault("subject", "character")


def _shown(preset: dict) -> dict:
    """A preset as the page and agents get it: the prompt ready to use, and how it reads with a name of its own."""
    if "{subject}" not in preset["prompt"]:
        return preset
    return preset | {"template": preset["prompt"], "prompt": preset["prompt"].replace("{subject}", NOUNS[preset["subject"]])}


def _read_custom() -> list[dict]:
    if not CUSTOM_PRESETS_PATH.is_file():
        return []
    try:
        value = json.loads(CUSTOM_PRESETS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return value if isinstance(value, list) else []


def _write_custom(presets: list[dict]) -> None:
    CUSTOM_PRESETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = CUSTOM_PRESETS_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(presets, indent=2), encoding="utf-8")
    os.replace(temporary, CUSTOM_PRESETS_PATH)


def list_presets() -> list[dict]:
    with _LOCK:
        return deepcopy([_shown(preset) for preset in BUILT_IN_PRESETS] + _read_custom())


def create_custom_preset(data: dict) -> dict:
    with _LOCK:
        presets = _read_custom()
        preset = deepcopy(data)
        preset.update(id=f"custom_{uuid.uuid4().hex[:12]}", built_in=False)
        presets.append(preset)
        _write_custom(presets)
        return deepcopy(preset)


def update_custom_preset(preset_id: str, data: dict) -> dict:
    with _LOCK:
        presets = _read_custom()
        for index, current in enumerate(presets):
            if current.get("id") == preset_id:
                updated = deepcopy(data)
                updated.update(id=preset_id, built_in=False)
                presets[index] = updated
                _write_custom(presets)
                return deepcopy(updated)
    raise KeyError(preset_id)


def delete_custom_preset(preset_id: str) -> None:
    with _LOCK:
        presets = _read_custom()
        remaining = [preset for preset in presets if preset.get("id") != preset_id]
        if len(remaining) == len(presets):
            raise KeyError(preset_id)
        _write_custom(remaining)
