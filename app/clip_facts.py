"""Facts about an exported clip that every engine writer reads the same way.

Every writer, such as the engine-agnostic character bundle, takes these from a clip's game export manifest (animation.json),
so a ground line, a contact or a takeoff means the same thing in either.

Frame indices here are the manifest's output indices (one per exported frame,
each with its own duration); writers that resample to a uniform rate map them
with uniform_ticks()."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import game_workflow as game
from .subjects import is_body

AIRBORNE_PX = 6  # feet this far above the ground line count as off the ground
RECOVERY_SECONDS = .25  # recovery: this long after landing
FEET = ("left_foot", "right_foot")
HANDS = ("left_hand", "right_hand")


def loop_name(job: Path, job_id: str, names: dict[str, str]) -> str:
    if job_id in names:
        return names[job_id]
    manifest, _ = game.linked_manifest(job, job_id)
    return ((manifest or {}).get("identity") or {}).get("clip_name") or job_id


def hub_handover(job: Path, side: str, settings, names: dict[str, str], clip_frame: int) -> dict | None:
    """The neighbouring loop's frame at the clip's entry or exit hub, from the linked clips."""
    linked = settings.continuity.linked_job_ids
    hub = settings.controls.entry_hub if side == "entry" else settings.controls.exit_hub
    if not linked or not hub:
        return None
    job_id = linked[0] if side == "entry" else linked[-1]
    clip = job.parent / job_id
    items, _ = game.selected_sources(clip)
    manifest, _ = game.linked_manifest(job, job_id)
    phase = game.hub_window((manifest or {}).get("graph") or {}, hub, clip, items)
    if phase is None:
        return None
    return {"action": loop_name(job, job_id, names), "frame": clip_frame, "phase": int(phase), "hub": hub,
            "loop_frame_count": len(items), "job_id": job_id}


def uniform_ticks(durations, fps: float) -> list[int]:
    """Whole ticks of 1/fps s per frame. Cumulative boundaries are rounded, so the
    total stays within half a tick of the clip's duration; a frame shorter than
    the rate allows gets no tick (it is skipped, not stretched). Halves round up: exports give
    the first frame half a source step, which puts every boundary of a native-rate clip on
    a half tick, and round()'s half-to-even would alternate 0 and 2 ticks there."""
    edges = [0]+[math.floor(t*fps+.5+1e-9) for t in np.cumsum([float(d) for d in durations])]
    ticks = [b-a for a, b in zip(edges, edges[1:])]
    if ticks and not any(ticks):
        ticks[0] = 1  # a clip shorter than half a tick still shows its first frame
    return ticks


def tick_starts(ticks: list[int]) -> list[int]:
    """Uniform frame at which each source frame starts (its first tick)."""
    return [int(v) for v in np.cumsum([0]+ticks[:-1])]


def durations(manifest: dict) -> list[float]:
    return [float(t["duration_seconds"]) for t in manifest["timing"]["frames"]]


def ground_y(manifest: dict) -> float:
    """Ground line in logical pixels: calibration.anchor placed by frame 0's render-to-logical
    transform. Without an anchor, the first visible frame's pivot (the export's own fallback)."""
    anchor = (manifest.get("calibration") or {}).get("anchor")
    transforms = (manifest.get("motion") or {}).get("render_to_logical") or []
    if anchor is not None and transforms:
        t = transforms[0]
        return float(anchor["y"]*t["raster_scale"][1]+t["translation"][1])
    first = next(f for f in manifest["packing"]["frames"] if not f.get("empty"))
    return float(first["pivot"]["y"])


def camera_offsets(manifest: dict) -> list[list[float]]:
    """Camera travel per frame relative to frame 0, from the resolved manifest
    (authored, manual or estimated tracking). A fixed camera is all zeros."""
    count = len(manifest["timing"]["frames"])
    offsets = (manifest.get("motion") or {}).get("camera_offsets") or []
    if len(offsets) != count:
        return [[0., 0.] for _ in range(count)]
    x0, y0 = offsets[0]
    return [[float(x-x0), float(y-y0)] for x, y in offsets]


def frame_camera_offsets(manifest: dict) -> list[list[float]]:
    """Camera travel not already placed in the logical frames' pixels. Exports paste each
    frame at its camera offset (render_to_logical camera_compensation), so frame pixels are
    world pixels and this is zero; a consumer adds it to frame pixels to get world pixels."""
    travel = camera_offsets(manifest)
    transforms = (manifest.get("motion") or {}).get("render_to_logical") or []
    if len(transforms) != len(travel):
        return travel
    placed = [t.get("camera_compensation") or [0., 0.] for t in transforms]
    return [[c[0]-p[0]+placed[0][0], c[1]-p[1]+placed[0][1]] for c, p in zip(travel, placed)]


def contact_starts(manifest: dict) -> dict[str, list[int]]:
    """Frames where each foot is set down: every support interval's start, and the start of
    every run of consecutive confirmed foot landmarks (contacts are marked over the whole
    planted interval). Sorted, so the first entry is the foot's first contact."""
    contacts = manifest.get("contacts") or {}
    result = {}
    for foot in FEET:
        marked = sorted({p["output_index"] for p in contacts.get("landmarks", [])
                         if p.get("name") == foot and p.get("output_index") is not None})
        starts = {n for n in marked if n-1 not in marked}
        starts |= {s["interval"][0] for s in contacts.get("support_intervals", [])
                   if s.get("anatomy") == foot and s.get("interval")}
        result[foot] = sorted(starts)
    return result


def has_feet(manifest: dict) -> bool:
    """False for a clip made of a vehicle, an object or an effect (app.subjects)."""
    made = (manifest.get("provenance") or {}).get("source_processing") or {}
    return is_body(made.get("subject") or "character")


def airborne(frames: list[dict], ground: float, frame_seconds=1/24) -> dict:
    """Takeoff, apex, landing and recovery frames from the feet's height above the ground line.

    frames are packing frames (trim_rect, empty); frame_seconds is one duration for a uniform
    clip or one per frame. Empty when the feet never leave the ground."""
    bottoms = np.array([(f["trim_rect"]["y"]+f["trim_rect"]["height"]) if not f.get("empty") else ground for f in frames], float)
    up = bottoms < ground-AIRBORNE_PX
    if not up.any():
        return {}
    takeoff = int(np.argmax(up))
    landing = takeoff+int(np.argmax(~up[takeoff:])) if (~up[takeoff:]).any() else len(frames)-1
    apex = int(takeoff+np.argmin(bottoms[takeoff:landing+1]))
    if np.isscalar(frame_seconds):
        recovery = landing+round(RECOVERY_SECONDS/float(frame_seconds))
    else:
        starts = np.cumsum([0.]+[float(d) for d in frame_seconds[:-1]])
        recovery = landing+int(np.argmin(np.abs(starts[landing:]-(starts[landing]+RECOVERY_SECONDS))))
    return {"takeoff_frame": takeoff, "apex_frame": apex, "landing_frame": landing,
            "recovery_frame": min(len(frames)-1, recovery)}


def _state_event_names(template_state) -> set[str]:
    if template_state is None:
        return set()
    events = template_state.get("events") if isinstance(template_state, dict) else getattr(template_state, "events", None)
    return {e if isinstance(e, str) else (e.get("name") if isinstance(e, dict) else getattr(e, "name", None)) for e in events or []} - {None}


def derived_events(manifest: dict, template_state=None) -> list[dict]:
    """Key moments of a clip, by output frame: a footstep at every contact, takeoff/apex/
    landing/recovery for one-shot airborne clips, grip and release from hand supports (or,
    without them, the first and last frame with a ledge_* landmark), plus authored events.

    A ship that bobs or a coin that spins has no feet to take off with, so only a body gets those four.
    template_state (a controller template state with an `events` list of names) keeps only the
    derived events that state asks for; authored events are always kept."""
    seconds = durations(manifest)
    starts = np.cumsum([0.]+seconds[:-1])
    last = len(seconds)-1

    def event(name, frame, source, anatomy=None):
        frame = min(int(frame), last)
        return {"name": name, "frame": frame, "time_seconds": float(starts[frame]), "anatomy": anatomy, "source": source}

    events = [event("footstep", n, "contacts", foot) for foot, frames in contact_starts(manifest).items() for n in frames]
    if (manifest["timing"].get("settings") or {}).get("playback") != "loop" and has_feet(manifest):
        moments = airborne(manifest["packing"]["frames"], ground_y(manifest), seconds)
        events += [event(key.removesuffix("_frame"), frame, "airborne") for key, frame in moments.items()]
    contacts = manifest.get("contacts") or {}
    grips = [s for s in contacts.get("support_intervals", []) if s.get("anatomy") in HANDS and s.get("interval")]
    for support in grips:
        events += [event("grip", support["interval"][0], "support", support["anatomy"]),
                   event("release", support["interval"][1], "support", support["anatomy"])]
    ledge = sorted(p["output_index"] for p in contacts.get("landmarks", []) if str(p.get("name", "")).startswith("ledge_"))
    if not grips and ledge:
        events += [event("grip", ledge[0], "ledge_landmarks"), event("release", ledge[-1], "ledge_landmarks")]
    wanted = _state_event_names(template_state)
    if wanted:
        events = [e for e in events if e["name"] in wanted]
    for authored in (manifest.get("interactions") or {}).get("events", []):
        events.append(event(authored["name"], authored["output_index"], "authored", authored.get("anatomy"))
                      | {"event_id": authored.get("event_id"), "data": authored.get("data") or {}})
    return sorted(events, key=lambda e: (e["frame"], e["name"]))
