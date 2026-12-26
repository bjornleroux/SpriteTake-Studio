"""Pose guides for transitions between two existing clips.

A transition between two cyclic motions (walk to run, flap to glide) is hard
to generate from its two endpoints alone: the model has to invent the change
of rhythm and tends to wander. The two clips already contain the motion on
either side, so the guide is built from them: the outgoing clip from its
hand-over frame, cut over to the incoming clip at the pair of frames whose
silhouettes match best, ending on the incoming clip's hand-over frame. H3
takes that sequence as its motion reference. Nothing here is specific to people.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import continuity as cont
from . import game_workflow as game

GUIDE_FPS = 24


def clip_frames(job: Path, source_id: str | None = None, hub: str | None = None):
    """Logical frames, pivots, loop flag and hand-over index of a calibrated clip."""
    settings, _ = game.load_workflow(job)
    items, source = game.selected_sources(job)
    items, _ = game.resolve_timing(settings, items, source)
    measuring = settings.model_copy(deep=True)
    measuring.motion.policy = "preserve"
    measuring.motion.reference_travel = {}
    frames, _, pivots, *_ = game.logical_frames(job, measuring, items)
    index = None
    if source_id is not None:
        index = next((n for n, item in enumerate(items) if item["source_id"] == source_id), None)
    if index is None and hub:
        manifest, _ = game.linked_manifest(job, job.name)
        index = game.hub_window((manifest or {}).get("graph") or {}, hub, job, items)
    return frames, pivots, settings.timing.playback == "loop", index


def _forward(count: int, start: int, loop: bool, cycles: int = 1) -> list[int]:
    """Indices from `start` onward for `cycles` cycles (or to the end of a one-shot clip)."""
    return [(start+k) % count for k in range(count*cycles)] if loop else list(range(start, count))


def _backward(count: int, end: int, loop: bool, cycles: int = 1) -> list[int]:
    """Indices leading up to and including `end` for `cycles` cycles (or from the start)."""
    total = count*cycles
    return [(end-total+1+k) % count for k in range(total)] if loop else list(range(0, end+1))


def plan_cut(out_frames, out_pivots, out_loop, out_index, in_frames, in_pivots, in_loop, in_index, target_frames: int) -> dict:
    """Choose where the outgoing sequence hands over to the incoming one. Loops repeat
    as many cycles as a long guide (e.g. a 5 s motion reference) needs."""
    cycles_out = max(1, -(-target_frames//max(1, len(out_frames))))
    cycles_in = max(1, -(-target_frames//max(1, len(in_frames))))
    a = _forward(len(out_frames), out_index, out_loop, cycles_out)
    b = _backward(len(in_frames), in_index, in_loop, cycles_in)
    # Pose similarity between every outgoing and incoming source frame.
    change = cont.silhouette_change(cont.silhouette_matrix(list(out_frames)+list(in_frames), list(out_pivots)+list(in_pivots)))
    offset = len(out_frames)
    best = None
    for i in range(1, len(a)):            # keep at least one outgoing step
        for j in range(0, len(b)-1):      # and at least one incoming step
            length = (i+1)+(len(b)-1-j)
            # Best-matching poses, total length near the target, and the change near the
            # middle so the model sees both motions before and after it.
            balance = abs((i+1)-length/2)/max(1, length)
            score = change[a[i], offset+b[j]]+.5*abs(length-target_frames)/max(1, target_frames)+.6*balance
            if best is None or score < best[0]:
                best = (score, i, j, length)
    if best is None:
        raise ValueError("The clips are too short to build a guide between them.")
    _, i, j, length = best
    return {"outgoing": a[:i+1], "incoming": b[j+1:], "cut_match": float(change[a[i], offset+b[j]]), "frames": length,
            "outgoing_cut_frame": a[i], "incoming_cut_frame": b[j]}


def transition_guide(out_job: Path, out_source: str | None, out_hub: str | None,
                     in_job: Path, in_source: str | None, in_hub: str | None,
                     anchor: tuple[float, float], size: tuple[int, int], path: Path,
                     target_frames: int = 124, background=(128, 128, 128)) -> dict:
    out_frames, out_pivots, out_loop, out_index = clip_frames(out_job, out_source, out_hub)
    in_frames, in_pivots, in_loop, in_index = clip_frames(in_job, in_source, in_hub)
    if out_index is None or in_index is None:
        raise ValueError("Cannot find the hand-over frames in the linked clips; use endpoints from their timelines or declared hub windows.")
    plan = plan_cut(out_frames, out_pivots, out_loop, out_index, in_frames, in_pivots, in_loop, in_index, target_frames)
    frames = [out_frames[i] for i in plan["outgoing"]]+[in_frames[j] for j in plan["incoming"]]
    pivots = [out_pivots[i] for i in plan["outgoing"]]+[in_pivots[j] for j in plan["incoming"]]
    written = render_clip(frames, pivots, anchor, size, path, background)
    return plan | {"video": str(path), "video_frames": written, "fps": GUIDE_FPS,
                   "outgoing_job": out_job.name, "incoming_job": in_job.name, "anchor": list(anchor), "size": list(size)}


def render_clip(frames, pivots, anchor, size, path: Path, background=(128, 128, 128)) -> int:
    """Write frames as an exact-length 24 fps clip with every pivot on `anchor`."""
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), GUIDE_FPS, size)
    if not writer.isOpened():
        raise ValueError(f"The local video encoder could not write {path.name}.")
    try:
        for frame, pivot in zip(frames, pivots):
            canvas = Image.new("RGBA", size, (*background, 255))
            canvas.alpha_composite(frame.convert("RGBA"), (int(round(anchor[0]-pivot["x"])), int(round(anchor[1]-pivot["y"]))))
            writer.write(np.asarray(canvas.convert("RGB"))[:, :, ::-1])
    finally:
        writer.release()
    return len(frames)


LONG_PIN, SHORT_PIN = 56, 39


def anchor_clips(out_job: Path, out_source: str | None, out_hub: str | None, in_job: Path, in_source: str | None, in_hub: str | None,
                 head_frames: int | None, tail_frames: int | None, anchor, size, directory: Path, background=(128, 128, 128),
                 require_loops: bool = False) -> dict:
    """The outgoing clip's last `head_frames` leading into its hand-over frame, and the
    incoming clip's first `tail_frames` from its hand-over frame, as pinned clips.

    Unset lengths are chosen from the clips' motion energy (mean silhouette change per
    frame): the calmer clip gets the long pin, so the render settles into (or out of)
    the slower motion over more of its own frames; e.g. 56/39 walk to run, 39/56 back."""
    out_frames, out_pivots, out_loop, out_index = clip_frames(out_job, out_source, out_hub)
    in_frames, in_pivots, in_loop, in_index = clip_frames(in_job, in_source, in_hub)
    if out_index is None or in_index is None:
        raise ValueError("Cannot find the hand-over frames in the linked clips; use endpoints from their timelines or declared hub windows.")
    if require_loops and not (out_loop and in_loop):
        raise ValueError("Anchoring needs looping clips at both ends.")
    energy = (cont.motion_energy(out_frames, out_pivots, out_loop), cont.motion_energy(in_frames, in_pivots, in_loop))
    calmer_out = None not in energy and energy[0] <= energy[1]
    head_frames = head_frames or (LONG_PIN if calmer_out else SHORT_PIN)
    tail_frames = tail_frames or (SHORT_PIN if calmer_out else LONG_PIN)
    head = [(out_index-head_frames+1+k) % len(out_frames) if out_loop else max(0, out_index-head_frames+1+k) for k in range(head_frames)]
    tail = [(in_index+k) % len(in_frames) if in_loop else min(len(in_frames)-1, in_index+k) for k in range(tail_frames)]
    head_path, tail_path = directory / "anchor_head.mp4", directory / "anchor_tail.mp4"
    render_clip([out_frames[i] for i in head], [out_pivots[i] for i in head], anchor, size, head_path, background)
    render_clip([in_frames[j] for j in tail], [in_pivots[j] for j in tail], anchor, size, tail_path, background)
    return {"head_video": str(head_path), "tail_video": str(tail_path), "head_frames": head_frames, "tail_frames": tail_frames,
            "head_source_frames": head, "tail_source_frames": tail, "outgoing_job": out_job.name, "incoming_job": in_job.name,
            "outgoing_loops": out_loop, "incoming_loops": in_loop, "anchor": list(anchor), "size": list(size),
            "motion_energy": {"outgoing": energy[0], "incoming": energy[1]}}

