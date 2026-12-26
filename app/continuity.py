"""Positional continuity and per-frame root travel / speed contracts.

All positions are local: measured in export pixels relative to each frame's
pivot, so they describe what a consumer sees when it draws every frame at the
same root. Image difference is reported separately and never stands in for
position.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

UPPER_BODY_FRACTION = .45  # head and torso: top part of the visible character
STANDALONE_JUMP_RATIO = 3.0  # a clip with no linked neighbours: a step this many times its neighbours...
STANDALONE_JUMP_FLOOR = 6.0  # ...and at least this many pixels is a jump


def upper_body_centre(frame: Image.Image, region: str = "upper") -> dict | None:
    """Tracked centre from alpha: per-row median x over a band of opaque rows.

    region="upper": the top 45% (a biped's head and torso; resists swinging
    arms and legs). region="whole": every opaque row (any subject: a ball, a
    bird, a vehicle). Row medians resist thin protrusions better than a plain
    centroid."""
    alpha = np.asarray(frame.convert("RGBA"))[:, :, 3] >= 128
    rows = np.flatnonzero(alpha.any(axis=1))
    if rows.size == 0:
        return None
    top, bottom = int(rows[0]), int(rows[-1])+1
    fraction = UPPER_BODY_FRACTION if region == "upper" else 1.0
    band_end = top+max(1, round((bottom-top)*fraction))
    xs, ys = [], []
    for y in range(top, band_end):
        columns = np.flatnonzero(alpha[y])
        if columns.size:
            xs.append(float(np.median(columns))+.5)  # pixel centre, in edge coordinates
            ys.append(y+.5)
    return {"x": float(np.median(xs)), "y": float(np.mean(ys))}


def local_positions(frames, pivots, landmarks=None, region: str = "upper") -> list[dict]:
    """Per-frame upper-body centre and support feet, relative to the pivot.

    Feet come only from confirmed landmarks ({output_index: {name: (x, y)}} in
    logical pixels); they are never guessed."""
    landmarks = landmarks or {}
    result = []
    for index, (frame, pivot) in enumerate(zip(frames, pivots)):
        centre = upper_body_centre(frame, region)
        entry = {"output_index": index,
                 "upper_body": None if centre is None else {"x": centre["x"]-pivot["x"], "y": centre["y"]-pivot["y"]},
                 "upper_body_provenance": ("alpha estimate: per-row median of the top 45% of opaque rows" if region == "upper"
                                           else "alpha estimate: per-row median of all opaque rows"),
                 "region": region}
        for foot in ("left_foot", "right_foot"):
            point = landmarks.get(index, {}).get(foot)
            entry[foot] = None if point is None else {"x": point[0]-pivot["x"], "y": point[1]-pivot["y"]}
        result.append(entry)
    return result


def _distance(a, b):
    return None if a is None or b is None else float(np.hypot(a["x"]-b["x"], a["y"]-b["y"]))


def positional_steps(positions: list[dict], loop: bool = False) -> dict:
    """Adjacent steps of the upper-body centre (and feet when annotated)."""
    pairs = list(zip(range(len(positions)), range(1, len(positions))))
    if loop and len(positions) > 2:
        pairs.append((len(positions)-1, 0))
    steps = []
    for a, b in pairs:
        ua, ub = positions[a]["upper_body"], positions[b]["upper_body"]
        steps.append({"from": a, "to": b,
                      "upper_body_px": _distance(ua, ub),
                      "upper_body_dx_px": None if ua is None or ub is None else ub["x"]-ua["x"],
                      "upper_body_dy_px": None if ua is None or ub is None else ub["y"]-ua["y"],
                      "left_foot_px": _distance(positions[a]["left_foot"], positions[b]["left_foot"]),
                      "right_foot_px": _distance(positions[a]["right_foot"], positions[b]["right_foot"])})
    measured = [s for s in steps if s["upper_body_px"] is not None]
    largest = max(measured, key=lambda s: s["upper_body_px"], default=None)
    return {"steps": steps, "largest_step_px": largest["upper_body_px"] if largest else None,
            "largest_step_from": largest["from"] if largest else None,
            "largest_step_to": largest["to"] if largest else None,
            "loop_closing_step_included": loop and len(positions) > 2}


def image_differences(frames) -> list[float]:
    from .game_workflow import frame_distance
    return [frame_distance(a, b) for a, b in zip(frames, frames[1:])]


def step_size(step: dict, axis: str = "both"):
    if axis == "horizontal":
        return None if step["upper_body_dx_px"] is None else abs(step["upper_body_dx_px"])
    return step["upper_body_px"]


def largest_step(steps: dict, axis: str = "both"):
    measured = [s for s in steps["steps"] if step_size(s, axis) is not None]
    best = max(measured, key=lambda s: step_size(s, axis), default=None)
    return (step_size(best, axis), best["from"], best["to"]) if best else (None, None, None)


def continuity_report(positions, steps, reference: dict | None, factor: float, px_per_metre: float | None,
                      exact_endpoints: bool = False, axis: str = "both") -> dict:
    """Compare the clip's largest step with the reference (linked loop) step.

    axis="horizontal" ignores vertical posture changes such as crouching."""
    def metres(value):
        return None if value is None or not px_per_metre else value/px_per_metre
    largest, largest_from, largest_to = largest_step(steps, axis)
    endpoint_steps = []
    if steps["steps"]:
        first, last = steps["steps"][0], steps["steps"][-1 if not steps["loop_closing_step_included"] else -2]
        endpoint_steps = [{"boundary": "out_of_first_frame", **first}, {"boundary": "into_last_frame", **last}]
    report = {"metric": "upper-body centre, export pixels relative to pivot", "axis": axis, "factor": factor,
              "largest_step_px": largest, "largest_step_metres": metres(largest),
              "largest_step_frames": [largest_from, largest_to],
              "endpoint_steps": endpoint_steps, "exact_endpoints": exact_endpoints,
              "reference": reference, "px_per_metre": px_per_metre, "steps": steps["steps"], "positions": positions}
    reference_step = reference.get("largest_step_px") if reference else None
    if largest is None:
        report |= {"status": "unchecked", "reason": "No visible frames to measure."}
    elif not reference_step:
        # A clip on its own: a frame that leaves the path through its neighbours
        # is a pop (smooth acceleration, e.g. a falling ball, stays close to the
        # midpoint); at the clip ends, compare the step with the next one.
        sizes = [step_size(s, axis) for s in steps["steps"]]
        measured = sorted(s for s in sizes if s is not None)
        typical = measured[len(measured)//2] if measured else 0.0
        centres = [p["upper_body"] for p in positions]
        offenders = []
        for k in range(1, len(centres)-1):
            a, b, c = centres[k-1], centres[k], centres[k+1]
            if a is None or b is None or c is None:
                continue
            dx = b["x"]-(a["x"]+c["x"])/2
            dy = 0.0 if axis == "horizontal" else b["y"]-(a["y"]+c["y"])/2
            deviation = float(np.hypot(dx, dy))
            if deviation >= STANDALONE_JUMP_FLOOR and deviation > max(typical, 1.0):
                offenders.append({"frame": k, "deviation_px": deviation, "from": k-1, "to": k+1})
        for k, other in ((0, 1), (len(sizes)-1, len(sizes)-2)):
            if 0 <= other < len(sizes) and sizes[k] is not None and sizes[other] is not None and k != other:
                if sizes[k] >= STANDALONE_JUMP_FLOOR and sizes[k] > STANDALONE_JUMP_RATIO*max(sizes[other], 1.0):
                    offenders.append(steps["steps"][k])
        report |= {"offending_steps": offenders, "reference_mode": "neighbouring steps (no linked clip)",
                   "status": "failed" if offenders else "passed",
                   "reason": (f"Centre leaves its path around frames {[(s['from'], s['to']) for s in offenders]} (no linked clip; judged against neighbouring frames)."
                              if offenders else "No step jumps against its neighbours; link neighbouring clips to compare with them.")}
    else:
        limit = factor*reference_step
        offenders = [s for s in steps["steps"] if step_size(s, axis) is not None and step_size(s, axis) > limit]
        report |= {"limit_px": limit, "limit_metres": metres(limit), "offending_steps": offenders,
                   "status": "failed" if offenders else "passed",
                   "reason": (f"Upper body jumps {largest:.1f} px between frames {largest_from} and {largest_to}, "
                              f"over {factor}x the reference step of {reference_step:.1f} px.") if offenders else
                             f"Every step is within {factor}x the reference step of {reference_step:.1f} px."}
    return report


# --- pose change between adjacent frames ---------------------------------------
# The upper-body centre misses limb and skirt pops; the silhouette does not.
POSE_SPIKE_RATIO = 1.6     # a step this many times its neighbours' mean is a pop...
POSE_SPIKE_FLOOR = .12     # ...when the step itself is at least this large
POSE_SPIKE_NEAR_LIMIT = .75  # ...and, when a ramp limit is known, close to it
POSE_SPIKE_RATIO_UNLIMITED = 2.25  # without neighbouring clips (e.g. a loop on its own)
POSE_LIMIT_FLOOR = .05     # a near-still neighbour (an idle) must not make every movement a pop
POSE_SUBSAMPLE = 4


def silhouette_matrix(frames, pivots, block: int = POSE_SUBSAMPLE):
    """Pivot-aligned opaque coverage, averaged over block x block cells, as rows.

    Averaging (rather than sampling every block-th pixel) keeps small moves
    from aliasing into all-or-nothing changes."""
    alphas = [np.asarray(f.convert("RGBA"))[:, :, 3] >= 128 for f in frames]
    left = min(-p["x"] for p in pivots)
    top = min(-p["y"] for p in pivots)
    right = max(a.shape[1]-p["x"] for a, p in zip(alphas, pivots))
    bottom = max(a.shape[0]-p["y"] for a, p in zip(alphas, pivots))
    width = (int(np.ceil(right-left))+block)//block*block
    height = (int(np.ceil(bottom-top))+block)//block*block
    rows = []
    for a, p in zip(alphas, pivots):
        canvas = np.zeros((height, width), np.float32)
        x, y = int(round(-p["x"]-left)), int(round(-p["y"]-top))
        canvas[y:y+a.shape[0], x:x+a.shape[1]] = a
        rows.append(canvas.reshape(height//block, block, width//block, block).mean(axis=(1, 3)).ravel())
    return np.asarray(rows, dtype=np.float32)


def silhouette_change(matrix) -> np.ndarray:
    """1 - Tanimoto similarity of coverage rows (equals 1 - IoU for binary masks)."""
    inter = matrix @ matrix.T
    norm = np.diag(inter)
    union = norm[:, None]+norm[None, :]-inter
    return np.where(union > 0, 1-inter/np.maximum(union, 1e-9), 0.0)


def pose_steps(frames, pivots, loop: bool = False) -> dict:
    change = silhouette_change(silhouette_matrix(frames, pivots))
    n = len(frames)
    pairs = list(zip(range(n), range(1, n)))+([(n-1, 0)] if loop and n > 2 else [])
    steps = [{"from": a, "to": b, "change": float(change[a, b])} for a, b in pairs]
    largest = max(steps, key=lambda s: s["change"], default=None)
    return {"metric": "1 - IoU of pivot-aligned opaque silhouettes", "steps": steps,
            "largest_change": largest["change"] if largest else None,
            "largest_change_frames": [largest["from"], largest["to"]] if largest else None}


def pose_report(pose: dict, entry_reference: float | None, exit_reference: float | None, factor: float = 1.0) -> dict:
    """Flag silhouette pops: steps over a limit ramping from the entry clip's
    largest change to the exit clip's, and spikes against their neighbours."""
    steps = pose["steps"]
    count = len(steps)
    offenders = []
    for k, step in enumerate(steps):
        limit = None
        if entry_reference is not None and exit_reference is not None:
            limit = max(POSE_LIMIT_FLOOR, factor*(entry_reference+(exit_reference-entry_reference)*k/max(1, count-1)))
        neighbours = [steps[j]["change"] for j in (k-1, k+1) if 0 <= j < count]
        local = float(np.mean(neighbours)) if neighbours else None
        reasons = []
        if limit is not None and step["change"] > limit:
            reasons.append(f"over the {limit:.2f} limit ramped between the neighbouring clips")
        ratio = POSE_SPIKE_RATIO if limit is not None else POSE_SPIKE_RATIO_UNLIMITED
        near = limit is None or step["change"] >= POSE_SPIKE_NEAR_LIMIT*limit
        if local is not None and near and step["change"] >= POSE_SPIKE_FLOOR and step["change"] >= ratio*local:
            reasons.append(f"{step['change']/max(local, 1e-9):.1f}x its neighbours")
        step["limit"] = limit
        if reasons:
            offenders.append(step | {"reasons": reasons})
    return pose | {"entry_reference": entry_reference, "exit_reference": exit_reference, "factor": factor,
                   "spike_ratio": POSE_SPIKE_RATIO, "spike_floor": POSE_SPIKE_FLOOR, "offending_steps": offenders}


# --- loop phase ------------------------------------------------------------------
PHASE_MATCH = .06       # a frame this close (1 - IoU) to a loop frame sits at that loop's phase
PHASE_DEPARTURE = .12   # leaving (or snapping onto) a matched phase for a pose this much further from every loop
PHASE_MAX_ADVANCE = 3   # forward phase steps per frame before a step counts as a skip
PHASE_STILL = .03       # loops whose frames barely change (idles) have no phase to follow


def loop_phase_report(frames, pivots, loops: list[dict]) -> dict:
    """Follow a transition through the phases of its neighbouring loops.

    loops: [{"job_id", "frames", "pivots"}] for the linked looping clips. Each frame
    is matched to its nearest loop frame. Flags, as review evidence: a rewind or skip
    of a loop's phase between two matched frames (the motion stutters or jumps), and
    a sudden departure from (or arrival onto) a matched phase, which reads as a pop
    even when the silhouette change is ordinary for the faster loop."""
    if not loops or len(frames) < 2:
        return {"frames": [], "findings": []}
    stack_frames, stack_pivots, spans = list(frames), list(pivots), []
    for loop in loops:
        start = len(stack_frames)
        stack_frames += loop["frames"]
        stack_pivots += loop["pivots"]
        spans.append((start, len(stack_frames)))
    change = silhouette_change(silhouette_matrix(stack_frames, stack_pivots))
    n = len(frames)
    tracked = []
    for loop, (start, end) in zip(loops, spans):
        own = [change[start+k, start+(k+1) % (end-start)] for k in range(end-start)]
        tracked.append(end-start > 2 and float(np.mean(own)) >= PHASE_STILL)
    matches = []
    for k in range(n):
        best = min(((float(change[k, start:end].min()), index, int(change[k, start:end].argmin()))
                    for index, (start, end) in enumerate(spans)), key=lambda m: m[0])
        matches.append({"loop": loops[best[1]]["job_id"], "loop_index": best[1], "phase": best[2], "distance": best[0]})
    findings = []
    for k in range(n-1):
        a, b = matches[k], matches[k+1]
        if a["distance"] <= PHASE_MATCH and b["distance"] - a["distance"] >= PHASE_DEPARTURE:
            findings.append({"from": k, "to": k+1, "kind": "departure",
                             "detail": f"leaves {a['loop']} phase {a['phase']} for a pose {b['distance']:.2f} from every loop frame"})
        elif b["distance"] <= PHASE_MATCH and a["distance"] - b["distance"] >= PHASE_DEPARTURE:
            findings.append({"from": k, "to": k+1, "kind": "arrival",
                             "detail": f"snaps onto {b['loop']} phase {b['phase']} from a pose {a['distance']:.2f} away"})
        elif (a["loop_index"] == b["loop_index"] and tracked[a["loop_index"]]
              and a["distance"] <= PHASE_MATCH and b["distance"] <= PHASE_MATCH):
            length = spans[a["loop_index"]][1]-spans[a["loop_index"]][0]
            advance = (b["phase"]-a["phase"]+length//2) % length - length//2
            if advance <= -2 or advance > PHASE_MAX_ADVANCE:
                findings.append({"from": k, "to": k+1, "kind": "rewind" if advance < 0 else "skip",
                                 "detail": f"{a['loop']} phase {a['phase']} -> {b['phase']} ({advance:+d} frames)"})
    return {"metric": "nearest frame of the neighbouring loops by 1 - IoU of pivot-aligned silhouettes",
            "match_distance": PHASE_MATCH, "departure": PHASE_DEPARTURE, "max_advance": PHASE_MAX_ADVANCE,
            "frames": matches, "findings": findings}


def motion_energy(frames, pivots, loop: bool) -> float | None:
    """Mean adjacent silhouette change: how much a clip moves per frame."""
    steps = pose_steps(frames, pivots, loop)["steps"]
    return float(np.mean([s["change"] for s in steps])) if steps else None


# --- holes in the cut-out -------------------------------------------------------
HOLE_RATIO = 1.6        # a frame with this many times the reference hole area...
HOLE_MARGIN = .001      # ...and at least 0.1% of the body more, has keyed-out holes


def enclosed_hole_fraction(frame: Image.Image) -> float:
    """Transparent pixels enclosed by the subject (not reachable from the border),
    as a share of the opaque area. Keying that eats into pale clothing shows here."""
    from PIL import ImageDraw
    alpha = np.asarray(frame.convert("RGBA"))[:, :, 3] >= 128
    if not alpha.any():
        return 0.0
    padded = np.pad(~alpha, 1, constant_values=True).astype(np.uint8)*255
    mask = Image.fromarray(padded, "L").copy()  # a copy: fromarray may share a read-only buffer
    ImageDraw.floodfill(mask, (0, 0), 128)  # background reachable from the border
    enclosed = np.asarray(mask)[1:-1, 1:-1] == 255
    return float(enclosed.sum()/alpha.sum())


def hole_report(fractions: list[float], reference_indices: list[int]) -> dict:
    """Compare each frame's holes with the reference frames (exact endpoints when
    present, otherwise the clip's median)."""
    references = [fractions[i] for i in reference_indices if 0 <= i < len(fractions)]
    reference = max(references) if references else float(np.median(fractions)) if fractions else 0.0
    limit = max(HOLE_RATIO*reference, reference+HOLE_MARGIN)
    bad = [n for n, f in enumerate(fractions) if n not in reference_indices and f > limit]
    return {"fraction_per_frame": fractions, "reference": reference, "limit": limit, "frames": bad,
            "reference_frames": reference_indices or "clip median"}


# --- generic motion at joins -------------------------------------------------------

def centroid_velocity(positions: list[dict], index: int, durations: list[float], side: str, loop: bool = False):
    """Velocity (px/s) of the tracked centre over the step leaving (side="leaving")
    or arriving at (side="arriving") output frame `index`; loops wrap around."""
    n = len(positions)
    a, b = (index, index+1) if side == "leaving" else (index-1, index)
    if loop and n > 2:
        a, b = a % n, b % n
    if not (0 <= a < n and 0 <= b < n):
        return None
    p, q = positions[a].get("upper_body"), positions[b].get("upper_body")
    duration = durations[a] if 0 <= a < len(durations) else None
    if p is None or q is None or not duration:
        return None
    return [(q["x"]-p["x"])/duration, (q["y"]-p["y"])/duration]


def join_velocity_report(measured, target, tolerance: float, uncertainty: float, source: str,
                         natural_change: float | None = None) -> dict:
    """natural_change: how much the neighbouring clip's own velocity changes between
    consecutive steps; a join within that is no rougher than the clip itself."""
    if measured is None or target is None:
        return {"status": "unchecked", "measured_px_per_second": measured, "target_px_per_second": target,
                "target_source": source, "reason": "No measurable centre motion on one side of the join."}
    difference = float(np.hypot(measured[0]-target[0], measured[1]-target[1]))
    speed = float(np.hypot(*target))
    allowed = max(tolerance*speed, uncertainty, natural_change or 0.0)
    return {"status": "passed" if difference <= allowed else "failed", "measured_px_per_second": measured,
            "target_px_per_second": target, "difference_px_per_second": difference, "allowed_px_per_second": allowed,
            "neighbour_step_change_px_per_second": natural_change, "target_source": source}


# --- key-colour fringe ----------------------------------------------------------
FRINGE_BAND = 2
FRINGE_LIMIT = .05  # share of edge-band pixels leaning to the key colour


def _key_affinity(rgb: np.ndarray, key: np.ndarray):
    chroma = rgb-rgb.mean(axis=-1, keepdims=True)
    direction = key-key.mean()
    direction = direction/max(np.linalg.norm(direction), 1e-9)
    norm = np.linalg.norm(chroma, axis=-1)
    return (chroma @ direction)/np.maximum(norm, 1e-9), norm, chroma, direction


def _edge_band(alpha: np.ndarray, band: int) -> np.ndarray:
    """Visible pixels within `band` pixels (8-connected) of a transparent one."""
    visible = alpha > 0
    grown = ~visible
    for _ in range(band):
        padded = np.pad(grown, 1, constant_values=False)
        grown = np.zeros_like(grown)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                grown |= padded[dy:dy+visible.shape[0], dx:dx+visible.shape[1]]
    return visible & grown


def fringe_fraction(frame: Image.Image, key_rgb) -> float:
    pixels = np.asarray(frame.convert("RGBA")).astype(np.float64)
    edge = _edge_band(pixels[:, :, 3], FRINGE_BAND)
    if not edge.any():
        return 0.0
    cosine, norm, _, _ = _key_affinity(pixels[:, :, :3][edge], np.asarray(key_rgb, dtype=np.float64))
    return float(((cosine > .8) & (norm > 20)).mean())


RESIDUE_RATIO = 2.0      # generated frames with this many times the endpoints' residue...
RESIDUE_MARGIN = .001    # ...and 0.1% of the subject more have keying residue of their own


def key_residue_fraction(frame: Image.Image, key_rgb) -> float:
    """Share of opaque pixels whose colour leans to the key colour, anywhere on the subject."""
    pixels = np.asarray(frame.convert("RGBA")).astype(np.float64)
    opaque = pixels[:, :, 3] >= 128
    if not opaque.any():
        return 0.0
    cosine, norm, _, _ = _key_affinity(pixels[:, :, :3][opaque], np.asarray(key_rgb, dtype=np.float64))
    return float(((cosine > .8) & (norm > 20)).mean())


def residue_report(fractions: list[float], endpoint_indices: list[int]) -> dict:
    """Residue on generated frames against the exact endpoints, whose own residue
    comes from the source artwork and cannot be fixed by regenerating."""
    inherited = [fractions[i] for i in endpoint_indices if 0 <= i < len(fractions)]
    baseline = max(inherited) if inherited else float(np.median(fractions)) if fractions else 0.0
    limit = max(RESIDUE_RATIO*baseline, baseline+RESIDUE_MARGIN)
    bad = [n for n, f in enumerate(fractions) if n not in endpoint_indices and f > limit]
    return {"fraction_per_frame": fractions, "baseline": baseline, "limit": limit, "frames": bad,
            "inherited_endpoint_residue": {i: fractions[i] for i in endpoint_indices if 0 <= i < len(fractions)},
            "note": "Endpoint residue comes from the source artwork; re-key the source clip to remove it."}


def despill_edges(rgba: np.ndarray, key_rgb, band: int = 3) -> np.ndarray:
    """Remove the key-colour component of chroma in a thin band at the alpha edge."""
    pixels = rgba.astype(np.float64).copy()
    edge = _edge_band(pixels[:, :, 3], band)
    if edge.any():
        rgb = pixels[:, :, :3][edge]
        _, _, chroma, direction = _key_affinity(rgb, np.asarray(key_rgb, dtype=np.float64))
        along = np.maximum(0, chroma @ direction)
        pixels[:, :, :3][edge] = np.clip(rgb-along[:, None]*direction[None, :], 0, 255)
    return np.rint(pixels).astype(np.uint8)


# --- per-frame root travel -------------------------------------------------

def root_travel(positions, supports, durations, facing: str, loop: bool, px_per_metre: float | None,
                before: dict | None = None, after: dict | None = None) -> dict:
    """Root travel per adjacent step, derived from planted support feet.

    While a foot is planted its world position is fixed, so the root moves by
    the opposite of the foot's local displacement. Steps without a planted foot
    are interpolated in speed between measured steps (flight). For a clip that
    joins other clips, `before`/`after` ({"speed_px_per_second", "source"}) are
    the neighbouring clip's measured steps just outside the join; they bracket
    flight at the clip edges and are labelled as borrowed. Steps that still
    cannot be bracketed stay unavailable. supports: [(foot, start, end)]."""
    n = len(positions)
    step_count = n if loop and n > 2 else n-1
    forward_sign = -1 if str(facing).lower() == "left" else 1
    measured: dict[int, tuple[float, float, str]] = {}  # step -> (forward speed px/s, dy px, foot)
    for foot, start, end in supports:
        for a in range(start, end):
            b = (a+1) % n
            p, q = positions[a][foot], positions[b][foot]
            if p is None or q is None or a >= step_count or not durations[a]:
                continue
            measured[a] = (-(q["x"]-p["x"])*forward_sign/durations[a], -(q["y"]-p["y"]), foot)
    anchors = {k: (v[0], f"planted {v[2]}") for k, v in measured.items()}
    if not loop:
        if before and before.get("speed_px_per_second") is not None:
            anchors[-1] = (before["speed_px_per_second"], f"neighbouring clip: {before.get('source')}")
        if after and after.get("speed_px_per_second") is not None:
            anchors[step_count] = (after["speed_px_per_second"], f"neighbouring clip: {after.get('source')}")
    known = sorted(anchors)
    steps = []
    for a in range(step_count):
        duration = durations[a]
        speed, dy, provenance, confidence = None, 0.0, None, None
        if a in measured:
            speed, dy, provenance, confidence = measured[a][0], measured[a][1], f"planted {measured[a][2]}", 1.0
        elif known:
            lower = [k for k in known if k < a] or ([known[-1]-step_count] if loop else [])
            upper = [k for k in known if k > a] or ([known[0]+step_count] if loop else [])
            if lower and upper:
                lo, hi = lower[-1], upper[0]
                u = (a-lo)/(hi-lo)
                slo, shi = anchors[lo % step_count if loop else lo][0], anchors[hi % step_count if loop else hi][0]
                speed = slo*(1-u)+shi*u
                borrowed = (not loop) and (lo == -1 or hi == step_count)
                provenance = "interpolated across flight" + (" using the neighbouring clip's boundary step" if borrowed else "")
                confidence = .25 if borrowed else .5
        if speed is None or not duration:
            steps.append({"from": a, "to": (a+1) % n, "dx_px": None, "forward_px": None, "forward_metres": None,
                          "speed_px_per_second": None, "speed_metres_per_second": None,
                          "provenance": None, "measured": False,
                          "reason": "No planted support foot, and no measured step on both sides to interpolate from."})
            continue
        forward = speed*duration
        steps.append({"from": a, "to": (a+1) % n, "dx_px": forward*forward_sign, "dy_px": dy, "forward_px": forward,
                      "forward_metres": forward/px_per_metre if px_per_metre else None,
                      "speed_px_per_second": speed,
                      "speed_metres_per_second": speed/px_per_metre if px_per_metre else None,
                      "provenance": provenance, "measured": a in measured, "confidence": confidence})
    complete = bool(steps) and all(s["forward_px"] is not None for s in steps)
    total = sum(s["forward_px"] for s in steps) if complete else None
    elapsed = sum(durations[:step_count])
    planted = [s for s in steps if s["measured"]]
    return {"coordinate_space": "export pixels, image axes (dx) and along facing (forward)",
            "derivation": "opposite of planted support-foot displacement relative to the pivot",
            "steps": steps, "complete": complete,
            "total_forward_px": total, "total_forward_metres": total/px_per_metre if total is not None and px_per_metre else None,
            "mean_speed_px_per_second": total/elapsed if total is not None and elapsed else None,
            "mean_speed_metres_per_second": total/elapsed/px_per_metre if total is not None and elapsed and px_per_metre else None,
            "planted_mean_speed_px_per_second": (sum(s["forward_px"] for s in planted)/sum(durations[s["from"]] for s in planted)) if planted else None,
            "boundary_neighbours": {"before": before, "after": after},
            "cycle": loop}


def speed_contract(travel: dict) -> dict:
    """Entry speed, exit speed and per-step curve taken from measured travel.

    The curve may include interpolated steps; the entry/exit values used for
    validation are the boundary steps only when a foot was actually planted."""
    curve = [s["speed_metres_per_second"] for s in travel["steps"]]
    curve_px = [s["speed_px_per_second"] for s in travel["steps"]]
    steps = travel["steps"]
    def measured(step):
        return step["speed_px_per_second"] if step and step.get("measured") else None
    return {"entry_speed_px_per_second": curve_px[0] if curve_px else None,
            "exit_speed_px_per_second": curve_px[-1] if curve_px else None,
            "entry_speed_metres_per_second": curve[0] if curve else None,
            "exit_speed_metres_per_second": curve[-1] if curve else None,
            "entry_speed_measured_px_per_second": measured(steps[0]) if steps else None,
            "exit_speed_measured_px_per_second": measured(steps[-1]) if steps else None,
            "entry_provenance": steps[0]["provenance"] if steps else None,
            "exit_provenance": steps[-1]["provenance"] if steps else None,
            "curve_px_per_second": curve_px, "curve_metres_per_second": curve,
            "provenance": "measured per-frame root travel; never the requested speed"}


def loop_phase_speed(manifest: dict, hub: str | None, which: str) -> tuple[float | None, str]:
    """Measured speed of a loop's step nearest the window where it meets `hub`.

    which="leaving": the first planted step at or after the window frame (what
    the loop does next); "arriving": the last planted step that ends at or
    before it, searching at most a quarter cycle so the reference stays near
    the same phase. Interpolated loop steps are never used as a reference; the
    frame offset from the window is reported. Falls back to the cycle average
    only when the loop declares no such window, and says so."""
    graph, travel = manifest.get("graph") or {}, manifest.get("root_travel") or {}
    steps = travel.get("steps") or []
    window = next((w["output_index"] for w in graph.get("windows", []) if w.get("hub") == hub and w.get("output_index") is not None), None)
    if window is None and hub and graph.get("entry_hub") == hub:
        window = 0
    if window is None:
        mean = travel.get("mean_speed_px_per_second")
        return mean, f"cycle average (loop declares no {hub} window)" if mean is not None else f"no {hub} window and no cycle speed"
    count = len(steps)
    by_start = {s["from"]: s for s in steps}
    frame = window % count if which == "leaving" else (window-1) % count
    step = by_start.get(frame)
    if step and step.get("measured") and step.get("speed_px_per_second") is not None:
        return step["speed_px_per_second"], f"planted loop step {step['from']}->{step['to']} {which} the {hub} window, at the window"
    # Comparing with a step at another phase is not a like-for-like comparison:
    # if the loop is airborne here, so is a matching transition.
    return None, f"loop step {which} the {hub} window has no planted foot (airborne at this phase); boundary speed is not comparable"


def within(value, target, tolerance) -> bool | None:
    if value is None or target is None:
        return None
    if target == 0:
        return abs(value) <= tolerance
    return abs(value-target) <= tolerance*abs(target)
