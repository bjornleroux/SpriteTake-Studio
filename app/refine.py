"""Measured helpers for calibrated clips: contacts, loop cuts, keying, export summary.

Tracks ground contacts and marks planted feet automatically (annotate_job), cuts one
seamless cycle from a looping render (cut_loop), re-keys frames from their retained
raw renders (choose_keying, rekey_job) and exports a clip with the statuses of its
measured checks (export, loop_key_checks, measured_ok).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import continuity as cont
from . import game_workflow as game
from .game_models import Landmark, Point, Support

FPS = 24
GROUND_TOLERANCE_FRACTION = .012   # lowest pixels within this share of standing height of the ground line
CONTACT_BAND_FRACTION = .02        # rows above the lowest pixel that count as the contact band


# --- per-frame measurements ---------------------------------------------------

def contacts(frame: Image.Image, pivot: dict, standing: float) -> dict:
    """Ground contacts of one frame, in pixels relative to the pivot.

    A frame touches the ground when its lowest opaque row lies within a small
    tolerance of the pivot's ground line; contacts are the column clusters in a
    thin band above that row. Airborne frames have none."""
    alpha = np.asarray(frame.convert("RGBA"))[:, :, 3] >= 128
    rows = np.flatnonzero(alpha.any(axis=1))
    if rows.size == 0:
        return {"grounded": False, "bottom": None, "clusters": []}
    bottom = int(rows[-1])+1  # edge coordinate
    ground = pivot["y"]
    tolerance = max(2.0, standing*GROUND_TOLERANCE_FRACTION)
    if abs(bottom-ground) > tolerance:
        return {"grounded": False, "bottom": bottom-ground, "clusters": []}
    band = max(3, round(standing*CONTACT_BAND_FRACTION))
    columns = np.flatnonzero(alpha[max(0, bottom-band):bottom].any(axis=0))
    clusters, start = [], None
    for n, column in enumerate(columns):
        if start is None:
            start = column
        if n == len(columns)-1 or columns[n+1]-column > 2:
            clusters.append({"x": (start+column+1)/2-pivot["x"], "width": int(column-start+1)})
            start = None
    return {"grounded": True, "bottom": bottom-ground, "clusters": clusters}


def measure(frames, pivots, standing: float) -> list[dict]:
    """Ground contacts of every frame, in time order."""
    return [{"contacts": contacts(frame, pivot, standing)} for frame, pivot in zip(frames, pivots)]


def planted_match(a: dict, b: dict, forward_sign: int, max_step: float):
    """The contact planted in both frames: (backward px along facing, cluster a, cluster b).

    A planted foot stays fixed in the world, so in the sprite's local space it
    moves backward by the root's travel. None when no contact persists."""
    if not (a["contacts"]["grounded"] and b["contacts"]["grounded"]):
        return None
    best = None
    for p in a["contacts"]["clusters"]:
        for q in b["contacts"]["clusters"]:
            backward = -(q["x"]-p["x"])*forward_sign
            if not -2 <= backward <= max_step:
                continue
            similarity = min(p["width"], q["width"])/max(p["width"], q["width"])
            if similarity < .5:
                continue
            key = (similarity, -abs(backward))
            if best is None or key > best[0]:
                best = (key, (backward, p, q))
    return None if best is None else best[1]


# --- automatic annotation -----------------------------------------------------

def track_contacts(features: list[dict], forward_sign: int, max_step: float) -> list[dict]:
    """Planted-contact tracks: consecutive frames where one contact persists."""
    tracks, open_tracks = [], []
    for n in range(len(features)-1):
        match = planted_match(features[n], features[n+1], forward_sign, max_step)
        if match is None:
            tracks.extend(open_tracks)
            open_tracks = []
            continue
        step, p, q = match
        target = (p, q)
        continued = next((t for t in open_tracks if t["end"] == n and abs(t["x"][-1]-p["x"]) < 1e-9), None)
        if continued is not None and continued["steps"]:
            trend = float(np.median(continued["steps"]))
            if abs(step-trend) > max(4.0, .5*abs(trend)):
                continued = None  # e.g. feet-together cluster splitting: not the same planted contact
        if continued is None:
            for track in open_tracks:
                tracks.append(track)
            continued = {"start": n, "end": n, "x": [target[0]["x"]], "y": [features[n]["contacts"]["bottom"]], "steps": []}
            open_tracks = [continued]
        continued["end"] = n+1
        continued["x"].append(target[1]["x"])
        continued["y"].append(features[n+1]["contacts"]["bottom"])
        continued["steps"].append(step)
    tracks.extend(open_tracks)
    for track in tracks:
        steps = np.asarray(track["steps"], dtype=float)
        spread = float(steps.std()) if steps.size > 1 else 0.0
        smooth = 1/(1+spread/(abs(float(steps.mean()))+2)) if steps.size else 0.0
        # One step cannot show consistency: a single-step track never reaches the bar alone.
        track["confidence"] = round(smooth*min(1.0, steps.size/2), 3)
    return tracks


def auto_annotate(settings, items, features, pivots, forward_sign, max_step, bar, hub_pose=None):
    """Replace automatic foot landmarks/supports with fresh tracking results.

    Hand-placed foot marks and supports stay in place: they win on their frames."""
    tracks = track_contacts(features, forward_sign, max_step)
    settings.landmarks = [p for p in settings.landmarks if not p.provenance.startswith("automatic")]
    settings.supports = [s for s in settings.supports if not s.name.startswith("auto ")]
    names = []
    for index, track in enumerate(tracks):
        # Feet alternate between planted intervals. The first is matched to the
        # entry hub's annotated feet when available; otherwise it is a guess and
        # the anatomy label says so in its provenance.
        if index == 0 and hub_pose is not None and hub_pose.left_foot and hub_pose.right_foot:
            x = track["x"][0]
            name = "left_foot" if abs(x-hub_pose.left_foot.x) <= abs(x-hub_pose.right_foot.x) else "right_foot"
            track["anatomy_provenance"] = "matched to entry hub feet, then alternated"
        elif index == 0:
            name = "left_foot"
            track["anatomy_provenance"] = "assumed for the first contact, then alternated; anatomy unverified"
        else:
            name = "right_foot" if names[-1] == "left_foot" else "left_foot"
            track["anatomy_provenance"] = tracks[0]["anatomy_provenance"]
        names.append(name)
        confirmed = track["confidence"] >= bar
        for offset, (x, y) in enumerate(zip(track["x"], track["y"])):
            n = track["start"]+offset
            pivot = pivots[n]
            if any(p.item_id == items[n]["item_id"] and p.name == name for p in settings.landmarks):
                continue
            settings.landmarks.append(Landmark(item_id=items[n]["item_id"], name=name, coordinate_space="logical",
                position=Point(x=x+pivot["x"], y=y+pivot["y"]), provenance="automatic contact tracking",
                confidence=track["confidence"], confirmed=confirmed))
        if confirmed and track["end"] > track["start"]:
            settings.supports.append(Support(name=f"auto {name} {index}", anatomy=name,
                start_item_id=items[track["start"]]["item_id"], end_item_id=items[track["end"]]["item_id"]))
        track["anatomy"] = name
        track["confirmed"] = confirmed
    return [{k: track[k] for k in ("start", "end", "anatomy", "anatomy_provenance", "confidence", "confirmed")} | {"steps_px": track["steps"]} for track in tracks]


LOOP_THUMB = 96          # px: frames are compared as premultiplied thumbnails
LOOP_NEAR_DEEPEST = 1.15  # the shortest repeat whose dip is within 15% of the deepest one
LEAD_IN = .10            # opening frames whose height is this far off the clip's are a reframing


def cut_loop(job: Path, min_seconds: float = .3, max_seconds: float = 1.6) -> dict:
    """Cut one seamless cycle from a looping render and play only that (the period-first
    method of github.com/aldegad/sprite-gen). Every frame of the job is compared with every other; the repeat
    length is the shortest dip of the mean frame difference at that offset that is nearly
    as deep as the deepest one (so the half-cycle look-alike, legs swapped, loses to the
    true cycle), and the start is the one whose wrap frame best matches it. Opening frames
    where the model reframes the subject (a lead-in) are left out. Hidden frames stay in
    the job; the clip plays as a loop."""
    from .pipeline import load_curation, save_curation
    settings, profile = game.load_workflow(job)
    curation = load_curation(job)
    originals = [dict(item, enabled=True) for item in curation]
    save_curation(job, originals)
    items, source = game.selected_sources(job)
    measuring = settings.model_copy(deep=True)
    measuring.motion.policy = "preserve"
    measuring.motion.reference_travel = {}
    frames, _, _, *_ = game.logical_frames(job, measuring, items)
    n = len(frames)
    stamps = source.get("selected_timestamps") or []
    step = float(np.median(np.diff(stamps))) if len(stamps) > 2 else 1/FPS
    thumbs = []
    for frame in frames:
        rgba = np.asarray(frame.convert("RGBA").resize((LOOP_THUMB, max(1, round(LOOP_THUMB*frame.height/frame.width)))), dtype=np.float32)/255
        thumbs.append(rgba[..., :3]*rgba[..., 3:]+0)
    D = np.array([[float(np.abs(a-b).mean()) for b in thumbs] for a in thumbs])
    heights = []
    for frame in frames:
        box = frame.getchannel("A").getbbox()
        heights.append(box[3]-box[1] if box else 0)
    typical = float(np.median(heights[n//4:])) if n > 4 else float(np.median(heights))
    lead = 0
    while lead < n//3 and typical and abs(heights[lead]-typical)/typical > LEAD_IN:
        lead += 1
    lo = max(2, round(min_seconds/step))
    hi = min(round(max_seconds/step), (n-lead)//2)
    if hi < lo:
        raise ValueError(f"The clip is too short to see a {min_seconds}-{max_seconds} s cycle twice.")
    profile_curve = {L: float(np.mean([D[j, j+L] for j in range(lead, n-L)])) for L in range(lo-1, hi+2) if L > 0 and n-L > lead}
    minima = [L for L in range(lo, hi+1) if L in profile_curve and profile_curve[L] <= profile_curve.get(L-1, np.inf)
              and profile_curve[L] <= profile_curve.get(L+1, np.inf)]
    if not minima:
        raise ValueError("No repeating cycle found in the window; widen min_seconds/max_seconds or render again.")
    deepest = min(profile_curve[L] for L in minima)
    period = min(L for L in minima if profile_curve[L] <= deepest*LOOP_NEAR_DEEPEST)
    starts = []
    for i in range(lead, n-period):
        adjacent = float(np.mean([D[k, k+1] for k in range(i, i+period)]))
        starts.append((D[i+period, i]/max(adjacent, 1e-6), i))
    seam, start = min(starts)
    keep = set(range(start, start+period))
    save_curation(job, [dict(item, enabled=n_ in keep) for n_, item in enumerate(originals)])
    settings.timing.playback = "loop"
    settings.deviations = [d for d in settings.deviations if not d.startswith("Loop cut")]+[
        f"Loop cut: frames {start}-{start+period-1} of {n} ({period} frames, {period*step:.3f} s); wrap frame {start+period} matches the first "
        f"at {seam:.2f}x a typical step; lead-in frames skipped: {lead}."]
    game.save_workflow(job, settings, profile)
    return {"job_id": job.name, "start": start, "frames": period, "seconds": period*step, "seam_ratio": float(seam),
            "lead_in_frames": lead, "candidate_periods": {str(L): profile_curve[L] for L in minima},
            "next_step": "export_game_animation to validate the loop (continuity includes the seam)."}


def annotate_job(job: Path, bar: float = .6, only_if_sparse: bool = False, clip_name: str | None = None) -> dict:
    """Mark planted contacts automatically on any calibrated job (e.g. a gait loop)
    and re-export it inside SpriteTake Studio. Hand-placed marks are kept and win."""
    settings, profile = game.load_workflow(job)
    items, _ = game.selected_sources(job)
    measuring = settings.model_copy(deep=True)
    measuring.motion.policy = "preserve"
    measuring.motion.reference_travel = {}
    frames, _, pivots, *_ = game.logical_frames(job, measuring, items)
    loop = settings.timing.playback == "loop"
    if only_if_sparse:
        manifest, _ = game.linked_manifest(job, job.name)
        steps = ((manifest or {}).get("root_travel") or {}).get("steps") or []
        measured = sum(1 for s in steps if s.get("measured"))
        if steps and measured >= len(steps)//2:
            return {"annotated": False, "reason": f"{measured} of {len(steps)} steps already measured."}
    standing = game.target_standing_height(settings, profile)[0]
    forward_sign = -1 if str(settings.controls.facing).lower() == "left" else 1
    features = measure(frames, pivots, standing)
    manifest, _ = game.linked_manifest(job, job.name)
    speed = ((manifest or {}).get("root_travel") or {}).get("mean_speed_px_per_second")
    max_step = max(4.0, 1.6*(speed or standing*2)/FPS)
    hubs = {h.name: h for h in profile.hubs}
    hub = hubs.get(settings.controls.entry_hub)
    tracks = auto_annotate(settings, items, features, pivots, forward_sign, max_step, bar, hub.pose if hub else None)
    settings.deviations = [d for d in settings.deviations if not d.startswith("Automatic contacts")]+[
        f"Automatic contacts: {len(tracks)} planted tracks at confidence >= {bar}; hand-placed marks kept."]
    game.save_workflow(job, settings, profile)
    from .game_models import GameExport
    name = clip_name or ((manifest or {}).get("identity") or {}).get("clip_name") or "Animation"
    exported = game.build_export(job, GameExport(clip_name=name, deliver=False, export_phases=False))
    return {"annotated": True, "tracks": len(tracks), "contact_tracks": tracks, "export_id": exported["export_id"],
            "validation_status": exported["validation_status"], "loop": loop}


def export(job: Path, clip_name: str, deliver: bool = False) -> dict:
    from .game_models import GameExport
    exported = game.build_export(job, GameExport(clip_name=clip_name, deliver=deliver, export_phases=False))
    manifest = game.read_json(Path(exported["asset_path"]) / "animation.json")
    validation = game.read_json(Path(exported["asset_path"]) / "validation.json")
    checks = validation["checks"]
    key = {k: checks[k]["status"] for k in CORE_CHECKS+MODULE_CHECKS if k in checks}
    if key.get("alpha_contamination") == "unchecked":
        key.pop("alpha_contamination")  # key colour unknown: nothing to measure
    return {"export": exported, "key_checks": key, "manifest": manifest, "validation_status": validation["status"]}


CORE_CHECKS = ("continuity", "join_motion", "clipping")  # motion; pixel cleanup is advisory
MODULE_CHECKS = ("root_travel", "pose_graph")  # present only when the clip uses those modules
LOOP_CHECKS = ("loop_seam",)


def loop_key_checks(exported: dict) -> dict:
    """refine.export's key checks plus the loop seam."""
    validation = game.read_json(Path(exported["export"]["asset_path"]) / "validation.json") or {}
    checks = validation.get("checks", {})
    return exported["key_checks"] | {k: checks[k]["status"] for k in LOOP_CHECKS if k in checks}


def choose_keying(job: Path, thresholds=(28, 48, 72, 100, 140, 185), feather: float = 8, samples: int = 8) -> dict | None:
    """Pick the chroma threshold from the raw generated frames instead of a fixed value.

    Too low leaves background residue; too high eats pale parts of the subject
    (holes). Each threshold is scored on a sample of raw frames after despill,
    then every generated frame is re-keyed from its retained raw source."""
    from .pipeline import _hex_to_rgb, chroma_to_rgba, ensure_frame_sources, remove_background
    from .subjects import GREY, cut_of
    loose, see_through = cut_of(job)
    key = (game.read_json(job / "generation.json") or {}).get("background_hex")
    raw_dir = job / "generated_sources"
    if not key or not raw_dir.is_dir():
        return None
    sources = [s for s in ensure_frame_sources(job) if s.get("kind") == "generated" and (raw_dir / f"{s['source_id']}.png").is_file()]
    if not sources:
        return None
    rgb_key = _hex_to_rgb(key)
    full = subject_free_of_key(job, rgb_key)
    picks = [sources[round(i*(len(sources)-1)/max(1, samples-1))] for i in range(min(samples, len(sources)))]
    raws = {s["source_id"]: np.asarray(Image.open(raw_dir / f"{s['source_id']}.png").convert("RGB")) for s in picks}

    def keyed(rgb, threshold):
        if see_through:  # it follows the backdrop's hue, so there is no threshold to choose
            return remove_background(rgb, "chroma", key, threshold, feather, loose, True)
        return cont.despill_edges(chroma_to_rgba(rgb, key, threshold, feather, keep_largest=not loose, full_despill=full), rgb_key)
    scores = []
    for threshold in thresholds[:1] if see_through else thresholds:
        holes, residue, fringe = [], [], []
        for rgb in raws.values():
            rgba = keyed(rgb, threshold)
            frame = Image.fromarray(rgba, "RGBA")
            holes.append(cont.enclosed_hole_fraction(frame))
            fringe.append(cont.fringe_fraction(frame, rgb_key))
            opaque = rgba[:, :, 3] >= 128
            if opaque.any():
                cosine, norm, _, _ = cont._key_affinity(rgba[:, :, :3][opaque].astype(np.float64), np.asarray(rgb_key, dtype=np.float64))
                residue.append(float(((cosine > .8) & (norm > 20)).mean()))
            else:
                residue.append(1.0)
        score = 100*float(np.mean(holes))+100*float(np.mean(residue))+50*max(0.0, float(np.mean(fringe))-cont.FRINGE_LIMIT)
        scores.append({"threshold": threshold, "score": score, "holes": float(np.mean(holes)),
                       "residue": float(np.mean(residue)), "fringe": float(np.mean(fringe))})
    best = min(scores, key=lambda s: (s["score"], s["threshold"]))
    for source in sources:
        rgb = np.asarray(Image.open(raw_dir / f"{source['source_id']}.png").convert("RGB"))
        sidecar = job / "generated_frames" / f"{source['source_id']}.json"
        meta = game.read_json(sidecar, {}) or {}
        own = meta.get("background_hex", key) or GREY
        if own.lower() != key.lower():  # rendered later, on another colour than the clip: the clip's threshold says nothing about it
            rgba = remove_background(rgb, "chroma", own, meta.get("background_threshold", 28), meta.get("background_feather", 20), loose, see_through)
            game.canonical_rgba(Image.fromarray(rgba, "RGBA")).save(job / source["url"])
            continue
        rgba = keyed(rgb, best["threshold"])
        game.canonical_rgba(Image.fromarray(rgba, "RGBA")).save(job / source["url"])
        game.write_json(sidecar, meta | {"background_threshold": best["threshold"], "background_feather": feather,
                                         "keying": "automatic threshold choice from raw source", "full_despill": full})
    generation = game.read_json(job / "generation.json", {}) or {}
    game.write_json(job / "generation.json", generation | {"keying": {"chosen_threshold": best["threshold"], "feather": feather,
                                                                      "full_despill": full, "scores": scores}})
    return {"chosen_threshold": best["threshold"], "full_despill": full, "scores": scores}


def subject_free_of_key(job: Path, key_rgb, share: float = .005) -> bool:
    """True when the clip's own artwork (its original endpoint frames: hub artwork) has at
    most `share` key-hued pixels, so key colour in rendered frames is backdrop light, not
    the character's material, and can be removed everywhere."""
    from .pipeline import ensure_master_frames, key_hue_excess
    counts = []
    for source in ensure_master_frames(job):
        rgba = np.asarray(Image.open(job / source["url"]).convert("RGBA"))
        opaque = rgba[..., 3] >= 250
        excess = key_hue_excess(rgba[..., :3][opaque], key_rgb)
        if excess is None or not opaque.any():
            return False
        counts.append(float((excess > 8).mean()))
    return bool(counts) and max(counts) <= share


def measured_ok(key_checks: dict) -> bool:
    """No check failed and motion continuity was actually measured. A check that
    could not be measured (e.g. root travel at an airborne exit) is reported in
    key_checks but does not block."""
    return key_checks.get("continuity") == "passed" and "failed" not in key_checks.values()


def rekey_job(job: Path, threshold: float = 24, feather: float = 18, mode: str = "chroma") -> dict:
    """Re-key a job's frames from their retained raw renders with the current keyer.

    Native frames (raw RGB in source_frames) are keyed against the estimated
    background at threshold/feather; generated frames are re-keyed by choose_keying
    from generated_sources. Item and source IDs do not change, so hubs and curation
    still point at the same frames. The previous masters are kept for rollback.

    mode "video_matte" or "character_only" (app.video_matte) mattes the native frames
    over the whole source.mp4 instead, then picks the frames source.json selected."""
    import shutil
    from datetime import datetime, timezone
    from .pipeline import ensure_master_frames, load_curation, rebuild_exports, remove_background
    from .subjects import check_background, cut_of, key_of, of
    from .video_matte import VIDEO_MODES
    (kind, name), (loose, see_through) = of(job), cut_of(job)
    check_background(mode, kind, see_through)
    clip, selected = None, []
    if mode in VIDEO_MODES:
        from .video_matte import matte_video, profile_props
        if not (job / "source.mp4").is_file():
            raise ValueError("This job has no source.mp4 to video-matte.")
        source = game.read_json(job / "source.json") or {}
        selected = source.get("selected_indices") or []
        hexcode = (source.get("processing_settings") or {}).get("background_hex")
        clip = matte_video(job / "source.mp4", mode, hexcode, threshold, feather, profile_props(job), kind, name)
    elif mode != "chroma":
        raise ValueError(f"Unknown re-key mode: {mode}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = job / "superseded_masters" / stamp
    backup.mkdir(parents=True)
    for folder in ("master_frames", "generated_frames"):
        if (job / folder).is_dir():
            shutil.copytree(job / folder, backup / folder)
    native = 0
    for source in ensure_master_frames(job):
        raw = job / "source_frames" / Path(source["url"]).name
        if not raw.is_file():
            continue
        with Image.open(raw) as opened:
            if opened.mode != "RGB":
                continue  # an already-cut artwork (e.g. a transition endpoint), not a raw render
            pixels = np.asarray(opened.convert("RGB"))
        if clip is not None:
            index = int(raw.stem.rsplit("_", 1)[-1])
            if index >= len(selected) or selected[index] >= len(clip) or clip[selected[index]].shape[:2] != pixels.shape[:2]:
                continue  # not one of the frames read from source.mp4
            rgba = clip[selected[index]]
        else:
            rgba = remove_background(pixels, "chroma", key_of(job), threshold, feather, loose, see_through)
        game.native_master(job, Image.fromarray(rgba, "RGBA")).save(job / source["url"])
        native += 1
    generation = game.read_json(job / "generation.json") or {}
    generated = choose_keying(job, feather=(generation.get("keying") or {}).get("feather", 8))
    if not native and generated is None:
        shutil.rmtree(backup)
        raise ValueError("This job has no retained raw renders to re-key.")
    record = {"rekeyed_at": stamp, "mode": mode, "native_frames": native, "native_threshold": threshold, "native_feather": feather,
              "generated": generated, "superseded_masters": str(backup.relative_to(job))}
    game.write_json(job / "rekey.json", record)
    if (job / "game_workflow.json").is_file():
        settings, profile = game.load_workflow(job)
        settings.deviations = settings.deviations+[f"Re-keyed {stamp} ({mode}) from retained raw renders; previous frames in {record['superseded_masters']}."]
        game.save_workflow(job, settings, profile)
    rebuild_exports(job, load_curation(job), 4, 24, None, "nearest")
    return {"job_id": job.name} | record
