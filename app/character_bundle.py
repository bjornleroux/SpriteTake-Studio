"""Engine-agnostic character bundle (schema sprite-studio-character/1).

One folder per character: an index (<character>.sscharacter, JSON) naming the
controller template's states, transitions and parameters, and one folder per clip
with its atlas pages and clip.json (sprite-studio-clip/1): exact frame timing with
whole ticks at the template rate, atlas and trim rects, pivots in pixels and in
Unity's normalised form, ground line, root motion, camera travel, contacts, events,
phases, exit windows, interrupt ranges, hand-overs and validation. Engines import
the bundle; nothing in it is specific to one game.

Clips come from SpriteTake Studio exports and are never re-rendered here. The bundle is
gated: every clip the template needs must be validated (or named in `overridden`
with the reason it was accepted by hand), unless allow_draft writes it marked as a draft.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import clip_facts as facts
from . import game_workflow as game
from .controller_template import ControllerTemplate, template_coverage, template_hash

BUNDLE_SCHEMA = "sprite-studio-character/1"
CLIP_SCHEMA = "sprite-studio-clip/1"
INDEX_SUFFIX = ".sscharacter"


class BundleGateError(ValueError):
    """Required clips are missing or not validated."""

    def __init__(self, blocking: list[dict]):
        self.blocking = blocking
        super().__init__("Bundle not written; these clips block it: " + "; ".join(
            f"{b['clip']} ({b['reason']})" for b in blocking) + ". Fix them or pass allow_draft.")


def required_clips(template: ControllerTemplate) -> list[dict]:
    """Every clip the template needs: states (and variant tiers) and gait changes per side."""
    clips = []
    for state in template.states:
        for name in state.clips():
            clips.append({"clip": name, "state": state.name, "kind": state.kind, "side": None})
    for t in template.transitions:
        if t.kind == "gait_change":
            for side in t.sides or [None]:
                clips.append({"clip": f"{t.name}{side.capitalize() if side else ''}", "transition": t.name,
                              "kind": "gait_change", "side": side})
    return clips


def bindings_from_graph(graph: dict, template: ControllerTemplate) -> dict[str, str]:
    """Clip name -> job ID for what the character graph already delivers from SpriteTake Studio."""
    coverage = template_coverage(template, graph)
    result = {}
    for item in coverage["states"] + coverage["gait_changes"]:
        delivered = item.get("delivered") or {}
        if delivered.get("source") == "sprite_studio" and delivered.get("job_id"):
            result[item["clip"]] = delivered["job_id"]
    return result


def interrupt_ranges(policies: list[str]) -> list[dict]:
    ranges = []
    for n, policy in enumerate(policies):
        if ranges and ranges[-1]["policy"] == policy and ranges[-1]["end"] == n-1:
            ranges[-1]["end"] = n
        else:
            ranges.append({"start": n, "end": n, "policy": policy})
    return ranges


def unity_pivot(pivot: dict, trim: dict | None) -> list[float] | None:
    """Pivot as Unity's sprite pivot: relative to the trimmed rect, origin bottom-left."""
    if not trim or not trim["width"] or not trim["height"]:
        return None
    return [(pivot["x"]-trim["x"])/trim["width"], 1-(pivot["y"]-trim["y"])/trim["height"]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clip_document(job: Path, name: str, meta: dict, template: ControllerTemplate, names: dict[str, str]) -> tuple[dict, dict, Path]:
    """clip.json for one job's latest export; returns (document, export record, export folder)."""
    exported = game.read_json(job / "game_export.json")
    if not exported:
        raise ValueError(f"Clip {name}: job {job.name} has no export.")
    root = Path(exported["asset_path"])
    manifest = game.read_json(root / "animation.json")
    validation = game.read_json(root / "validation.json") or {}
    settings, _ = game.load_workflow(job)
    fps = template.fps
    seconds = facts.durations(manifest)
    ticks = facts.uniform_ticks(seconds, fps)
    starts = [0.0]
    for d in seconds[:-1]:
        starts.append(starts[-1]+d)
    frames = []
    for record, start, duration, tick in zip(manifest["packing"]["frames"], starts, seconds, ticks):
        frames.append({"index": record["output_index"], "time_s": start, "duration_s": duration, "ticks": tick,
                       "empty": bool(record.get("empty")), "page": record.get("page"), "rect": record.get("atlas_rect"),
                       "trim_rect": record.get("trim_rect"), "logical_size": record.get("logical_size"),
                       "pivot_px": record["pivot"], "pivot_norm_unity": unity_pivot(record["pivot"], record.get("trim_rect"))})
    graph = manifest.get("graph") or {}
    calibration = manifest.get("calibration") or {}
    ppm = calibration.get("pixels_per_metre")
    contract = manifest.get("speed_contract") or {}
    drawn = contract.get("drawn_ground_speed_px_per_second")
    travel = manifest.get("root_travel") or {}
    motion = manifest.get("motion") or {}
    # Gait changes have no state of their own; a hop of the feet in one is not a jump, so they keep footsteps only.
    state = template.state(meta["state"]) if meta.get("state") else {"events": ["footstep"]}
    playback = (manifest["timing"].get("settings") or {}).get("playback") or graph.get("playback") or "once"
    count = len(frames)
    entry = facts.hub_handover(job, "entry", settings, names, 0)
    exit_ = facts.hub_handover(job, "exit", settings, names, count-1)
    checks = validation.get("checks") or {}
    document = {
        "schema": CLIP_SCHEMA, "name": name, "state": meta.get("state"), "transition": meta.get("transition"),
        "kind": meta["kind"], "side": meta.get("side"), "playback": playback,
        "source": {"job_id": job.name, "export_id": exported["export_id"], "validation_status": exported.get("validation_status")},
        "timebase": {"fps": fps, "frame_count": count, "duration_s": sum(seconds), "ticks": sum(ticks)},
        "pixels_per_unit": ppm, "pixels_per_unit_provenance": calibration.get("physical_conversion_provenance"),
        "frames": frames,
        "pages": [page["asset"] for page in manifest["packing"]["pages"]],
        "ground_y_px": facts.ground_y(manifest),
        "direction": (manifest.get("poses") or {}).get("facing") or template.facing.authored,
        "mirrorable": template.facing.mirror != "none",
        "root_motion": {"policy": motion.get("policy"), "apply_authored_travel": bool(motion.get("apply_authored_travel")),
                        "root_offsets_px": motion.get("root_offsets") or [],
                        "steps": [{k: s.get(k) for k in ("from", "to", "dx_px", "forward_px", "speed_px_per_second", "measured")}
                                  for s in travel.get("steps") or []],
                        "drawn_ground_speed_px_per_second": drawn,
                        "drawn_ground_speed_mps": drawn/ppm if drawn is not None and ppm else None,
                        "speed_curve_mps": contract.get("curve_metres_per_second") or [],
                        "entry_speed_mps": contract.get("entry_speed_metres_per_second"),
                        "exit_speed_mps": contract.get("exit_speed_metres_per_second")},
        "camera_offsets_px": facts.frame_camera_offsets(manifest),
        "contacts": facts.contact_starts(manifest),
        "events": facts.derived_events(manifest, state),
        "phases": manifest.get("phases") or [],
        "graph": {"entry_hub": graph.get("entry_hub"), "exit_hub": graph.get("exit_hub"),
                  "windows": [{"frame": w["output_index"], "hub": w.get("hub"), "next_clips": w.get("next_clips") or []}
                              for w in graph.get("windows") or [] if w.get("output_index") is not None],
                  "interrupts": interrupt_ranges(graph.get("interrupt_policy_per_frame") or [])},
        "handover": {"entry": entry, "exit": exit_},
        "validation": {"status": validation.get("status"), "checks": {k: v.get("status") for k, v in checks.items()}},
    }
    return document, exported, root


def write_bundle(data_dir: Path, jobs_dir: Path, profile, template: ControllerTemplate, destination: Path,
                 bindings: dict[str, str] | None = None, overridden: dict[str, str] | None = None,
                 allow_draft: bool = False) -> dict:
    """Write <destination>/<character_id>/ and return a report. bindings maps clip names
    to job IDs (default: what the character graph delivers); overridden names clips
    accepted by hand, with the reason."""
    from .pose_graph import character_graph
    graph = character_graph(profile, jobs_dir, None, template)
    bindings = dict(bindings if bindings is not None else bindings_from_graph(graph, template))
    overridden = dict(overridden or {})
    required = required_clips(template)
    names = {job_id: clip for clip, job_id in bindings.items()}
    blocking, documents = [], []
    for meta in required:
        job_id = bindings.get(meta["clip"])
        if not job_id or not (jobs_dir / job_id).is_dir():
            blocking.append({"clip": meta["clip"], "reason": "missing"})
            continue
        document, exported, root = clip_document(jobs_dir / job_id, meta["clip"], meta, template, names)
        status = document["validation"]["status"]
        if status != "validated" and meta["clip"] not in overridden:
            blocking.append({"clip": meta["clip"], "reason": f"validation {status}", "job_id": job_id})
        if meta["clip"] in overridden:
            document["validation"]["override"] = overridden[meta["clip"]]
        documents.append((document, root))
    if blocking and not allow_draft:
        raise BundleGateError(blocking)

    character = profile.character_id
    final = Path(destination).expanduser().resolve() / character
    staging = final.with_name(f".{character}-{uuid.uuid4().hex[:8]}.tmp")
    staging.mkdir(parents=True)
    try:
        clips = []
        for document, root in documents:
            folder = staging / "clips" / document["name"]
            folder.mkdir(parents=True)
            pages = []
            for n, asset in enumerate(document["pages"]):
                target = f"page_{n:03d}.png"
                shutil.copyfile(root / asset, folder / target)
                pages.append(target)
            document["pages"] = pages
            for extra in ("validation.json", "preview.webp"):
                if (root / extra).is_file():
                    shutil.copyfile(root / extra, folder / extra)
            (folder / "clip.json").write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
            clips.append({"name": document["name"], "state": document["state"], "transition": document["transition"],
                          "kind": document["kind"], "side": document["side"], "path": f"clips/{document['name']}/clip.json",
                          "sha256": _sha256(folder / "clip.json"), "pages": [_sha256(folder / p) for p in pages]})
        ppu = (profile.standing_height/profile.physical_height_metres) if profile.physical_height_metres else None
        index = {
            "schema": BUNDLE_SCHEMA, "character_id": character,
            "profile": {"id": profile.profile_id, "revision": profile.revision},
            "units": {"standing_height_px": profile.standing_height, "physical_height_m": profile.physical_height_metres,
                      "pixels_per_unit": ppu, "unit": "metre"},
            "coordinates": game.COORDINATES, "fps": template.fps, "facing": template.facing.model_dump(),
            "template": {"template_id": template.template_id, "hash": template_hash(template),
                         "default_state": template.default_state,
                         "parameters": [p.model_dump() for p in template.parameters],
                         "states": [{"name": s.name, "kind": s.kind, "clips": s.clips(), "motion_policy": s.motion_policy,
                                     "interrupt": s.interrupt, "speed_range": s.speed_range,
                                     "variants": s.variants.model_dump() if s.variants else None} for s in template.states],
                         "transitions": [{"from": t.from_, "to": t.to, "kind": t.kind, "interrupt": t.interrupt,
                                          "conditions": [c.model_dump() for c in t.conditions],
                                          "clips": [f"{t.name}{s.capitalize() if s else ''}" for s in (t.sides or [None])]
                                          if t.kind == "gait_change" else []} for t in template.transitions],
                         "events": {k: v.model_dump() for k, v in template.events.items()}},
            "clips": clips,
            "graph": {"coverage": graph["coverage"], "controller": graph.get("controller")},
            "gate": {"status": "draft" if blocking else "validated", "blocking": blocking,
                     "overridden": overridden},
            "provenance": {"created_at": datetime.now(timezone.utc).isoformat(), "writer": "SpriteTake Studio character_bundle"},
        }
        (staging / f"{character}{INDEX_SUFFIX}").write_text(json.dumps(index, indent=2, allow_nan=False), encoding="utf-8")
        old = None
        if final.exists():
            if not (final / f"{character}{INDEX_SUFFIX}").is_file():
                raise ValueError(f"{final} exists and is not a character bundle; choose another destination.")
            old = final.with_name(f".{character}-{uuid.uuid4().hex[:8]}.old")
            final.rename(old)
        staging.rename(final)
        if old:
            shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"path": str(final), "index": str(final / f"{character}{INDEX_SUFFIX}"), "gate": index["gate"],
            "clips": [c["name"] for c in clips]}
