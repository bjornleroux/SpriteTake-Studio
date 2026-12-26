"""Pose graph: hubs are nodes, clips are edges.

Clips declare entry/exit hubs, exit windows and interrupt policies; the graph
manifest and coverage report are built from SpriteTake Studio exports and, when
configured, existing external animation packages.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .game_models import CharacterProfile

GRAPH_SCHEMA = "sprite-studio-pose-graph/1"


def _distance(a, b):
    return None if a is None or b is None else float(np.hypot(a["x"]-b["x"], a["y"]-b["y"]))


def pose_distance(position: dict, hub) -> dict:
    """Compare a measured local pose with a hub's pose description."""
    if hub is None:
        return {"status": "failed", "reason": "Hub is not defined in the character profile."}
    if hub.pose is None:
        return {"status": "unchecked", "reason": f"Hub {hub.name} has no pose description yet."}
    parts = {}
    for name in ("upper_body", "left_foot", "right_foot"):
        target = getattr(hub.pose, name)
        if target is not None:
            parts[name] = _distance(position.get(name), target.model_dump())
    measured = {k: v for k, v in parts.items() if v is not None}
    if not measured:
        return {"status": "unchecked", "reason": "No comparable measurements (annotate the feet or describe the hub's upper body).",
                "distances_px": parts}
    return {"distances_px": parts, "max_distance_px": max(measured.values())}


def check_pose(position: dict, hub, tolerance: float) -> dict:
    result = pose_distance(position, hub)
    if "max_distance_px" in result:
        result["status"] = "passed" if result["max_distance_px"] <= tolerance else "failed"
        result["tolerance_px"] = tolerance
    return result


def interrupt_policies(settings, items) -> tuple[list[str], list[dict]]:
    """Per-frame interrupt policy; unspecified frames are reported, not guessed."""
    ids = [i["item_id"] for i in items]
    policies = ["unspecified"]*len(items)
    problems = []
    for rule in settings.graph.interrupts:
        if rule.start_item_id not in ids or rule.end_item_id not in ids:
            problems.append({"rule": rule.model_dump(), "reason": "Range boundary is not in this export."})
            continue
        start, end = ids.index(rule.start_item_id), len(ids)-1-ids[::-1].index(rule.end_item_id)
        if end < start:
            problems.append({"rule": rule.model_dump(), "reason": "Range ends before it starts."})
            continue
        for n in range(start, end+1):
            if policies[n] not in ("unspecified", rule.policy):
                problems.append({"rule": rule.model_dump(), "frame": n, "reason": f"Conflicts with {policies[n]}."})
            policies[n] = rule.policy
    return policies, problems


def clip_graph(settings, profile: CharacterProfile, items, positions, playback: str) -> tuple[dict, dict]:
    """Graph section of a clip manifest and its validation check."""
    hubs = {h.name: h for h in profile.hubs}
    tolerance = profile.pose_tolerance
    ids = [i["item_id"] for i in items]
    entry, exit_ = settings.controls.entry_hub, settings.controls.exit_hub
    checks = []
    entry_check = check_pose(positions[0], hubs.get(entry), tolerance) if entry else {"status": "failed", "reason": "No entry hub declared."}
    exit_index = 0 if playback == "loop" else len(items)-1  # a loop exits where it wraps
    exit_check = check_pose(positions[exit_index], hubs.get(exit_), tolerance) if exit_ else {"status": "failed", "reason": "No exit hub declared."}
    checks += [("entry", entry_check), ("exit", exit_check)]
    windows = []
    for window in settings.graph.windows:
        if window.item_id not in ids:
            result = {"status": "failed", "reason": "Window frame is not in this export."}
            windows.append(window.model_dump() | result | {"output_index": None})
        else:
            index = ids.index(window.item_id)
            result = check_pose(positions[index], hubs.get(window.hub), tolerance)
            windows.append(window.model_dump() | result | {"output_index": index})
        checks.append((f"window {window.hub}", result))
    # The exit is always a window, so a consumer never needs a separate rule for it.
    if exit_ and not any(w["output_index"] == exit_index and w["hub"] == exit_ for w in windows):
        windows.append({"item_id": ids[exit_index], "hub": exit_, "next_clips": [], "output_index": exit_index,
                        "implicit": "clip exit"} | exit_check)
    distances = {}
    for name in settings.graph.distance_hubs:
        hub = hubs.get(name)
        values = [pose_distance(p, hub).get("max_distance_px") for p in positions]
        distances[name] = {"distance_px": values,
                           "frames_within_tolerance": [n for n, v in enumerate(values) if v is not None and v <= tolerance],
                           "tolerance_px": tolerance}
    policies, problems = interrupt_policies(settings, items)
    statuses = [c["status"] for _, c in checks]
    unspecified = [n for n, p in enumerate(policies) if p == "unspecified"]
    status = "failed" if "failed" in statuses or problems else (
        "unchecked" if "unchecked" in statuses or unspecified else "passed")
    graph = {"clip_name": settings.graph.clip_name, "entry_hub": entry, "exit_hub": exit_,
             "playback": playback, "side": settings.graph.side, "windows": windows,
             "interrupt_policy_per_frame": policies, "hub_distances": distances,
             "entry_pose_check": entry_check, "exit_pose_check": exit_check}
    check = {"status": status,
             "reason": "Entry, exit and window poses against hubs; interrupt policy for every frame." + (
                 f" Frames without a policy: {unspecified}." if unspecified else ""),
             "evidence": {"checks": {k: v for k, v in checks}, "interrupt_problems": problems}}
    return graph, check


# --- character graph -----------------------------------------------------------

def hub_group(name: str | None, profile: CharacterProfile) -> tuple[str | None, str]:
    if name is None:
        return None, "missing"
    for hub in profile.hubs:
        if hub.name == name:
            return hub.group or hub.name, "profile hub"
    groups = sorted({h.group or h.name for h in profile.hubs}, key=len, reverse=True)
    for group in groups:
        if name.lower().startswith(group.lower()):
            return group, f"inferred from name prefix '{group}'"
    return name, "unknown hub; treated as its own group"


def hub_side(name: str | None, profile: CharacterProfile) -> str | None:
    hub = next((h for h in profile.hubs if h.name == name), None)
    if hub and hub.side:
        return hub.side
    lowered = (name or "").lower()
    return "left" if "left" in lowered else ("right" if "right" in lowered else None)


def sprite_studio_clips(jobs_dir: Path, profile_id: str) -> list[dict]:
    clips = []
    for job in sorted(p for p in jobs_dir.iterdir() if p.is_dir()) if jobs_dir.is_dir() else []:
        export = _read(job / "game_export.json")
        workflow = _read(job / "game_workflow.json")
        if not export or not workflow or workflow.get("profile_id") != profile_id:
            continue
        manifest = _read(Path(export["asset_path"]) / "animation.json") or {}
        graph = manifest.get("graph") or {}
        clips.append({"clip": graph.get("clip_name") or manifest.get("identity", {}).get("clip_name") or job.name,
                      "source": "sprite_studio", "job_id": job.name, "export_id": export.get("export_id"),
                      "entry_hub": graph.get("entry_hub"), "exit_hub": graph.get("exit_hub"),
                      "playback": graph.get("playback"), "side": graph.get("side"),
                      "windows": graph.get("windows", []), "interrupt_policy_per_frame": graph.get("interrupt_policy_per_frame", []),
                      "speed_contract": manifest.get("speed_contract"), "validation_status": export.get("validation_status")})
    return clips


def package_clips(root: Path) -> list[dict]:
    """Clips from external package folders: <clip>/animation.json with entry_hub/exit_hub (read-only)."""
    clips = []
    for path in sorted(root.glob("*/animation.json")):
        data = _read(path) or {}
        if "entry_hub" not in data:
            continue
        entry, exit_ = data.get("entry_hub") or {}, data.get("exit_hub") or {}
        clips.append({"clip": data.get("name") or path.parent.name, "source": "external_package", "path": str(path.parent),
                      "entry_hub": entry.get("hub"), "exit_hub": exit_.get("hub"),
                      "playback": "loop" if data.get("loop") else "once", "side": None,
                      "windows": [], "interrupt_policy_per_frame": [], "speed_contract": None,
                      "validation_status": "external; not validated by SpriteTake Studio graph checks"})
    return clips


def character_graph(profile: CharacterProfile, jobs_dir: Path, package_roots: list[str] | None = None,
                    template=None) -> dict:
    """Hubs, clips, edges and coverage; with a controller template, also its per-state coverage."""
    graph = _character_graph(profile, jobs_dir, package_roots)
    if template is not None:
        from .controller_template import template_coverage
        graph["controller"] = template_coverage(template, graph)
    return graph


def _character_graph(profile: CharacterProfile, jobs_dir: Path, package_roots: list[str] | None = None) -> dict:
    roots = list(dict.fromkeys(list(package_roots or [])+profile.external_package_roots))
    clips = sprite_studio_clips(jobs_dir, profile.profile_id)
    for root in roots:
        clips += package_clips(Path(root).expanduser())
    nodes = {}
    for hub in profile.hubs:
        nodes[hub.name] = {"hub": hub.name, "group": hub.group or hub.name, "side": hub.side,
                           "artwork": {"job_id": hub.job_id, "source_id": hub.source_id} if hub.job_id else None,
                           "pose": hub.pose.model_dump() if hub.pose else None, "source": "profile"}
    edges = []
    for clip in clips:
        for key in ("entry_hub", "exit_hub"):
            name = clip[key]
            group, how = hub_group(name, profile)
            clip[key.replace("hub", "group")] = group
            clip[key.replace("hub", "group_provenance")] = how
            if name and name not in nodes:
                nodes[name] = {"hub": name, "group": group, "side": hub_side(name, profile), "artwork": None,
                               "pose": None, "source": how}
        clip["entry_side"] = clip.get("side") if clip.get("side") in ("left", "right") else hub_side(clip["entry_hub"], profile)
        edges.append({"from": clip["entry_hub"], "to": clip["exit_hub"], "from_group": clip["entry_group"],
                      "to_group": clip["exit_group"], "clip": clip["clip"], "playback": clip["playback"]})
    return {"schema": GRAPH_SCHEMA, "character_id": profile.character_id, "profile_id": profile.profile_id,
            "profile_revision": profile.revision, "hubs": list(nodes.values()), "clips": clips, "edges": edges,
            "package_roots": roots, "coverage": coverage(profile, clips, nodes)}


def coverage(profile: CharacterProfile, clips: list[dict], nodes: dict) -> dict:
    transitions = [c for c in clips if c["entry_group"] and c["exit_group"] and c["entry_group"] != c["exit_group"]]
    present = {(c["entry_group"], c["exit_group"]) for c in transitions}
    groups = {n["group"] for n in nodes.values()}
    leaving = {c["entry_group"] for c in transitions}
    reaching = {c["exit_group"] for c in transitions}
    missing = [{"from": a, "to": b} for a, b in profile.required_edges
               if (hub_group(a, profile)[0], hub_group(b, profile)[0]) not in present]
    variants = []
    gait_groups = {h.group for h in profile.hubs if h.side}
    for a, b in sorted(present):
        if a not in gait_groups:
            continue
        sides = {c["entry_side"] for c in transitions if (c["entry_group"], c["exit_group"]) == (a, b)}
        known = sides & {"left", "right"}
        variants.append({"from": a, "to": b, "entry_sides": sorted(s for s in sides if s) or None,
                         "status": "both" if known == {"left", "right"} else (
                             "single_variant: may wait up to a full cycle" if known else "entry side not declared"),
                         })
    return {"missing_edges": missing,
            "clips_without_hubs": sorted(c["clip"] for c in clips if not (c["entry_hub"] and c["exit_hub"])),
            "hubs_that_cannot_be_left": sorted(g for g in groups if g not in leaving),
            "hubs_that_cannot_be_reached": sorted(g for g in groups if g not in reaching),
            "gait_exit_variants": variants,
            "level": "hub groups (left/right contacts of one gait form one group)"}


def legal_transitions(graph: dict, clip: str, frame: int) -> list[dict]:
    """Where and to which clips a request made at this frame can lead, from the graph manifest alone.

    committed / wait_for_window / unspecified: the next window (loops wrap).
    cancel_anywhere: this frame itself, to any hub the game chooses."""
    entry = next((c for c in graph["clips"] if c["clip"] == clip), None)
    if entry is None:
        return []
    policies = entry.get("interrupt_policy_per_frame") or []
    policy = policies[frame] if frame < len(policies) else "unspecified"
    if policy == "cancel_anywhere":
        return [{"at_frame": frame, "hub": None, "policy": policy, "clips": [],
                 "note": "Leave now to any hub the game chooses."}]
    windows = sorted((w for w in entry.get("windows", []) if w.get("output_index") is not None), key=lambda w: w["output_index"])
    upcoming = [w for w in windows if w["output_index"] >= frame]
    if not upcoming and entry.get("playback") == "loop":
        upcoming = windows  # loops wrap to their first window
    result = []
    for window in upcoming[:1]:
        targets = window.get("next_clips") or [c["clip"] for c in graph["clips"]
                                               if c["entry_hub"] == window["hub"] and c["clip"] != clip]
        result.append({"at_frame": window["output_index"], "hub": window["hub"], "policy": policy, "clips": targets,
                       "wraps": window["output_index"] < frame})
    return result


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None
