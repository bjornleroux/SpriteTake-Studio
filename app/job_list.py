"""The saved animations, newest first, with a name and picture each: what the job picker shows."""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

JOB_ID = re.compile(r"[a-f0-9]{12}")
_H3_LAYOUT = ("subject_definitions", "How the ", "For the target video")
# What was asked for, where the prompt kept only the full H3 layout: in its timeline, else after its camera line.
_TIMED_ACTION = re.compile(r"the character (?:repeats the motion continuously|performs the motion once): (.+?)\.?\s+From \d+(?:\.\d+)?s to ", re.S)
_CAMERA_LINE = "static shot for the whole video. "
_CLIP_NAME = re.compile(r'"clip_name":\s*("(?:[^"\\]|\\.)*")')
_cache: dict[tuple[str, str], tuple[int, object]] = {}
_warmed: set[Path] = set()


def _cached(path: Path, name: str, read):
    """read(file contents), kept until the file changes: there can be hundreds of jobs."""
    try:
        stamp = path.stat().st_mtime_ns
        known = _cache.get((str(path), name))
        if known is None or known[0] != stamp:
            known = _cache[(str(path), name)] = (stamp, read(json.loads(path.read_text(encoding="utf-8"))))
        return known[1]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _clip_name(folder: Path, export: dict) -> str:
    """The name the animation was last exported under. It stands at the top of a file that can be large."""
    with (folder / "game_exports" / export["export_id"] / "animation.json").open(encoding="utf-8") as manifest:
        found = _CLIP_NAME.search(manifest.read(4096))
    return json.loads(found[1]) if found else ""


def _action(generation: dict) -> str:
    text = (generation.get("action") or (generation.get("motion_source") or {}).get("prompt")
            or (generation.get("source_endpoints") or {}).get("prompt") or "")
    if not text:
        text = full = generation.get("effective_prompt") or ""
        if full.startswith(_H3_LAYOUT):
            if asked := _TIMED_ACTION.search(full):
                text = asked[1]
            else:
                text = full.partition(_CAMERA_LINE)[2] or full
                if text.startswith("The character begins in the position"):
                    text = text.partition(". ")[2]
    return " ".join(text.split()) or "Generated animation"


def _shorten(text: str) -> str:
    return text if len(text) <= 110 else text[:109].rsplit(" ", 1)[0] + "…"


def asked_for(generation: dict) -> str:
    return _shorten(_action(generation))


def _shape(manifest: dict) -> dict:
    return {"frames": int(manifest["frame_count"]), "fps": manifest["fps"], "thumbnail": manifest["frame_urls"][0]}


def _entry(folder: Path, modified: float) -> dict | None:
    shape = _cached(folder / "manifest.json", "shape", _shape)
    if shape is None:
        return None
    base = f"/jobs/{folder.name}/"
    return {"job_id": folder.name, "title": " · ".join(map(_shorten, names(folder))), "modified_at": modified, "frames": shape["frames"], "fps": shape["fps"],
            "thumbnail": base + shape["thumbnail"], "calibrated": (folder / "game_workflow.json").is_file()}


def names(folder: Path) -> list[str]:
    """What the animation is known by: its clip name, what was asked for, the file it came from."""
    found = (_cached(folder / "game_export.json", "clip", lambda export: _clip_name(folder, export)),
             _cached(folder / "generation.json", "action", _action), _cached(folder / "source.json", "file", lambda source: source.get("file_name")))
    return list(dict.fromkeys(filter(None, found))) or ["Imported animation"]


def listing(jobs_dir: Path, search: str = "", offset: int = 0, limit: int = 40) -> dict:
    found = []
    for path in jobs_dir.glob("*/manifest.json"):
        try:
            if JOB_ID.fullmatch(path.parent.name):
                found.append((path.stat().st_mtime, path.parent))
        except OSError:
            continue  # deleted a moment ago
    found.sort(key=lambda item: item[0], reverse=True)
    if jobs_dir not in _warmed:  # read the names now, so that the first search does not have to
        _warmed.add(jobs_dir)
        threading.Thread(target=lambda: [names(folder) for _, folder in found], name="job-names", daemon=True).start()
    if words := search.lower().split():
        found = [item for item in found if all(word in " ".join([*names(item[1]), item[1].name]).lower() for word in words)]
        found.sort(key=lambda item: item[1].name != search.strip().lower())  # an ID can also stand in another animation's name
    page = [_entry(folder, modified) for modified, folder in found[offset:offset + limit]]
    return {"jobs": [entry for entry in page if entry], "total": len(found)}
