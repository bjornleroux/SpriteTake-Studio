"""Verify a sprite-studio-character/1 bundle the way an engine importer would read it.

    python tools/verify_character_bundle.py <bundle folder or .sscharacter file>

Checks hashes, schemas (with jsonschema when installed), that every frame's atlas
rect lies on its page and holds visible pixels, exact timing (whole ticks within
half a tick of the clip's duration), event, window and interrupt ranges, and that
every state and gait change of the template resolves to a clip. Exit code 1 when
anything fails; the problems are printed one per line.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "docs" / "schemas"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _schema_problems(document: dict, schema_file: str, label: str) -> list[str]:
    try:
        import jsonschema
    except ImportError:
        return []
    schema = json.loads((SCHEMAS / schema_file).read_text(encoding="utf-8"))
    return [f"{label}: schema: {'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
            for e in jsonschema.Draft202012Validator(schema).iter_errors(document)]


def verify_clip(folder: Path, clip: dict, index: dict) -> list[str]:
    name = clip["name"]
    problems = []
    path = folder / clip["path"]
    if not path.is_file():
        return [f"{name}: {clip['path']} is missing"]
    if _sha(path) != clip["sha256"]:
        problems.append(f"{name}: clip.json hash does not match the index")
    document = json.loads(path.read_text(encoding="utf-8"))
    problems += _schema_problems(document, "sprite-studio-clip-1.schema.json", name)
    pages = []
    for n, page in enumerate(document["pages"]):
        page_path = path.parent / page
        if not page_path.is_file():
            problems.append(f"{name}: page {page} is missing")
            pages.append(None)
            continue
        if n < len(clip.get("pages", [])) and _sha(page_path) != clip["pages"][n]:
            problems.append(f"{name}: page {page} hash does not match the index")
        pages.append(Image.open(page_path).convert("RGBA"))
    frames = document["frames"]
    fps = document["timebase"]["fps"]
    count = len(frames)
    if count != document["timebase"]["frame_count"]:
        problems.append(f"{name}: frame_count {document['timebase']['frame_count']} but {count} frames")
    duration = sum(f["duration_s"] for f in frames)
    if abs(duration-document["timebase"]["duration_s"]) > 1e-9:
        problems.append(f"{name}: frame durations add up to {duration}, not {document['timebase']['duration_s']}")
    ticks = sum(f["ticks"] for f in frames)
    if ticks != document["timebase"]["ticks"] or abs(ticks/fps-duration) > .5/fps+1e-9:
        problems.append(f"{name}: {ticks} ticks at {fps} fps do not match {duration:.4f} s")
    elapsed = 0.0
    for f in frames:
        if abs(f["time_s"]-elapsed) > 1e-9:
            problems.append(f"{name}: frame {f['index']} starts at {f['time_s']}, expected {elapsed}")
            break
        elapsed += f["duration_s"]
        if f["empty"]:
            continue
        rect, trim, size = f["rect"], f["trim_rect"], f["logical_size"]
        page = pages[f["page"]] if f["page"] is not None and f["page"] < len(pages) else None
        if page is None:
            problems.append(f"{name}: frame {f['index']} names a missing page")
            continue
        if rect["x"] < 0 or rect["y"] < 0 or rect["x"]+rect["width"] > page.width or rect["y"]+rect["height"] > page.height:
            problems.append(f"{name}: frame {f['index']} rect lies outside its page")
            continue
        if (rect["width"], rect["height"]) != (trim["width"], trim["height"]):
            problems.append(f"{name}: frame {f['index']} atlas rect and trim rect differ in size")
        if trim["x"] < 0 or trim["y"] < 0 or trim["x"]+trim["width"] > size["width"] or trim["y"]+trim["height"] > size["height"]:
            problems.append(f"{name}: frame {f['index']} trim rect lies outside the logical frame")
        crop = page.crop((rect["x"], rect["y"], rect["x"]+rect["width"], rect["y"]+rect["height"]))
        if crop.getchannel("A").getbbox() is None:
            problems.append(f"{name}: frame {f['index']} is marked visible but its atlas rect is transparent")
        pivot, unity = f["pivot_px"], f["pivot_norm_unity"]
        expected = [(pivot["x"]-trim["x"])/trim["width"], 1-(pivot["y"]-trim["y"])/trim["height"]]
        if unity is None or max(abs(a-b) for a, b in zip(unity, expected)) > 1e-6:
            problems.append(f"{name}: frame {f['index']} Unity pivot does not match its pixel pivot")
    for event in document["events"]:
        if not 0 <= event["frame"] < count:
            problems.append(f"{name}: event {event['name']} at frame {event['frame']} is outside the clip")
    for window in document["graph"]["windows"]:
        if not 0 <= window["frame"] < count:
            problems.append(f"{name}: window at frame {window['frame']} is outside the clip")
    covered = 0
    for interrupt in document["graph"]["interrupts"]:
        if interrupt["start"] != covered or interrupt["end"] < interrupt["start"]:
            problems.append(f"{name}: interrupt ranges do not cover the clip in order")
            break
        covered = interrupt["end"]+1
    else:
        if document["graph"]["interrupts"] and covered != count:
            problems.append(f"{name}: interrupt ranges cover {covered} of {count} frames")
    ppu = document.get("pixels_per_unit") or index["units"].get("pixels_per_unit")
    if not ppu or ppu <= 0:
        problems.append(f"{name}: no positive pixels_per_unit (set the profile's physical height)")
    if document["mirrorable"] != (index["facing"]["mirror"] != "none"):
        problems.append(f"{name}: mirrorable disagrees with the bundle's facing policy")
    return problems


def verify(target: Path) -> list[str]:
    target = Path(target)
    index_path = target if target.suffix == ".sscharacter" else next(target.glob("*.sscharacter"), None)
    if index_path is None or not index_path.is_file():
        return [f"No .sscharacter index in {target}"]
    folder = index_path.parent
    index = json.loads(index_path.read_text(encoding="utf-8"))
    problems = _schema_problems(index, "sprite-studio-character-1.schema.json", index_path.name)
    if index.get("schema") != "sprite-studio-character/1":
        problems.append(f"Unknown bundle schema {index.get('schema')}")
    clips = {c["name"]: c for c in index["clips"]}
    blocked = {b["clip"] for b in index["gate"]["blocking"] if b["reason"] == "missing"}
    template = index["template"]
    states = {s["name"] for s in template["states"]}
    if template["default_state"] not in states:
        problems.append(f"Default state {template['default_state']} is not a state")
    for state in template["states"]:
        for clip in state["clips"]:
            if clip not in clips and clip not in blocked:
                problems.append(f"State {state['name']} needs clip {clip}, which is neither in the bundle nor listed as missing")
    for transition in template["transitions"]:
        if transition["from"] not in states or transition["to"] not in states:
            problems.append(f"Transition {transition['from']} -> {transition['to']} names an unknown state")
        for clip in transition["clips"]:
            if clip not in clips and clip not in blocked:
                problems.append(f"Transition {transition['from']} -> {transition['to']} needs clip {clip}")
    if index["gate"]["status"] == "validated" and index["gate"]["blocking"]:
        problems.append("Gate says validated but lists blocking clips")
    for clip in index["clips"]:
        problems += verify_clip(folder, clip, index)
    return problems


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    found = verify(Path(sys.argv[1]))
    print("\n".join(found) if found else "Bundle verified.")
    sys.exit(1 if found else 0)
