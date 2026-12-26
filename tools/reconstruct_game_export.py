"""Standalone consumer example: no SpriteTake Studio imports or internal knowledge."""
import argparse
import json
from pathlib import Path
from PIL import Image


def reconstruct_package(folder: Path, output: Path):
    manifest = json.loads((folder / "animation.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported animation schema version.")
    pages = [Image.open(folder / p["asset"]).convert("RGBA") for p in manifest["packing"]["pages"]]
    output.mkdir(parents=True, exist_ok=True)
    sequence = []
    for record, timing in zip(manifest["packing"]["frames"], manifest["timing"]["frames"]):
        n = record["output_index"]
        size = record["logical_size"]
        frame = Image.new("RGBA", (size["width"], size["height"]))
        if not record["empty"]:
            rect, trim = record["atlas_rect"], record["trim_rect"]
            pixels = pages[record["page"]].crop((rect["x"], rect["y"], rect["x"]+rect["width"], rect["y"]+rect["height"]))
            frame.paste(pixels, (trim["x"], trim["y"]))
        frame.save(output / f"frame_{n:03d}.png")
        root = manifest["motion"]["root_offsets"][n]
        sequence.append({"output_index": n, "duration_seconds": timing["duration_seconds"], "pivot": record["pivot"],
                         "authored_root_to_apply": root if manifest["motion"]["policy"] == "authored_root" else [0, 0],
                         "events": [e for e in manifest["interactions"]["events"] if e["output_index"] == n]})
    (output / "playback.json").write_text(json.dumps({"sequence": sequence, "motion_policy": manifest["motion"]["policy"]}, indent=2))
    for page in pages:
        page.close()
    return sequence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reconstruct_package(args.package, args.output)
