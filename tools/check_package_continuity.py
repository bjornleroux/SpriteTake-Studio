"""Run SpriteTake Studio's positional continuity check on delivered packages.

Works on any package whose animation.json carries a `packing` section with
atlas/trim rectangles and pivots (SpriteTake Studio game exports, and external
packages using the same packing contract). Read-only.

Example:
    python tools/check_package_continuity.py packages/StandToWalk --linked packages/Walk
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.atlas import reconstruct  # noqa: E402
from app import continuity as cont  # noqa: E402


def load(package: Path):
    manifest = json.loads((package / "animation.json").read_text(encoding="utf-8"))
    packing = manifest["packing"]
    pages = [Image.open(package / page["asset"]).convert("RGBA") for page in packing["pages"]]
    frames = [reconstruct(record, pages) for record in packing["frames"]]
    pivots = [record["pivot"] for record in packing["frames"]]
    loop = bool(manifest.get("loop")) or manifest.get("timing", {}).get("settings", {}).get("playback") == "loop"
    height = manifest.get("standing_height_px") or (manifest.get("calibration") or {}).get("observed_standing_height")
    metres = manifest.get("physical_height_metres") or (manifest.get("calibration") or {}).get("physical_height_metres")
    return manifest, frames, pivots, loop, (height/metres if height and metres else None)


def measure(package: Path):
    manifest, frames, pivots, loop, px_m = load(package)
    positions = cont.local_positions(frames, pivots)
    return manifest, positions, cont.positional_steps(positions, loop), px_m, frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("packages", nargs="+", type=Path)
    parser.add_argument("--linked", action="append", type=Path, default=[], help="neighbouring loop package(s) used as reference")
    parser.add_argument("--factor", type=float, default=1.5)
    parser.add_argument("--axis", choices=["both", "horizontal"], default="both",
                        help="horizontal ignores vertical posture changes such as crouching")
    parser.add_argument("--full", action="store_true", help="include per-frame positions and steps")
    args = parser.parse_args(argv)
    links = []
    for package in args.linked:
        _, _, steps, _, _ = measure(package)
        size, a, b = cont.largest_step(steps, args.axis)
        links.append({"package": str(package), "largest_step_px": size, "largest_step_frames": [a, b]})
    reference = {"largest_step_px": max((l["largest_step_px"] for l in links if l["largest_step_px"] is not None), default=None),
                 "provenance": "largest upper-body step of the linked package(s)", "linked": links} if links else None
    results, failed = [], False
    for package in args.packages:
        manifest, positions, steps, px_m, frames = measure(package)
        report = cont.continuity_report(positions, steps, reference, args.factor, px_m, axis=args.axis)
        differences = cont.image_differences(frames)
        report["image_difference_maximum"] = max(differences, default=None)
        if not args.full:
            report.pop("positions")
            report["steps"] = [{"from": s["from"], "to": s["to"], "upper_body_px": round(s["upper_body_px"], 2),
                                "dx_px": round(s["upper_body_dx_px"], 2), "dy_px": round(s["upper_body_dy_px"], 2)}
                               for s in report["steps"] if s["upper_body_px"] is not None]
        results.append({"package": str(package), "name": manifest.get("name") or package.name} | report)
        failed |= report["status"] == "failed"
    print(json.dumps(results, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
