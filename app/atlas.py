"""Deterministic, unrotated MaxRects packing with lossless pixel placement."""
from pathlib import Path
import numpy as np
from PIL import Image


def canonical_rgba(image: Image.Image) -> Image.Image:
    pixels = np.array(image.convert("RGBA"), copy=True)
    pixels[pixels[:, :, 3] == 0, :3] = 0
    return Image.fromarray(pixels, "RGBA")


def split_free(free, used):
    ux, uy, uw, uh = used
    result = []
    for x, y, w, h in free:
        if ux >= x+w or ux+uw <= x or uy >= y+h or uy+uh <= y:
            result.append((x, y, w, h))
            continue
        if ux > x:
            result.append((x, y, ux-x, h))
        if ux+uw < x+w:
            result.append((ux+uw, y, x+w-ux-uw, h))
        if uy > y:
            result.append((x, y, w, uy-y))
        if uy+uh < y+h:
            result.append((x, uy+uh, w, y+h-uy-uh))
    result = sorted(set(r for r in result if r[2] > 0 and r[3] > 0))
    return [r for r in result if not any(r != o and r[0] >= o[0] and r[1] >= o[1]
            and r[0]+r[2] <= o[0]+o[2] and r[1]+r[3] <= o[1]+o[3] for o in result)]


def pack_frames(frames: list[Image.Image], pivots: list[dict], directory: Path,
                page_size: int = 2048, gutter: int = 2) -> dict:
    records = []
    crops = {}
    for index, image in enumerate(frames):
        image = canonical_rgba(image)
        box = image.getchannel("A").getbbox()
        record = {"output_index": index, "logical_size": {"width": image.width, "height": image.height},
                  "pivot": pivots[index], "empty": box is None, "page": None, "atlas_rect": None,
                  "trim_rect": None}
        if box:
            x0, y0, x1, y1 = box
            crop = image.crop(box)
            if crop.width+2*gutter > page_size or crop.height+2*gutter > page_size:
                raise ValueError("A visible frame plus gutters exceeds page_size. Increase the page limit; scale is preserved.")
            crops[index] = crop
            record["trim_rect"] = {"x": x0, "y": y0, "width": crop.width, "height": crop.height}
        records.append(record)
    free_pages = []
    placements = []
    for index in sorted(crops, key=lambda i: (-max(crops[i].size), -crops[i].width*crops[i].height, i)):
        crop = crops[index]
        w, h = crop.width+2*gutter, crop.height+2*gutter
        candidates = [(min(fw-w, fh-h), max(fw-w, fh-h), p, y, x)
                      for p, free in enumerate(free_pages) for x, y, fw, fh in free if fw >= w and fh >= h]
        if not candidates:
            free_pages.append([(0, 0, page_size, page_size)])
            p, x, y = len(free_pages)-1, 0, 0
        else:
            _, _, p, y, x = min(candidates)
        free_pages[p] = split_free(free_pages[p], (x, y, w, h))
        placements.append((index, p, x, y, w, h))
        records[index].update(page=p, atlas_rect={"x": x+gutter, "y": y+gutter,
                                                  "width": crop.width, "height": crop.height})
    pages = []
    stored = sum(c.width*c.height for c in crops.values())
    allocated = sum(w*h for _, _, _, _, w, h in placements)
    directory.mkdir(parents=True, exist_ok=True)
    for p in range(len(free_pages)):
        items = [item for item in placements if item[1] == p]
        width = max(x+w for _, _, x, _, w, _ in items)
        height = max(y+h for _, _, _, y, _, h in items)
        if width*height > 64_000_000:
            raise ValueError("Atlas page exceeds the 64 million pixel memory limit.")
        page = Image.new("RGBA", (width, height))
        for index, _, x, y, w, h in items:
            crop = crops[index]
            # No mask: alpha_composite would change partially transparent RGBA bytes.
            page.paste(crop, (x+gutter, y+gutter))
            if gutter:
                padded = np.pad(np.asarray(crop), ((gutter, gutter), (gutter, gutter), (0, 0)), mode="edge")
                page.paste(Image.fromarray(padded, "RGBA"), (x, y))
        name = f"atlas_{p:03d}.png"
        page.save(directory / name)
        pages.append({"page": p, "asset": name, "width": width, "height": height})
    total = sum(p["width"]*p["height"] for p in pages)
    return {"mode": "atlas", "pages": pages, "frames": records, "gutter": gutter,
            "frame_count": len(frames), "visible_pixel_area": sum(int(np.count_nonzero(np.asarray(f.convert('RGBA'))[:, :, 3])) for f in frames),
            "cropped_padding_area": sum(f.width*f.height for f in frames)-stored,
            "stored_pixel_area": stored, "gutter_pixel_area": allocated-stored,
            "packing_waste_area": total-allocated, "page_pixel_area": total}


def reconstruct(record: dict, pages: list[Image.Image]) -> Image.Image:
    size = record["logical_size"]
    frame = Image.new("RGBA", (size["width"], size["height"]))
    if not record["empty"]:
        rect, trim = record["atlas_rect"], record["trim_rect"]
        crop = pages[record["page"]].crop((rect["x"], rect["y"], rect["x"]+rect["width"], rect["y"]+rect["height"]))
        frame.paste(crop, (trim["x"], trim["y"]))
    return frame
