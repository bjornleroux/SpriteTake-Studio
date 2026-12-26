from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageFilter

from .subjects import cut, cut_of, is_body, of as subject_of

_JSON_FILE_LOCK = threading.RLock()


@dataclass
class VideoInfo:
    width: int
    height: int
    source_fps: float
    source_frames: int
    duration_seconds: float
    selected_indices: list[int]
    rejected_indices: list[int] = field(default_factory=list)
    position_lock: bool = True
    master_width: int = 0
    master_height: int = 0
    loop_terminal_excluded: bool = False
    selected_timestamps: list[float] = field(default_factory=list)
    timestamp_provenance: str = "source index / source rate"
    processing_settings: dict = field(default_factory=dict)


@dataclass
class ExportInfo:
    frame_urls: list[str]
    sprite_sheet_url: str
    animation_url: str
    manifest_url: str
    frame_count: int
    columns: int
    rows: int
    cell_size: int
    fps: float
    downscale_mode: str
    frame_width: int = 0
    frame_height: int = 0
    sheet_width: int = 0
    sheet_height: int = 0


MAX_EXPORT_PIXELS = 64_000_000
MAX_FRAME_DIMENSION = 16383  # Animated WebP's format limit.


def export_layout(frame_count: int, columns: int, cell_size: int,
                  frame_width: int | None = None, frame_height: int | None = None,
                  sheet_width: int | None = None, sheet_height: int | None = None) -> tuple[int, int, int, int, int]:
    """Resolve an exact canvas and reject impossible layouts before allocation."""
    if frame_count < 1 or columns < 1 or columns > 256:
        raise ValueError("Select at least one frame and between 1 and 256 columns.")
    rows = math.ceil(frame_count / columns)
    width = frame_width if frame_width is not None else (sheet_width // columns if sheet_width is not None else cell_size)
    height = frame_height if frame_height is not None else (sheet_height // rows if sheet_height is not None else cell_size)
    if not 1 <= width <= MAX_FRAME_DIMENSION or not 1 <= height <= MAX_FRAME_DIMENSION:
        raise ValueError("Frame width and height must be between 1 and 16383 pixels.")
    sw = sheet_width if sheet_width is not None else columns * width
    sh = sheet_height if sheet_height is not None else rows * height
    if sw < columns * width or sh < rows * height:
        raise ValueError("The sheet canvas is too small for the requested frame grid.")
    if sw * sh > MAX_EXPORT_PIXELS or frame_count * width * height > MAX_EXPORT_PIXELS:
        raise ValueError("Sheet and combined animation frames must each fit within 64 million pixels.")
    return width, height, sw, sh, rows


def fit_export_frame(image: Image.Image, width: int, height: int, mode: str) -> Image.Image:
    """Contain the master in a rectangular cell, keeping its bottom-centre anchor."""
    if mode not in {"crisp", "smooth", "nearest"}:
        raise ValueError("Downscale mode must be crisp, smooth or nearest.")
    scale = min(width / image.width, height / image.height)
    size = (max(1, min(width, round(image.width * scale))), max(1, min(height, round(image.height * scale))))
    rgba = image.convert("RGBA")
    if size != image.size:
        rgba = (rgba.resize(size, Image.Resampling.NEAREST) if mode == "nearest"
                else _premultiplied_resize(rgba, size, Image.Resampling.LANCZOS))
    if mode == "crisp":
        alpha = rgba.getchannel("A")
        rgba = rgba.convert("RGB").filter(ImageFilter.UnsharpMask(radius=0.7, percent=55, threshold=2)).convert("RGBA")
        rgba.putalpha(alpha)
    cell = Image.new("RGBA", (width, height))
    cell.alpha_composite(rgba, ((width - size[0]) // 2, height - size[1]))
    return cell


def _hex_to_rgb(value: str | None) -> np.ndarray | None:
    if not value:
        return None
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        raise ValueError("Background colour must be a 3- or 6-digit hex colour.")
    return np.array([int(text[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def _estimate_background(rgb: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    patch = max(2, min(height, width) // 20)
    samples = np.concatenate(
        [
            rgb[:patch, :patch].reshape(-1, 3),
            rgb[:patch, -patch:].reshape(-1, 3),
            rgb[-patch:, :patch].reshape(-1, 3),
            rgb[-patch:, -patch:].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(samples.astype(np.float32), axis=0)


def _keep_largest_component(alpha: np.ndarray) -> np.ndarray:
    binary = (alpha > 12).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return alpha
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = 1 + int(np.argmax(areas))
    keep = labels == largest
    cleaned = alpha.copy()
    cleaned[~keep] = 0
    return cleaned


def _speck(size: int) -> int:
    """Fewer pixels than this in a picture of this size are noise."""
    return max(6, size // 60_000)


def _drop_specks(alpha: np.ndarray) -> np.ndarray:
    """Every piece stays (debris, sparks, wheels); only keying noise of a few pixels goes."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 12).astype(np.uint8), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < _speck(alpha.size)
    small[0] = False
    return np.where(small[labels], 0, alpha).astype(np.uint8) if count > 1 and small.any() else alpha


INTERIOR_KEY_FRACTION = .35  # enclosed pixels must be this close to the key (share of the threshold)...
INTERIOR_KEY_FLOOR = 16.0     # ...or at least this close, to turn transparent
INTERIOR_KEY_FEATHER = 8.0


def _protect_interior(alpha: np.ndarray, distance: np.ndarray, threshold: float, feather: float) -> np.ndarray:
    """Background reachable from the frame edge keys at the normal threshold. Pixels the
    subject encloses must be nearly the key colour itself: a true gap (between an arm and
    the body) is rendered as the backdrop, while shading in pale clothing only resembles
    it. Without this, shaded fabric near the key colour turns see-through, and frames fed
    back as conditioning carry the key colour into the subject, so holes grow each pass."""
    clear = (alpha <= 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(clear, connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    outside = np.isin(labels, edge[edge > 0])
    near = cv2.dilate(outside.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    tight = max(INTERIOR_KEY_FLOOR, float(threshold)*INTERIOR_KEY_FRACTION)
    interior = np.clip((distance-tight)/min(feather, INTERIOR_KEY_FEATHER), 0.0, 1.0)
    return np.where(near, alpha, interior)


PAINTED_SHARE = .25  # share of the frame border, closest to the requested key, that the painted key is read from


def painted_key(rgb: np.ndarray, key: np.ndarray, band: int = 8, reach: float = 160.0) -> np.ndarray:
    """The backdrop colour the model actually painted (models paint "#00ff00" darker, e.g.
    (8, 162, 24)): the median of the border pixels within `reach` of the requested key, taken
    from the PAINTED_SHARE of the border closest to it. Scenery that reaches the border (a ground
    strip, a darker green wall) then does not pull the estimate toward its own colour."""
    b = band
    border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3), rgb[:, :b].reshape(-1, 3),
                             rgb[:, -b:].reshape(-1, 3)]).astype(np.float32)
    distance = np.linalg.norm(border-key, axis=1)
    near = distance <= reach
    if not near.any():
        return key
    closest = border[distance <= np.quantile(distance[near], PAINTED_SHARE)]
    return np.median(closest, axis=0)


NEUTRAL_SPREAD = 40.0  # a key whose channels differ by less than this is grey, whichever side of 128 they fall


def key_hue_excess(rgb: np.ndarray, key) -> np.ndarray | None:
    """How far each pixel leans toward the key's hue: the key's lit channels above its dark
    ones (G - max(R, B) for green, min(R, B) - G for magenta). None for a neutral key, including
    a painted grey such as (128, 123, 117) whose channels straddle 128."""
    key = np.asarray(key, dtype=np.float32)
    lit = key >= 128
    if lit.all() or not lit.any() or float(key.max()-key.min()) < NEUTRAL_SPREAD:
        return None
    pixels = rgb.astype(np.float32)
    return pixels[..., lit].min(axis=-1)-pixels[..., ~lit].max(axis=-1)


def despill(rgba: np.ndarray, key, margin: float = 2.0) -> np.ndarray:
    """Remove key-hued light from the whole subject (colour only, alpha unchanged): lit
    channels come down to at most `margin` above the others. For subjects with no
    key-coloured material of their own; reflections of the backdrop on pale fabric go."""
    excess = key_hue_excess(rgba[..., :3], key)
    if excess is None:
        return rgba
    out = rgba.astype(np.float32).copy()
    lit = np.asarray(key, dtype=np.float32) >= 128
    cut = np.maximum(0.0, excess-margin)
    for channel in np.flatnonzero(lit):
        out[..., channel] -= cut
    return np.clip(out, 0, 255).astype(np.uint8)


def chroma_to_rgba(
    rgb: np.ndarray,
    background_hex: str | None,
    threshold: float,
    feather: float,
    keep_largest: bool = True,
    full_despill: bool = False,
) -> np.ndarray:
    background = _hex_to_rgb(background_hex)
    if background is not None:
        background = painted_key(rgb, np.asarray(background, dtype=np.float32))
    if background is None:
        background = _estimate_background(rgb)

    pixels = rgb.astype(np.float32)
    distance = np.linalg.norm(pixels - background.reshape(1, 1, 3), axis=2)
    feather = max(1.0, float(feather))
    alpha_float = np.clip((distance - float(threshold)) / feather, 0.0, 1.0)
    alpha_float = _protect_interior(alpha_float, distance, threshold, feather)
    alpha = np.rint(alpha_float * 255.0).astype(np.uint8)

    kernel = np.ones((3, 3), dtype=np.uint8)
    hard_mask = (alpha > 24).astype(np.uint8) * 255
    hard_mask = cv2.morphologyEx(hard_mask, cv2.MORPH_CLOSE, kernel)
    alpha = np.minimum(alpha, cv2.dilate(hard_mask, kernel, iterations=1))
    alpha = _keep_largest_component(alpha) if keep_largest else alpha

    # Undo background-colour contamination in semi-transparent edge pixels.
    a = alpha.astype(np.float32)[:, :, None] / 255.0
    safe_a = np.maximum(a, 0.05)
    foreground = (pixels - (1.0 - a) * background.reshape(1, 1, 3)) / safe_a
    foreground = np.clip(foreground, 0.0, 255.0)
    foreground = np.where(a > 0.02, foreground, 0.0).astype(np.uint8)
    rgba = np.dstack([foreground, alpha])
    return despill(rgba, background) if full_despill else rgba


BLACK_KEY = 24.0  # a backdrop with no channel above this is black
EMPTY_WITHIN = 28.0  # a frame is empty when all of it lies this close to its backdrop


def see_through_rgba(rgb: np.ndarray, background_hex: str | None) -> np.ndarray | None:
    """Fire, smoke and glow. Over a saturated backdrop, how much of its hue shows through a pixel is how
    transparent it is, so thin smoke stays thin instead of turning solid and key-coloured; over black,
    light is as solid as it is bright. None for any other backdrop, which says nothing about it."""
    from .video_matte import clamp_overshoot, coverage

    key = _hex_to_rgb(background_hex)
    key = _estimate_background(rgb) if key is None else painted_key(rgb, np.asarray(key, dtype=np.float32))
    pixels = rgb.astype(np.float32)
    if float(key.max()) <= BLACK_KEY:
        light = pixels.max(axis=2)
        alpha = _drop_specks(np.rint(np.clip((light - BLACK_KEY / 2) / (255.0 - BLACK_KEY / 2), 0.0, 1.0) * 255.0).astype(np.uint8))
        colour = np.where(alpha[..., None] > 0, pixels * 255.0 / np.maximum(light, 1.0)[..., None], 0.0)
        return np.dstack([np.clip(colour, 0.0, 255.0).astype(np.uint8), alpha])
    cover = coverage(rgb, key)
    if cover is None:
        return None
    shown = int((np.linalg.norm(pixels - key.reshape(1, 1, 3), axis=2) > EMPTY_WITHIN).sum())
    if shown * 5000 < cover.size and int((cover > .5).sum()) < _speck(cover.size):
        return np.zeros((*rgb.shape[:2], 4), dtype=np.uint8)  # a faint trace, nothing solid: a clip that vanishes ends on nothing
    alpha = _drop_specks(np.rint(cover * 255.0).astype(np.uint8))
    a = alpha.astype(np.float32)[:, :, None] / 255.0
    colour = np.clip((pixels - (1.0 - a) * key.reshape(1, 1, 3)) / np.maximum(a, 0.05), 0.0, 255.0)
    colour = np.where(a > 0.02, clamp_overshoot(colour, rgb, key), 0.0).astype(np.uint8)
    return despill(np.dstack([colour, alpha]), key)


def remove_background(
    rgb: np.ndarray,
    mode: str,
    background_hex: str | None,
    threshold: float,
    feather: float,
    loose: bool = False,
    see_through: bool = False,
) -> np.ndarray:
    """loose: keep every piece, not only the largest (see app.subjects). see_through: it may be fire or smoke."""
    if mode == "none":
        return np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)])
    # The clip modes (app.video_matte) need the whole clip; a single frame is keyed by chroma.
    if mode == "rembg":
        from rembg import remove

        result = remove(rgb)
        if isinstance(result, Image.Image):
            return np.asarray(result.convert("RGBA"), dtype=np.uint8)
        result = np.asarray(result)
        if result.ndim != 3 or result.shape[2] != 4:
            raise RuntimeError("rembg did not return an RGBA image.")
        return result.astype(np.uint8)
    if see_through and (rgba := see_through_rgba(rgb, background_hex)) is not None:
        return rgba
    if not loose:
        return chroma_to_rgba(rgb, background_hex, threshold, feather)
    rgba = chroma_to_rgba(rgb, background_hex, threshold, feather, keep_largest=False)
    rgba[..., 3] = _drop_specks(rgba[..., 3])
    return rgba


def _foreground_luminance_score(rgb: np.ndarray, threshold: float = 28.0) -> float:
    """Measure bright foreground detail while ignoring the flat generated background."""
    background = _estimate_background(rgb)
    pixels = rgb.astype(np.float32)
    foreground = np.linalg.norm(pixels - background.reshape(1, 1, 3), axis=2) > threshold
    if int(foreground.sum()) < 32:
        return 0.0
    luminance = pixels[:, :, 0] * 0.2126 + pixels[:, :, 1] * 0.7152 + pixels[:, :, 2] * 0.0722
    return float(np.percentile(luminance[foreground], 75))


def _frame_light(rgb: np.ndarray) -> tuple[float, float, bool]:
    """How bright the brightest part of a frame and its backdrop are (0-255), and whether anything is in it."""
    background = _estimate_background(rgb)
    small = rgb[::2, ::2].astype(np.float32)
    shown = np.linalg.norm(small - background.reshape(1, 1, 3), axis=2) > EMPTY_WITHIN
    return float(np.percentile(small.max(axis=2), 95)), float(background.max()), int(shown.sum()) * 5000 < shown.size


def _quality_aware_indices(scores: list[float], wanted: int, cutoff: float | None = None) -> tuple[list[int], list[int]]:
    """Choose evenly timed frames while avoiding abrupt near-black model collapses."""
    if not scores:
        return [], []
    target_indices = np.rint(np.linspace(0, len(scores) - 1, wanted)).astype(int).tolist()
    baseline = float(np.median(np.asarray(scores, dtype=np.float32)))
    cutoff = max(6.0, baseline * 0.55) if cutoff is None else cutoff
    valid = [index for index, score in enumerate(scores) if score >= cutoff]
    rejected = [index for index, score in enumerate(scores) if score < cutoff]
    if len(valid) < wanted:
        return target_indices, rejected

    selected: list[int] = []
    available = set(valid)
    for target in target_indices:
        choice = min(available, key=lambda index: (abs(index - target), index))
        selected.append(choice)
        available.remove(choice)
    return sorted(selected), rejected


# Every rendered frame of a game clip is kept (a 192-frame 1344x768 render is about 200 MP).
NATIVE_FRAME_BUDGET = 320_000_000
MAX_NATIVE_FRAMES = 362


def read_video_frames(
    video_path: Path,
    frame_count: int,
    exclude_terminal: bool = False,
    max_pixels: int | None = None,
    loose: bool = False,
) -> tuple[list[np.ndarray], VideoInfo]:
    """A body's frames are judged by how bright the figure is. loose: it may turn dark (smoke) or be
    gone, so only a frame whose backdrop went black too counts as a failed one, and after the last
    frame with something in it just one empty frame is kept."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path.name}")

    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total <= 0:
        capture.release()
        raise ValueError("The video reports no readable frames.")

    sample_total = total - 1 if exclude_terminal and total > 2 else total
    wanted = max(2, min(int(frame_count), sample_total))
    if max_pixels is not None and width*height*wanted > max_pixels:
        capture.release()
        raise ValueError(f"Native selected frames exceed the {NATIVE_FRAME_BUDGET//1_000_000} million pixel budget. Select fewer frames; native detail will not be silently reduced.")
    scores: list[float] = []
    lights: list[tuple[float, float, bool]] = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        scores.append(_foreground_luminance_score(rgb))
        lights.append(_frame_light(rgb))
    if not scores:
        capture.release()
        raise ValueError("The video reports frames but none could be decoded.")
    candidate_scores = scores[:sample_total]
    if not any(score >= 6.0 or (light >= 24.0 and not empty) for score, (light, _, empty) in zip(candidate_scores, lights)):
        capture.release()
        raise ValueError(
            "The generated video contains no visible image detail. Its decoded frames are all black or invalid; "
            "no sprite frames were created. Check the generation console for VAE or non-finite tensor warnings, "
            "then render again."
        )
    if not loose:
        cutoff = max(6.0, float(np.median(candidate_scores)) * 0.55)
    else:
        scores = [light for light, _, _ in lights]
        filled = [index for index, (_, _, empty) in enumerate(lights) if not empty]
        if filled and not exclude_terminal:
            sample_total = max(min(sample_total, filled[-1] + 2), min(sample_total, 2))
        cutoff = float(np.median([back for _, back, _ in lights])) * 0.5  # 0 on a black backdrop: nothing is thrown out
        candidate_scores = scores[:sample_total]
    indices, rejected_indices = _quality_aware_indices(candidate_scores, min(wanted, len(candidate_scores)), cutoff)
    rejected_indices.extend(index for index in range(sample_total, len(scores)) if scores[index] < cutoff)
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = capture.read()
        if not ok:
            capture.release()
            raise ValueError(f"Could not decode source frame {index}.")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        pts = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000
        timestamps.append(pts if pts > 0 or index == 0 else (index / fps if fps else 0))
    capture.release()

    duration = (total / fps) if fps > 0 else 0.0
    info = VideoInfo(
        width,
        height,
        fps,
        total,
        duration,
        indices,
        sorted(set(rejected_indices)),
        loop_terminal_excluded=bool(exclude_terminal and total > 2),
    )
    info.selected_timestamps = timestamps
    info.timestamp_provenance = "decoder presentation timestamps; index/rate fallback when unavailable"
    if video_path.is_file() and shutil.which("ffprobe"):
        try:
            probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "frame=best_effort_timestamp_time:format=duration", "-of", "json", str(video_path)],
                                   capture_output=True, text=True, timeout=30, check=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            metadata = json.loads(probe.stdout)
            pts = [float(f["best_effort_timestamp_time"]) for f in metadata.get("frames", [])]
            if pts and all(i < len(pts) for i in indices):
                info.selected_timestamps = [pts[i]-pts[0] for i in indices]
                info.timestamp_provenance = "source presentation timestamps relative to first frame (ffprobe)"
                info.duration_seconds = float(metadata.get("format", {}).get("duration", duration))
        except (subprocess.SubprocessError, ValueError, KeyError, OSError):
            pass  # Decoder/index-rate provenance remains explicit.
    return frames, info


def _alpha_bbox(rgba: np.ndarray) -> tuple[int, int, int, int]:
    points = np.argwhere(rgba[:, :, 3] > 12)
    if points.size == 0:
        return 0, 0, rgba.shape[1], rgba.shape[0]
    y0, x0 = points.min(axis=0)
    y1, x1 = points.max(axis=0) + 1
    return int(x0), int(y0), int(x1), int(y1)


def _lower_body_anchor_x(rgba: np.ndarray) -> float | None:
    """Return a robust pelvis/root proxy without following animated feet."""
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > 24)
    if xs.size == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    height = max(1, y1 - y0)
    band_start = y0 + int(round(height * 0.48))
    band_end = y0 + int(round(height * 0.72))
    row_centers: list[float] = []
    for row in range(max(0, band_start), min(alpha.shape[0], band_end + 1)):
        row_xs = np.flatnonzero(alpha[row] > 24)
        if row_xs.size >= 3:
            row_centers.append(float(row_xs[0] + row_xs[-1]) / 2.0)
    if row_centers:
        return float(np.median(np.asarray(row_centers, dtype=np.float32)))
    return float(np.median(xs))


def _mass_centre_x(rgba: np.ndarray) -> float | None:
    """Where the middle of a thing without a body is: steadier than its outline, which a flame or a wing moves."""
    columns = np.where(rgba[:, :, 3] > 24, rgba[:, :, 3], 0).sum(axis=0, dtype=np.float64)
    return float((columns * (np.arange(columns.size) + .5)).sum() / columns.sum()) if columns.any() else None


def _premultiplied_resize(image: Image.Image, size: tuple[int, int], resampling: int) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    alpha = rgba[:, :, 3:4]
    premultiplied = rgba[:, :, :3] * alpha
    width, height = size
    interpolation = cv2.INTER_LANCZOS4 if resampling == Image.Resampling.LANCZOS else cv2.INTER_NEAREST
    resized_rgb = cv2.resize(premultiplied, (width, height), interpolation=interpolation)
    resized_alpha = cv2.resize(alpha[:, :, 0], (width, height), interpolation=interpolation)[:, :, None]
    safe_alpha = np.maximum(resized_alpha, 1.0 / 255.0)
    rgb = np.where(resized_alpha > 1.0 / 255.0, resized_rgb / safe_alpha, 0.0)
    output = np.concatenate([np.clip(rgb, 0.0, 1.0), np.clip(resized_alpha, 0.0, 1.0)], axis=2)
    return Image.fromarray(np.rint(output * 255.0).astype(np.uint8), mode="RGBA")


def resize_export_frame(image: Image.Image, cell_size: int, mode: str = "crisp") -> Image.Image:
    cell_size = max(32, min(int(cell_size), 2048))
    if mode not in {"crisp", "smooth", "nearest"}:
        raise ValueError("Downscale mode must be crisp, smooth or nearest.")
    if image.size == (cell_size, cell_size):
        result = image.convert("RGBA").copy()
    elif mode == "nearest":
        result = image.convert("RGBA").resize((cell_size, cell_size), Image.Resampling.NEAREST)
    else:
        result = _premultiplied_resize(image, (cell_size, cell_size), Image.Resampling.LANCZOS)
    if mode == "crisp":
        alpha = result.getchannel("A")
        rgb = result.convert("RGB").filter(ImageFilter.UnsharpMask(radius=0.7, percent=55, threshold=2))
        result = rgb.convert("RGBA")
        result.putalpha(alpha)
    return result


def stabilize_frames(
    rgba_frames: Iterable[np.ndarray],
    cell_size: int,
    margin_ratio: float = 0.08,
    position_lock: bool = True,
    kind: str = "character",
) -> list[Image.Image]:
    """One scale for the whole clip, so that nothing that moves or grows is cut off. Bodies stand on the
    lowest point any frame reaches; anything else sits in the middle of the room it uses."""
    every = list(rgba_frames)
    arrays = [frame for frame in every if (frame[:, :, 3] > 12).any()]
    if not arrays:
        return [Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0)) for _ in every]
    body = is_body(kind)
    boxes = [_alpha_bbox(frame) for frame in arrays]
    margin = max(2, int(round(cell_size * margin_ratio)))
    usable = max(1, cell_size - margin * 2)
    anchors = [(_lower_body_anchor_x if body else _mass_centre_x)(frame) for frame in arrays]
    heights = np.asarray([max(1, box[3] - box[1]) for box in boxes], dtype=np.float32)
    widths = np.asarray([max(1, box[2] - box[0]) for box in boxes], dtype=np.float32)
    half_extents = []
    for box, anchor in zip(boxes, anchors, strict=True):
        center = anchor if anchor is not None else (box[0] + box[2]) / 2.0
        half_extents.append(max(1.0, center - box[0], box[2] - center))
    robust_height = float(np.percentile(heights, 95))
    robust_half_width = float(np.percentile(np.asarray(half_extents), 95))
    source_ground = max(box[3] for box in boxes)
    source_top = min(box[1] for box in boxes)
    source_center = arrays[0].shape[1] / 2.0
    travel = max(1.0, max(max(source_center - box[0], box[2] - source_center) for box in boxes))
    if body:
        scale = min(usable / robust_height, (cell_size / 2.0 - margin) / robust_half_width,
                    (cell_size - margin) / max(1, source_ground - source_top))  # a jump keeps its head
        if not position_lock:
            scale = min(scale, cell_size / 2.0 / travel)
        bottom = cell_size - margin
    else:
        half_width = max(half_extents) if position_lock else travel
        scale = min(usable / max(1, source_ground - source_top), (cell_size / 2.0 - margin) / half_width)
        bottom = (cell_size + (source_ground - source_top) * scale) / 2.0
    stabilized: list[Image.Image] = []
    placed = iter(zip(arrays, boxes, anchors, strict=True))
    for frame in every:
        if not (frame[:, :, 3] > 12).any():
            stabilized.append(Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0)))
            continue
        rgba, box, anchor = next(placed)
        x0, y0, x1, y1 = box
        crop = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")
        target_width = max(1, int(round((x1 - x0) * scale)))
        target_height = max(1, int(round((y1 - y0) * scale)))
        crop = _premultiplied_resize(crop, (target_width, target_height), Image.Resampling.LANCZOS)
        if position_lock:
            local_anchor = (anchor if anchor is not None else (x0 + x1) / 2.0) - x0
            left = int(round(cell_size / 2.0 - local_anchor * scale))
        else:
            left = int(round(cell_size / 2.0 + (x0 - source_center) * scale))
        top = int(round(bottom - (source_ground - y0) * scale))
        canvas = Image.new("RGBA", (cell_size, cell_size), (0, 0, 0, 0))
        canvas.alpha_composite(crop, (left, top))
        stabilized.append(canvas)
    return stabilized


def _atomic_json(path: Path, value: object) -> None:
    # A fixed ``.tmp`` name lets simultaneous browser requests open the same
    # file on Windows.  One request can then replace it while another still
    # has it open, producing PermissionError and a 500 response.  A unique
    # sibling preserves atomic replacement without sharing an intermediate.
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with _JSON_FILE_LOCK:
        try:
            temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def ensure_master_frames(job_dir: Path) -> list[dict]:
    """Return immutable frame metadata, migrating pre-curation jobs when required."""
    master_dir = job_dir / "master_frames"
    master_paths = sorted(master_dir.glob("frame_*.png")) if master_dir.is_dir() else []
    if not master_paths:
        legacy_paths = sorted((job_dir / "frames").glob("frame_*.png"))
        if not legacy_paths:
            raise FileNotFoundError("No processed frames exist for this job.")
        master_dir.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(legacy_paths):
            shutil.copy2(path, master_dir / f"frame_{index:03d}.png")
        master_paths = sorted(master_dir.glob("frame_*.png"))
    return [
        {
            "frame_id": path.stem,
            "source_id": path.stem,
            "original_index": index,
            "url": f"master_frames/{path.name}",
            "kind": "original",
        }
        for index, path in enumerate(master_paths)
    ]


def ensure_frame_sources(job_dir: Path) -> list[dict]:
    """Return immutable originals plus any locally generated in-between sources."""
    sources = ensure_master_frames(job_dir)
    generated_dir = job_dir / "generated_frames"
    if generated_dir.is_dir():
        sources.extend(
            {
                "frame_id": path.stem,
                "source_id": path.stem,
                "original_index": None,
                "url": f"generated_frames/{path.name}",
                "kind": "generated",
            }
            for path in sorted(generated_dir.glob("generated_*.png"))
        )
    return sources


def _default_curation(master_frames: list[dict]) -> list[dict]:
    return [
        {"item_id": frame["source_id"], "source_id": frame["source_id"], "enabled": True}
        for frame in master_frames
    ]


def save_curation(job_dir: Path, frames: list[dict]) -> list[dict]:
    master_frames = ensure_master_frames(job_dir)
    source_ids = {frame["source_id"] for frame in ensure_frame_sources(job_dir)}
    original_ids = {frame["source_id"] for frame in master_frames}
    normalized = []
    for item in frames:
        source_id = str(item.get("source_id") or item.get("frame_id") or "")
        item_id = str(item.get("item_id") or source_id)
        if not source_id or source_id not in source_ids:
            raise ValueError(f"Unknown frame source: {source_id or '(empty)'}.")
        if not item_id:
            raise ValueError("Every sequence item needs a stable item ID.")
        normalized.append({"item_id": item_id, "source_id": source_id, "enabled": bool(item.get("enabled", True))})
    item_ids = [item["item_id"] for item in normalized]
    if len(item_ids) != len(set(item_ids)):
        raise ValueError("Frame curation contains duplicate sequence item IDs.")
    present_originals = {item["source_id"] for item in normalized if item["source_id"] in original_ids}
    if present_originals != original_ids:
        raise ValueError("Frame curation must retain every original source frame.")
    _atomic_json(job_dir / "curation.json", {"frames": normalized})
    return normalized


def load_curation(job_dir: Path) -> list[dict]:
    with _JSON_FILE_LOCK:
        master_frames = ensure_master_frames(job_dir)
        default = _default_curation(master_frames)
        path = job_dir / "curation.json"
        if path.is_file():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                return save_curation(job_dir, value.get("frames", []))
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass
        return save_curation(job_dir, default)


def reset_curation(job_dir: Path) -> list[dict]:
    return save_curation(job_dir, _default_curation(ensure_master_frames(job_dir)))


def job_frame_state(job_dir: Path) -> tuple[list[dict], list[dict]]:
    return ensure_frame_sources(job_dir), load_curation(job_dir)


def _write_exports(
    selected: list[tuple[str, str, Image.Image]],
    job_dir: Path,
    columns: int,
    fps: float,
    curation: list[dict],
    cell_size: int | None = None,
    downscale_mode: str = "crisp",
    frame_width: int | None = None,
    frame_height: int | None = None,
    sheet_width: int | None = None,
    sheet_height: int | None = None,
) -> ExportInfo:
    if not selected:
        raise ValueError("At least one frame must be selected.")

    target_cell_size = max(32, min(int(cell_size or selected[0][2].width), 2048))
    # Preserve the legacy compact grid when no explicit dimensions are supplied.
    if all(value is None for value in (frame_width, frame_height, sheet_width, sheet_height)):
        columns = max(1, min(int(columns), len(selected)))
    width, height, sw, sh, rows = export_layout(len(selected), columns, target_cell_size,
                                              frame_width, frame_height, sheet_width, sheet_height)
    build_dir = job_dir / f".export-{uuid.uuid4().hex}"
    frame_dir = build_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=False)

    exported = [
        (item_id, source_id, fit_export_frame(frame, width, height, downscale_mode))
        for item_id, source_id, frame in selected
    ]
    frame_urls: list[str] = []
    for output_index, (_, _, frame) in enumerate(exported):
        name = f"frame_{output_index:03d}.png"
        frame.save(frame_dir / name, optimize=True)
        frame_urls.append(f"frames/{name}")

    sheet = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    for index, (_, _, frame) in enumerate(exported):
        x = (index % columns) * width
        y = (index // columns) * height
        sheet.alpha_composite(frame, (x, y))
    sheet.save(build_dir / "sprite_sheet.png", optimize=True)

    duration_ms = max(20, int(round(1000.0 / max(0.1, float(fps)))))
    exported[0][2].save(
        build_dir / "animation.webp",
        save_all=True,
        append_images=[frame for _, _, frame in exported[1:]],
        duration=duration_ms,
        loop=0,
        lossless=True,
        method=6,
    )

    export = ExportInfo(
        frame_urls=frame_urls,
        sprite_sheet_url="sprite_sheet.png",
        animation_url="animation.webp",
        manifest_url="manifest.json",
        frame_count=len(selected),
        columns=columns,
        rows=rows,
        cell_size=width,
        fps=float(fps),
        downscale_mode=downscale_mode,
        frame_width=width,
        frame_height=height,
        sheet_width=sw,
        sheet_height=sh,
    )
    generation_path = job_dir / "generation.json"
    generation = json.loads(generation_path.read_text(encoding="utf-8")) if generation_path.is_file() else {}
    manifest = asdict(export) | {
        "scale_policy": "legacy_contain_fit",
        "rescaling": [{"item_id": item_id, "source_id": source_id,
                       "scale": min(width/image.width, height/image.height),
                       "upscaled": min(width/image.width, height/image.height) > 1,
                       "source_size": [image.width, image.height], "export_size": [width, height]}
                      for item_id, source_id, image in selected],
        "calibrated_game_export": False,
        "frame_order": [item_id for item_id, _, _ in selected],
        "source_order": [source_id for _, source_id, _ in selected],
        "hidden_frame_ids": [item["item_id"] for item in curation if not item["enabled"]],
        "master_frames": ensure_master_frames(job_dir),
        "frame_sources": ensure_frame_sources(job_dir),
        "curation": curation,
        "master_resolution": {
            "width": selected[0][2].width,
            "height": selected[0][2].height,
        },
        "export_resolution": {
            "width": width,
            "height": height,
        },
        "sheet_resolution": {"width": sw, "height": sh},
        "frame_rects": [{"x": (i % columns) * width, "y": (i // columns) * height,
                         "width": width, "height": height} for i in range(len(selected))],
        "downscale_mode": downscale_mode,
    } | generation
    # Generation metadata describes the first export; rebuild dimensions win.
    manifest.update(export_width=width, export_height=height, downscale_mode=downscale_mode)
    (build_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # All potentially failing image work is complete before the live exports change.
    live_frames = job_dir / "frames"
    backup_frames = job_dir / ".frames-backup"
    if backup_frames.exists():
        shutil.rmtree(backup_frames)
    if live_frames.exists():
        os.replace(live_frames, backup_frames)
    try:
        os.replace(frame_dir, live_frames)
        for name in ("sprite_sheet.png", "animation.webp", "manifest.json"):
            os.replace(build_dir / name, job_dir / name)
    except Exception:
        if live_frames.exists():
            shutil.rmtree(live_frames)
        if backup_frames.exists():
            os.replace(backup_frames, live_frames)
        raise
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)
    shutil.rmtree(backup_frames, ignore_errors=True)
    return export


def _export_from_master(
    job_dir: Path,
    curation: list[dict],
    columns: int,
    fps: float,
    cell_size: int | None = None,
    downscale_mode: str = "crisp",
    frame_width: int | None = None,
    frame_height: int | None = None,
    sheet_width: int | None = None,
    sheet_height: int | None = None,
) -> ExportInfo:
    sources = {item["source_id"]: item for item in ensure_frame_sources(job_dir)}
    selected: list[tuple[str, str, Image.Image]] = []
    for item in curation:
        if not item["enabled"]:
            continue
        source_id = item["source_id"]
        path = job_dir / sources[source_id]["url"]
        with Image.open(path) as image:
            selected.append((item["item_id"], source_id, image.convert("RGBA").copy()))
    return _write_exports(selected, job_dir, columns, fps, curation, cell_size, downscale_mode,
                          frame_width, frame_height, sheet_width, sheet_height)


def add_generated_frames(
    job_dir: Path,
    image_paths: list[Path],
    after_item_id: str,
    background_mode: str = "chroma",
    threshold: float = 28.0,
    feather: float = 20.0,
    background_hex: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """Insert ordered generated sources without altering the original set.

    background_hex keys against the colour the endpoints were prepared on; None
    estimates the background from the image."""
    if not image_paths:
        raise ValueError("At least one generated frame is required.")
    kind, _ = subject_of(job_dir)
    loose, see_through = cut_of(job_dir)
    curation = load_curation(job_dir)
    after_index = next((index for index, item in enumerate(curation) if item["item_id"] == after_item_id), -1)
    if after_index < 0:
        raise ValueError("The selected first endpoint is no longer in the sequence.")
    originals = ensure_master_frames(job_dir)
    with Image.open(job_dir / originals[0]["url"]) as original:
        cell_size = original.width
    generated_dir = job_dir / "generated_frames"
    generated_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    source_ids: list[str] = []
    try:
        for offset, image_path in enumerate(image_paths, start=1):
            with Image.open(image_path) as opened:
                rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
            rgba = remove_background(rgb, background_mode, background_hex, threshold, feather, loose, see_through)
            if background_hex and background_mode == "chroma" and not see_through:  # an effect's edge is its smoke
                from .continuity import despill_edges
                rgba = despill_edges(rgba, _hex_to_rgb(background_hex))  # key-colour spill at the alpha edge
            if (job_dir / "game_workflow.json").is_file():
                from .atlas import canonical_rgba
                frame = canonical_rgba(Image.fromarray(rgba, mode="RGBA"))
            else:
                frame = resize_export_frame(Image.fromarray(rgba, mode="RGBA"), cell_size, "smooth")
            source_id = f"generated_{uuid.uuid4().hex[:16]}"
            if (job_dir / "game_workflow.json").is_file():
                raw_dir = job_dir / "generated_sources"
                raw_dir.mkdir(exist_ok=True)
                Image.fromarray(rgb, "RGB").save(raw_dir / f"{source_id}.png")
            output_path = generated_dir / f"{source_id}.png"
            frame.save(output_path, optimize=True)
            written.append(output_path)
            source_ids.append(source_id)
            curation.insert(
                after_index + offset,
                {"item_id": f"item_{uuid.uuid4().hex[:16]}", "source_id": source_id, "enabled": True},
            )
        normalized = save_curation(job_dir, curation)
    except Exception:
        for output_path in written:
            output_path.unlink(missing_ok=True)
        raise
    sources = {source["source_id"]: source for source in ensure_frame_sources(job_dir)}
    return normalized, [sources[source_id] for source_id in source_ids]


def add_generated_frame(
    job_dir: Path,
    image_path: Path,
    after_item_id: str,
    background_mode: str = "chroma",
    threshold: float = 28.0,
    feather: float = 20.0,
) -> tuple[list[dict], dict]:
    normalized, sources = add_generated_frames(
        job_dir,
        [image_path],
        after_item_id,
        background_mode,
        threshold,
        feather,
    )
    return normalized, sources[0]


def process_video(
    video_path: Path,
    job_dir: Path,
    frame_count: int = 16,
    columns: int = 4,
    cell_size: int = 256,
    output_fps: float = 12.0,
    background_mode: str = "chroma",
    background_hex: str | None = None,
    threshold: float = 24.0,
    feather: float = 18.0,
    position_lock: bool = True,
    master_size: int | None = None,
    downscale_mode: str = "crisp",
    exclude_terminal: bool = False,
    preserve_source: bool = False,
    subject: str = "character",
    subject_name: str = "",
    vanishes: bool = False,
) -> tuple[VideoInfo, ExportInfo]:
    """subject, subject_name: what the clip shows (app.subjects). vanishes: nothing is left of it at the end."""
    loose, see_through = cut(subject, vanishes)
    native = preserve_source or (job_dir / "game_workflow.json").is_file()
    rgb_frames, video_info = read_video_frames(video_path, frame_count, exclude_terminal=exclude_terminal,
                                             max_pixels=NATIVE_FRAME_BUDGET if native else None, loose=loose)
    source_frames_dir = job_dir / "source_frames"
    source_frames_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(rgb_frames):
        Image.fromarray(frame, mode="RGB").save(source_frames_dir / f"frame_{index:03d}.png", optimize=True)
    from .video_matte import VIDEO_MODES
    if background_mode in VIDEO_MODES:
        from .video_matte import matte_video, profile_props
        clip = matte_video(video_path, background_mode, background_hex, threshold, feather, profile_props(job_dir), subject, subject_name)
        rgba_frames = [clip[index] for index in video_info.selected_indices]
    else:
        rgba_frames = [
            remove_background(frame, background_mode, background_hex, threshold, feather, loose, see_through)
            for frame in rgb_frames
        ]
    video_info.position_lock = bool(position_lock)
    video_info.processing_settings = {"background_mode": background_mode, "background_hex": background_hex,
        "threshold": threshold, "feather": feather, "requested_position_lock": bool(position_lock),
        "preserve_source": preserve_source or (job_dir / "game_workflow.json").is_file(), "downscale_mode": downscale_mode,
        "subject": subject, "subject_name": subject_name, "vanishes": vanishes}
    resolved_master_size = max(32, min(int(master_size or cell_size), 2048))
    if preserve_source or (job_dir / "game_workflow.json").is_file():
        from .game_workflow import native_master
        stabilized = [native_master(job_dir, Image.fromarray(frame, mode="RGBA")) for frame in rgba_frames]
        video_info.position_lock = False
        video_info.master_width, video_info.master_height = stabilized[0].size
    else:
        stabilized = stabilize_frames(rgba_frames, resolved_master_size, position_lock=position_lock, kind=subject)
        video_info.master_width = resolved_master_size
        video_info.master_height = resolved_master_size
    master_dir = job_dir / "master_frames"
    master_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(stabilized):
        frame.save(master_dir / f"frame_{index:03d}.png", optimize=True)
    curation = reset_curation(job_dir)
    export = _export_from_master(job_dir, curation, columns, output_fps, cell_size, downscale_mode)
    source_manifest = asdict(video_info)
    _atomic_json(job_dir / "source.json", source_manifest)
    return video_info, export


def rebuild_exports(
    job_dir: Path,
    curation: list[dict],
    columns: int,
    fps: float,
    cell_size: int | None = None,
    downscale_mode: str = "crisp",
    frame_width: int | None = None,
    frame_height: int | None = None,
    sheet_width: int | None = None,
    sheet_height: int | None = None,
) -> ExportInfo:
    normalized = save_curation(job_dir, curation)
    return _export_from_master(job_dir, normalized, columns, fps, cell_size, downscale_mode,
                               frame_width, frame_height, sheet_width, sheet_height)
