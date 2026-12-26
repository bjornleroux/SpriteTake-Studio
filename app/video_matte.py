"""Clip-level background removal in the private ComfyUI backend.

Chroma keys each frame on its own, so soft edges shimmer from frame to frame and pale cloth near
the backdrop colour drops out. These modes decide over the whole clip:

  video_matte     MatAnyone 2 carries the frame-0 chroma silhouette through the clip (node
                  SpriteStudioMatAnyone in comfy_nodes). Inside its silhouette the sprite is solid;
                  its soft alpha is kept only in a thin band at the edge. Keeps whatever moves with
                  the subject: held props, a ladder it climbs. Needs no prompt.
  character_only  SAM3.1 tracks "character" (or what the subject is called) plus each of the profile's matte_props (one pass each,
                  combined) and that mask decides what is the sprite; MatAnyone still gives the
                  soft edge. Scenery the subject touches (a ladder) is cut away; a prop that is not
                  listed may go with it (a sheathed sword went with "character" alone).

On a saturated key (green, magenta) the key's hue also sets the alpha: pixels within VETO of the key
colour are cleared whatever the models say (the gaps between ladder rails), solid pixels carrying
more of the key's hue than SPILL_MARGIN turn partly transparent (green seen through a hair loop),
and the edge band takes the alpha the hue implies, so unmixing leaves edges neither green nor
magenta; any overshoot into the key's complement is clamped. The seed is cut at most SEED_LIMIT from
the key, so a high chroma threshold set to kill fringes does not also drop pale cloth from frame 0.
A grey key gets none of this: pale cloth sits within ~25 of a grey backdrop, so the models decide.
Colour is unmixed against the backdrop as chroma_to_rgba does.

On a green backdrop with CorridorKey installed (setup-matting.ps1) the colour comes from CorridorKey
instead (node SpriteStudioCorridorKey, our alpha as its hint) wherever its own alpha reaches
CK_TRUST: a neural despill, so details H3 painted green (markings on clothing) turn neutral
rather than see-through and edges carry no magenta. The alpha stays ours: CorridorKey keys each frame
on its own and its edges flicker more. It needs ~5 GB, loaded per clip. A green backdrop gives
steadier edges than a grey one.

A single frame cannot be matted this way: remove_background keys it with chroma instead.
"""
from __future__ import annotations

import json
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .subjects import is_body, tracked

VIDEO_MODES = ("video_matte", "character_only")
ROOT = Path(__file__).resolve().parents[1]
MATANYONE_DIR = ROOT / "env" / "third_party" / "MatAnyone2"
MATANYONE_WEIGHTS = MATANYONE_DIR / "pretrained_models" / "matanyone2.pth"
SAM_CHECKPOINT = "sam3.1_multiplex_fp16.safetensors"
SUBJECT_PROMPT = "character"
VETO = 45.0          # distance to a saturated key below which a pixel is backdrop whatever the models say
SPILL_MARGIN = 20.0  # key-hue excess a solid pixel may carry (spill) before it counts as partly backdrop
SEED_LIMIT = 90.0    # furthest from a saturated key the frame-0 seed is cut, whatever the job's threshold
CORE = 2             # px inside the membership edge that are forced solid
SAM_THRESHOLD = 0.5
CORRIDORKEY_WEIGHTS = ROOT / "env" / "third_party" / "CorridorKey" / "CorridorKeyModule" / "checkpoints" / "CorridorKey_v1.0.safetensors"
CK_TRUST = 0.1       # CorridorKey alpha below which its straight colour is too noisy to use


def missing() -> str | None:
    """Why the clip modes cannot run here, or None."""
    if not MATANYONE_WEIGHTS.is_file():
        return f"MatAnyone 2 is not installed ({MATANYONE_WEIGHTS} is missing). Run setup-matting.ps1."
    return None


def green_screen(key: np.ndarray) -> bool:
    """A key CorridorKey's green model handles: green clearly lit, red and blue dark."""
    r, g, b = (float(v) for v in key)
    return g >= 128 and r < 128 and b < 128


def profile_props(job_dir: Path) -> list[str]:
    """Attached props the job's character profile asks character_only to keep."""
    path = job_dir / "profile_snapshot.json"
    if not path.is_file():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")).get("matte_props") or [])


def prompts_for(mode: str, props: list[str] | tuple[str, ...] = (), subject: str = SUBJECT_PROMPT) -> list[str]:
    if mode != "character_only":
        return []
    seen = [subject]
    for prop in props:
        prop = prop.strip()
        if prop and prop.lower() not in (p.lower() for p in seen):
            seen.append(prop)
    return seen


def hybrid_alpha(matte: np.ndarray, member: np.ndarray, distance: np.ndarray, veto: float | None,
                 core: int = CORE, cover: np.ndarray | None = None) -> np.ndarray:
    """Solid inside `member` eroded by `core` px, the matte's soft alpha in a 1 px band around it,
    0 elsewhere; then pixels within `veto` of a saturated key fade to 0. With `cover` (the alpha a
    saturated key's hue implies) the solid part is capped by it and the band takes it."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * core + 1, 2 * core + 1))
    member = member.astype(np.uint8)
    solid = cv2.erode(member, kernel) > 0
    band = cv2.dilate(member, np.ones((3, 3), np.uint8)) > 0
    edge = matte.astype(np.float32) / 255.0 if cover is None else cover
    alpha = np.where(solid, 1.0 if cover is None else cover, np.where(band, edge, 0.0))
    if veto is not None:
        alpha *= np.clip((distance - veto) / (0.5 * veto), 0.0, 1.0)
    return np.rint(alpha * 255).astype(np.uint8)


def saturated(key: np.ndarray) -> bool:
    from .pipeline import key_hue_excess

    return key_hue_excess(key.reshape(1, 1, 3), key) is not None


def coverage(rgb: np.ndarray, key: np.ndarray) -> np.ndarray | None:
    """The alpha a saturated key's hue implies: 1 up to SPILL_MARGIN of the key's hue excess,
    0 at the key's own. None for a neutral key."""
    from .pipeline import key_hue_excess

    own = key_hue_excess(key.reshape(1, 1, 3), key)
    if own is None:
        return None
    reach = max(1.0, float(own.ravel()[0]) - SPILL_MARGIN)
    return np.clip(1.0 - (key_hue_excess(rgb, key) - SPILL_MARGIN) / reach, 0.0, 1.0)


def clamp_overshoot(colour: np.ndarray, rgb: np.ndarray, key: np.ndarray, margin: float = 8.0) -> np.ndarray:
    """Unmixing with too low an alpha pushes a pixel past neutral into the key's complement
    (magenta on green). Keep it no further into the complement than it was before, plus `margin`."""
    from .pipeline import key_hue_excess

    before = key_hue_excess(rgb, key)
    if before is None:
        return colour
    lift = np.clip(np.minimum(before, 0.0) - margin - key_hue_excess(colour, key), 0.0, None)
    out = colour.astype(np.float32)
    out[..., np.asarray(key) >= 128] += lift[..., None]
    return np.clip(out, 0, 255)


def backdrop(rgb: np.ndarray, background_hex: str | None) -> np.ndarray:
    """The backdrop colour chroma_to_rgba keys against."""
    from .pipeline import _estimate_background, _hex_to_rgb, painted_key

    key = _hex_to_rgb(background_hex)
    if key is None:
        return _estimate_background(rgb)
    return painted_key(rgb, np.asarray(key, dtype=np.float32))


def clip_backdrop(frames: list[np.ndarray], background_hex: str | None, samples: int = 24) -> np.ndarray:
    """One backdrop colour for the whole clip: the median of the per-frame estimates over up to
    `samples` frames, so scenery passing the frame border in some frames does not change the key."""
    picks = np.unique(np.linspace(0, len(frames) - 1, min(samples, len(frames))).round().astype(int))
    return np.median(np.stack([backdrop(frames[i], background_hex) for i in picks]), axis=0)


def compose(frames: list[np.ndarray], mattes: list[np.ndarray], members: list[np.ndarray] | None,
            background_hex: str | None, key: np.ndarray | None = None) -> list[np.ndarray]:
    """RGBA frames from the clip's RGB, MatAnyone alphas and (character_only) SAM3.1 masks,
    keyed against `key` (default: clip_backdrop)."""
    from .continuity import despill_edges

    key = clip_backdrop(frames, background_hex) if key is None else key
    out = []
    for index, rgb in enumerate(frames):
        pixels = rgb.astype(np.float32)
        distance = np.linalg.norm(pixels - key.reshape(1, 1, 3), axis=-1)
        member = mattes[index] > 127 if members is None else members[index] > 127
        cover = coverage(pixels, key)
        alpha = hybrid_alpha(mattes[index], member, distance, None if cover is None else VETO, cover=cover)
        a = alpha.astype(np.float32)[:, :, None] / 255.0
        colour = (pixels - (1.0 - a) * key.reshape(1, 1, 3)) / np.maximum(a, 0.05)
        if cover is not None:
            colour = clamp_overshoot(colour, pixels, key)
        colour = np.where(a > 0.02, np.clip(colour, 0, 255), 0).astype(np.uint8)
        rgba = np.dstack([colour, alpha])
        out.append(despill_edges(rgba, key) if cover is not None else rgba)
    return out


def workflow(clip_name: str, seed_name: str, prompts: list[str]) -> dict:
    """ComfyUI graph: the clip's frames, MatAnyone 2 from the seed, one SAM3.1 pass per prompt.
    Masks come back through PreviewImage (temp folder, lossless PNG): "matte" and "sam_<n>"."""
    graph: dict = {
        "clip": {"class_type": "LoadVideo", "inputs": {"file": clip_name}},
        "load": {"class_type": "GetVideoComponents", "inputs": {"video": ["clip", 0]}},
        "seed": {"class_type": "LoadImageMask", "inputs": {"image": seed_name, "channel": "red"}},
        "matanyone": {"class_type": "SpriteStudioMatAnyone", "inputs": {
            "images": ["load", 0], "seed": ["seed", 0], "warmup": 10, "radius": 8}},
        "matte_image": {"class_type": "MaskToImage", "inputs": {"mask": ["matanyone", 0]}},
        "matte": {"class_type": "PreviewImage", "inputs": {"images": ["matte_image", 0]}},
    }
    if prompts:
        graph["sam"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM_CHECKPOINT}}
    for index, prompt in enumerate(prompts):
        graph[f"text_{index}"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["sam", 1]}}
        graph[f"track_{index}"] = {"class_type": "SAM3_VideoTrack", "inputs": {
            "images": ["load", 0], "model": ["sam", 0], "conditioning": [f"text_{index}", 0],
            "detection_threshold": SAM_THRESHOLD, "max_objects": 4, "detect_interval": 1}}
        graph[f"mask_{index}"] = {"class_type": "SAM3_TrackToMask", "inputs": {"track_data": [f"track_{index}", 0], "object_indices": ""}}
        graph[f"sam_image_{index}"] = {"class_type": "MaskToImage", "inputs": {"mask": [f"mask_{index}", 0]}}
        graph[f"sam_{index}"] = {"class_type": "PreviewImage", "inputs": {"images": [f"sam_image_{index}", 0]}}
    return graph


def corridorkey_workflow(clip_name: str, hint_dir: Path) -> dict:
    """ComfyUI graph: CorridorKey on the clip's frames with our alphas (PNGs in hint_dir) as hints.
    Returns "ck_colour" (straight sRGB) and "ck_alpha" through PreviewImage."""
    return {
        "clip": {"class_type": "LoadVideo", "inputs": {"file": clip_name}},
        "load": {"class_type": "GetVideoComponents", "inputs": {"video": ["clip", 0]}},
        "hint": {"class_type": "SpriteStudioMaskFolder", "inputs": {"folder": str(hint_dir)}},
        "corridorkey": {"class_type": "SpriteStudioCorridorKey", "inputs": {
            "images": ["load", 0], "hint": ["hint", 0], "despill": 1.0}},
        "ck_colour": {"class_type": "PreviewImage", "inputs": {"images": ["corridorkey", 0]}},
        "ck_alpha_image": {"class_type": "MaskToImage", "inputs": {"mask": ["corridorkey", 1]}},
        "ck_alpha": {"class_type": "PreviewImage", "inputs": {"images": ["ck_alpha_image", 0]}},
    }


def with_corridorkey_colour(rgbas: list[np.ndarray], colours: list[np.ndarray], alphas: list[np.ndarray]) -> list[np.ndarray]:
    """Our alpha; CorridorKey's colour wherever its own alpha reaches CK_TRUST, ours elsewhere."""
    out = []
    for rgba, colour, alpha in zip(rgbas, colours, alphas):
        trusted = (alpha.astype(np.float32) / 255.0 >= CK_TRUST)[..., None]
        out.append(np.dstack([np.where(trusted, colour, rgba[..., :3]), rgba[..., 3]]).astype(np.uint8))
    return out


def _node_images(history: dict, node: str, colour: bool = False) -> list[np.ndarray]:
    from .comfy_client import ComfyJobError
    from .comfy_runtime import API_URL

    images = sorted(history.get("outputs", {}).get(node, {}).get("images", []), key=lambda image: image["filename"])
    if not images:
        raise ComfyJobError(f"ComfyUI finished without the {node} images.")
    out = []
    for image in images:
        query = urllib.parse.urlencode({"filename": image["filename"], "subfolder": image.get("subfolder", ""),
                                        "type": image.get("type", "temp")})
        with urllib.request.urlopen(f"{API_URL}/view?{query}", timeout=300) as response:
            data = np.frombuffer(response.read(), np.uint8)
        if colour:
            out.append(cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        else:
            out.append(cv2.imdecode(data, cv2.IMREAD_GRAYSCALE))
    return out


def _node_masks(history: dict, node: str) -> list[np.ndarray]:
    return _node_images(history, node)


def read_clip(video_path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames


def matte_video(video_path: Path, mode: str, background_hex: str | None, threshold: float, feather: float,
                props: list[str] | tuple[str, ...] = (), kind: str = "character", name: str = "") -> list[np.ndarray]:
    """RGBA for every frame of the clip, matted as `mode` (see module doc). kind, name: what it shows (app.subjects)."""
    from .comfy_client import queue_prompt, upload_image, wait_for_prompt
    from .pipeline import chroma_to_rgba

    if mode not in VIDEO_MODES:
        raise ValueError(f"Unknown clip background mode: {mode}")
    reason = missing()
    if reason:
        raise ValueError(reason)
    frames = read_clip(video_path)
    if not frames:
        raise ValueError(f"Could not read {video_path.name} for video matting.")
    key = clip_backdrop(frames, background_hex)
    if saturated(key):
        threshold = min(threshold, SEED_LIMIT)
    seed = chroma_to_rgba(frames[0], background_hex, threshold, feather, keep_largest=is_body(kind))[..., 3] > 127
    if not seed.any():
        raise ValueError("Chroma found no subject in the first frame to start the video matte from.")
    prompts = prompts_for(mode, props, tracked(kind, name))
    with tempfile.TemporaryDirectory() as scratch:
        seed_path = Path(scratch) / f"sprite_matte_seed_{video_path.stem}.png"
        Image.fromarray(np.where(seed, 255, 0).astype(np.uint8), "L").convert("RGB").save(seed_path)
        seed_name = upload_image(seed_path)
    clip_name = upload_image(video_path)
    history = wait_for_prompt(queue_prompt(workflow(clip_name, seed_name, prompts)))
    mattes = _node_masks(history, "matte")
    members = None
    if prompts:
        tracks = [_node_masks(history, f"sam_{index}") for index in range(len(prompts))]
        if not any(np.any(mask) for mask in tracks[0]):  # it would leave every frame empty without a word
            raise ValueError(f'Subject only looked for "{prompts[0]}" and found none. Name what the picture shows, or choose another background mode.')
        members = [np.maximum.reduce(list(masks)) for masks in zip(*tracks)]
    for name, masks in (("matte", mattes), ("SAM3.1", members or mattes)):
        if len(masks) != len(frames) or masks[0].shape != frames[0].shape[:2]:
            raise ValueError(f"The {name} pass returned {len(masks)} frames of {masks[0].shape[1]}x{masks[0].shape[0]} "
                             f"for a {len(frames)}-frame {frames[0].shape[1]}x{frames[0].shape[0]} clip.")
    rgbas = compose(frames, mattes, members, background_hex, key)
    if not (CORRIDORKEY_WEIGHTS.is_file() and green_screen(key)):
        return rgbas
    with tempfile.TemporaryDirectory() as scratch:  # ComfyUI reads the hints straight from this folder
        for index, rgba in enumerate(rgbas):
            cv2.imwrite(str(Path(scratch) / f"hint_{index:05d}.png"), rgba[..., 3])
        history = wait_for_prompt(queue_prompt(corridorkey_workflow(clip_name, Path(scratch))))
    colours, alphas = _node_images(history, "ck_colour", colour=True), _node_images(history, "ck_alpha")
    if len(colours) != len(rgbas) or colours[0].shape[:2] != rgbas[0].shape[:2]:
        raise ValueError(f"CorridorKey returned {len(colours)} frames for a {len(rgbas)}-frame clip.")
    return with_corridorkey_colour(rgbas, colours, alphas)
