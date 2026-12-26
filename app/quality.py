from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .pipeline import chroma_to_rgba
from .subjects import is_body, noun


QWEN_MODELS = {
    "diffusion_model": "qwen_image_edit_2511_int8_convrot.safetensors",
    "text_encoder": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
    "vae": "qwen_image_vae.safetensors",
    "lora": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
}


def _qwen_thing_prompt(orientation: str, what: str) -> str:
    """The same picture of something without a body, seen from the chosen side."""
    view = {"left": f"a strict side view of the whole {what} with its front pointing left",
            "right": f"a strict side view of the whole {what} with its front pointing right",
            "front": f"the whole {what} seen straight from the front"}.get(orientation)
    direction = (f"HARD ORIENTATION CONSTRAINT: show {view}." if view else
                 "HARD ORIENTATION CONSTRAINT: copy the exact viewing angle from the input image. Do not rotate, turn or mirror it.")
    return (
        f"{direction} This orientation rule has priority over aesthetic cleanup. Prepare a clean animation reference of this exact same {what}. "
        "Preserve its shape, parts, proportions, markings, materials, colours, linework and art style exactly. Copy only details that are "
        "visibly present in the input. Show all of it, centred and at a useful large scale. Use a flat neutral medium-gray background. "
        "No crop, no camera perspective, no extra objects, no text, no shadow and no redesign."
    )


def qwen_preparation_prompt(orientation: str, kind: str = "character", name: str = "") -> str:
    if not is_body(kind):
        return _qwen_thing_prompt(orientation, noun(kind, name))
    if kind == "creature":  # it may stand on four feet, or on none
        return _qwen_thing_prompt(orientation, noun(kind, name)).replace("Show all of it, centred", "Show its whole body in its natural stance, centred")
    directions = {
        "left": (
            "HARD ORIENTATION CONSTRAINT: show a strict left-facing side profile for the entire character. "
            "Do not use a front, three-quarter or right-facing view."
        ),
        "right": (
            "HARD ORIENTATION CONSTRAINT: show a strict right-facing side profile for the entire character. "
            "Do not use a front, three-quarter or left-facing view."
        ),
        "front": (
            "HARD ORIENTATION CONSTRAINT: show the character facing directly forward. "
            "Do not use a profile or three-quarter view."
        ),
        "preserve": (
            "HARD ORIENTATION CONSTRAINT: copy the exact camera-relative facing angle and pose from the input image. "
            "Do not rotate, turn, mirror or reinterpret the character toward a front, profile or three-quarter view."
        ),
    }
    direction = directions.get(orientation, directions["preserve"])
    return (
        f"{direction} This orientation rule has priority over aesthetic cleanup. Prepare a clean full-body animation "
        "reference of this exact same single character. "
        "Preserve identity, face, hairstyle, costume, accessories, body proportions, silhouette, colours, linework "
        "and art style exactly. Copy only details that are visibly present in the input; do not invent or complete "
        "occluded costume details. Add no bag, pouch, belt, holster, weapon, jewellery, logo or other accessory. "
        "Show the complete character from head to feet, centered, upright and at a useful large "
        "scale, with both feet planted on one horizontal ground line. Use a flat neutral medium-gray background. "
        "No crop, no camera perspective, no extra objects, no text, no shadow, no new costume details and no redesign."
    )


def build_qwen_pose_workflow(
    image_name: str,
    prompt: str,
    seed: int,
    size: int = 1024,
    orientation: str = "preserve",
    filename_prefix: str = "SpriteStudio/prepared",
) -> dict:
    """Qwen Image Edit graph that redraws the reference as a clean full-body animation reference."""
    size = max(256, min(2048, int(round(size / 16)) * 16))
    # Preserve-mode is deliberately conservative: it cleans the supplied pose
    # without giving Qwen enough freedom to invent unseen costume details.
    denoise = 0.35 if orientation == "preserve" else 1.0
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": QWEN_MODELS["diffusion_model"], "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": QWEN_MODELS["lora"], "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": QWEN_MODELS["text_encoder"], "type": "qwen_image", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": QWEN_MODELS["vae"]}},
        "5": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "6": {"class_type": "TextEncodeQwenImageEdit", "inputs": {"clip": ["3", 0], "vae": ["4", 0], "image": ["5", 0], "prompt": prompt}},
        "7": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["6", 0]}},
        "8": {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["4", 0]}},
        "9": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["2", 0], "shift": 3.1}},
        "10": {"class_type": "KSampler", "inputs": {"model": ["9", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["8", 0], "seed": int(seed), "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": denoise}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["4", 0]}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": filename_prefix}},
    }


def preset_of(preset_id: str, presets: list[dict]) -> dict | None:
    return next((item for item in presets if item.get("id") == preset_id), None) if preset_id else None


def _usable_foreground(opened: Image.Image) -> np.ndarray:
    rgba = np.asarray(opened.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[:, :, 3]
    if int(alpha.min()) < 245 and int((alpha > 12).sum()) >= 32:
        return rgba

    rgb = rgba[:, :, :3]
    keyed = chroma_to_rgba(
        rgb,
        None,
        threshold=16.0,
        feather=10.0,
        keep_largest=False,
    )
    coverage = float((keyed[:, :, 3] > 12).mean())
    if 0.005 <= coverage <= 0.92:
        return keyed
    return np.dstack([rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)])


def prepare_h3_endpoint_pair(first: Path, last: Path, prepared_first: Path, prepared_last: Path,
                             background: tuple[int, int, int] = (128, 128, 128), size: int = 768) -> dict:
    """Use one coordinate transform for both endpoint images, never fit each pose."""
    if (prepared_first.parent / "game_workflow.json").is_file():
        return {"policy": "measured_shared_reference_transform",
                "first": normalize_reference(first, prepared_first, size, background=background),
                "last": normalize_reference(last, prepared_last, size, background=background)}
    with Image.open(first) as a, Image.open(last) as b:
        images = [a.convert("RGBA"), b.convert("RGBA")]
    if background != (128, 128, 128):  # a coloured screen has to reach the subject: cut opaque pictures out first
        images = [Image.fromarray(_usable_foreground(i), "RGBA") if i.getchannel("A").getextrema()[0] >= 245 else i for i in images]
    width, height = max(i.width for i in images), max(i.height for i in images)
    scale = min(size/width, size/height)
    translation = [round((size-round(width*scale))/2), round((size-round(height*scale))/2)]
    metadata = {"policy": "shared_full_frame_transform", "scale": scale, "translation": translation,
                "source_dimensions": [list(i.size) for i in images], "prepared_dimensions": [size, size],
                "source_scale_assumption": "Both images share source pixel scale; use measured calibration for other assets."}
    for image, output in zip(images, [prepared_first, prepared_last]):
        resized = image.resize((max(1, round(image.width*scale)), max(1, round(image.height*scale))), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (size, size), (*background, 255))
        canvas.alpha_composite(resized, tuple(translation))
        canvas.convert("RGB").save(output)
    return metadata


def normalize_reference(
    source: Path,
    destination: Path,
    size: int | tuple[int, int] = 1024,
    foreground_height_fraction: float = 0.78,
    ground_line_fraction: float = 0.92,
    background: tuple[int, int, int] = (128, 128, 128),
    foreground_width_fraction: float = 0.84,
    centred: bool = False,
) -> dict:
    """Prepare a reference on a stable flat canvas (neutral grey unless a backdrop colour is given; the
    generation prompt names the same colour). It stands on the ground line, or sits in the middle when
    centred: a ship or an explosion has no ground."""
    if (destination.parent / "game_workflow.json").is_file():
        from .game_workflow import load_workflow
        settings, profile = load_workflow(destination.parent)
        transform = settings.calibration.reference_transform or profile.reference_transform
        if transform is None:
            raise ValueError("Calibrated generation requires a measured profile reference_transform. Configure it instead of fitting each pose.")
        canvas_width, canvas_height = size if isinstance(size, tuple) else (size, size)
        with Image.open(source) as opened:
            original = opened.convert("RGBA")
        rgba = Image.fromarray(_usable_foreground(original), "RGBA")
        target = (max(1, round(rgba.width*transform.scale)), max(1, round(rgba.height*transform.scale)))
        resized = rgba.resize(target, Image.Resampling.LANCZOS)
        tx, ty = round(transform.translation.x), round(transform.translation.y)
        bounds = resized.getchannel("A").getbbox()
        if bounds and (bounds[0]+tx < 0 or bounds[1]+ty < 0 or bounds[2]+tx > canvas_width or bounds[3]+ty > canvas_height):
            raise ValueError("Calibrated reference exceeds provider framing. Use tracking, another supported provider, or an explicit recorded scale reduction.")
        canvas = Image.new("RGBA", (canvas_width, canvas_height), (*background, 255))
        canvas.alpha_composite(resized, (tx, ty))
        canvas.convert("RGB").save(destination)
        return {"original_width": rgba.width, "original_height": rgba.height, "prepared_width": canvas_width,
                "prepared_height": canvas_height, "small_source_warning": max(rgba.size) < 512,
                "reference_transform": transform.model_dump(), "actual_translation": [tx, ty], "upscaled": transform.scale > 1}
    if isinstance(size, tuple):
        canvas_width = max(256, int(size[0]))
        canvas_height = max(256, int(size[1]))
    else:
        canvas_width = canvas_height = max(256, int(size))
    foreground_height_fraction = max(0.3, min(0.9, float(foreground_height_fraction)))
    ground_line_fraction = max(foreground_height_fraction, min(0.98, float(ground_line_fraction)))
    with Image.open(source) as opened:
        original_width, original_height = opened.size
        rgba = _usable_foreground(opened)

    alpha = rgba[:, :, 3]
    points = np.argwhere(alpha > 12)
    if points.size:
        y0, x0 = points.min(axis=0)
        y1, x1 = points.max(axis=0) + 1
    else:
        y0, x0, y1, x1 = 0, 0, rgba.shape[0], rgba.shape[1]
    x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
    crop = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")
    foreground_width = max(1, x1 - x0)
    foreground_height = max(1, y1 - y0)
    scale = min(
        (canvas_width * foreground_width_fraction) / foreground_width,
        (canvas_height * foreground_height_fraction) / foreground_height,
    )
    target_width = max(1, int(round(foreground_width * scale)))
    target_height = max(1, int(round(foreground_height * scale)))
    crop = crop.resize((target_width, target_height), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (canvas_width, canvas_height), (*background, 255))
    left = int(round((canvas_width - target_width) / 2))
    ground_y = int(round(canvas_height * ground_line_fraction))
    if centred:
        ground_y = (canvas_height + target_height) // 2
    top = ground_y - target_height
    canvas.alpha_composite(crop, (left, top))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(destination, optimize=True)

    largest_dimension = max(foreground_width, foreground_height)
    return {
        "original_width": original_width,
        "original_height": original_height,
        "foreground_width": foreground_width,
        "foreground_height": foreground_height,
        "foreground_largest_dimension": largest_dimension,
        "small_source_warning": largest_dimension < 512,
        "prepared_width": canvas_width,
        "prepared_height": canvas_height,
        "ground_line": ground_y,
        "foreground_height_fraction": foreground_height_fraction,
        "ground_line_fraction": ground_y / canvas_height if centred else ground_line_fraction,
    }


def orientation_from_preset(requested: str, preset_id: str, presets: list[dict]) -> str:
    requested = str(requested or "auto").lower()
    if requested != "auto":
        return requested
    preset = next((item for item in presets if item.get("id") == preset_id), None)
    guidance = str((preset or {}).get("orientation", "")).lower()
    if "left-facing" in guidance or "face left" in guidance:
        return "left"
    if "right-facing" in guidance or "face right" in guidance:
        return "right"
    if "front" in guidance:
        return "front"
    return "preserve"
