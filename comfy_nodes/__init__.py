# SpriteTake Studio nodes for ComfyUI
# Copyright 2026 Bjorn Le Roux (https://github.com/bjornleroux)
#
# These nodes run inside ComfyUI and share its licence, the GNU GPL version 3 (LICENSE in this folder).
# They come without any warranty. Under section 7(b) of that licence, every copy and changed version
# must keep the two lines at the top of this file.
from __future__ import annotations

import torch

import comfy.model_management as model_management
import comfy.utils


_MATANYONE = None


def _matanyone():
    """MatAnyone 2 from env/third_party (setup-matting.ps1), loaded once per backend."""
    global _MATANYONE
    if _MATANYONE is None:
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "env" / "third_party" / "MatAnyone2"
        weights = root / "pretrained_models" / "matanyone2.pth"
        if not weights.is_file():
            raise RuntimeError(f"MatAnyone 2 is not installed ({weights} is missing). Run setup-matting.ps1.")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from hydra.core.global_hydra import GlobalHydra
        from matanyone2.utils.get_default_model import get_matanyone2_model

        GlobalHydra.instance().clear()  # get_matanyone2_model initialises hydra itself
        _MATANYONE = get_matanyone2_model(str(weights), model_management.get_torch_device())
    return _MATANYONE


class SpriteStudioMatAnyone:
    """Video matte: carries a first-frame mask through the clip with MatAnyone 2's memory.
    The first frame is repeated `warmup` times to settle its alpha; the seed is dilated then
    eroded by `radius` px, as MatAnyone 2's own inference does."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "seed": ("MASK",),
            "warmup": ("INT", {"default": 10, "min": 0, "max": 60}),
            "radius": ("INT", {"default": 8, "min": 0, "max": 64}),
        }}

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("alpha",)
    FUNCTION = "matte"
    CATEGORY = "SpriteTake Studio/matting"

    def matte(self, images, seed, warmup, radius):
        import numpy as np
        import torch.nn.functional as F

        model = _matanyone()  # puts MatAnyone 2 on sys.path
        from matanyone2.inference.inference_core import InferenceCore
        from matanyone2.utils.inference_utils import gen_dilate, gen_erosion

        device = model_management.get_torch_device()
        frames = images[..., :3]
        height, width = frames.shape[1:3]
        mask = seed[0:1].unsqueeze(0).float()
        if mask.shape[-2:] != (height, width):
            mask = F.interpolate(mask, size=(height, width), mode="nearest")
        mask = np.where(mask[0, 0].cpu().numpy() > 0.5, 255, 0).astype(np.uint8)
        if radius > 0:
            mask = gen_erosion(gen_dilate(mask, radius, radius), radius, radius)
        mask = torch.from_numpy(mask).float().to(device)

        processor = InferenceCore(model, cfg=model.cfg)
        alphas = []
        pbar = comfy.utils.ProgressBar(frames.shape[0] + warmup)
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            for step in range(frames.shape[0] + warmup):
                image = frames[max(0, step - warmup)].permute(2, 0, 1).float().to(device)
                if step == 0:
                    processor.step(image, mask, objects=[1])
                    prob = processor.step(image, first_frame_pred=True)
                elif step <= warmup:
                    prob = processor.step(image, first_frame_pred=True)
                else:
                    prob = processor.step(image)
                if step >= warmup:
                    alphas.append(processor.output_prob_to_mask(prob).float().clamp(0, 1).to(model_management.intermediate_device()))
                pbar.update(1)
        del processor
        model_management.soft_empty_cache()
        return (torch.stack(alphas),)


class SpriteStudioMaskFolder:
    """The PNG images in a folder, in name order, as one mask batch (their red channel)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"folder": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("MASK",)
    FUNCTION = "load"
    CATEGORY = "SpriteTake Studio/matting"

    def load(self, folder):
        from pathlib import Path

        import numpy as np
        from PIL import Image

        paths = sorted(Path(folder).glob("*.png"))
        if not paths:
            raise RuntimeError(f"No PNG masks in {folder}.")
        masks = [np.asarray(Image.open(path).convert("RGB"))[..., 0].astype(np.float32) / 255.0 for path in paths]
        return (torch.from_numpy(np.stack(masks)),)


class SpriteStudioCorridorKey:
    """Green-screen colour: CorridorKey (env/third_party/CorridorKey, setup-matting.ps1; Corridor Key
    Licence, based on CC BY-NC-SA 4.0) keys each frame at 2048 px from a coarse alpha hint
    and returns the despilled straight sRGB colour and its alpha. Loaded per run and released after,
    so its ~5 GB do not stay beside the video models."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "hint": ("MASK",),
            "despill": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("colour", "alpha")
    FUNCTION = "key"
    CATEGORY = "SpriteTake Studio/matting"

    def key(self, images, hint, despill):
        import os
        import sys
        from pathlib import Path

        import numpy as np

        root = Path(__file__).resolve().parents[1] / "env" / "third_party" / "CorridorKey"
        weights = root / "CorridorKeyModule" / "checkpoints" / "CorridorKey_v1.0.safetensors"
        if not weights.is_file():
            raise RuntimeError(f"CorridorKey is not installed ({weights} is missing). Run setup-matting.ps1.")
        os.environ.setdefault("CORRIDORKEY_SKIP_COMPILE", "1")  # max-autotune compiling costs more than one clip
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from CorridorKeyModule.core import color_utils as cu
        from CorridorKeyModule.inference_engine import CorridorKeyEngine

        model_management.unload_all_models()
        engine = CorridorKeyEngine(str(weights), device=str(model_management.get_torch_device()), img_size=2048)
        colours, alphas = [], []
        pbar = comfy.utils.ProgressBar(images.shape[0])
        try:
            for index in range(images.shape[0]):
                rgb = (images[index, ..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
                mask = hint[min(index, hint.shape[0] - 1)].float().cpu().numpy()
                processed = engine.process_frame(rgb, mask, despill_strength=float(despill), auto_despeckle=True,
                                                 generate_comp=False)["processed"].astype(np.float32)
                alpha = np.clip(processed[..., 3], 0.0, 1.0)
                straight = np.clip(processed[..., :3] / np.maximum(alpha, 1e-4)[..., None], 0.0, 1.0)
                colours.append(torch.from_numpy(np.clip(cu.linear_to_srgb(straight), 0.0, 1.0).astype(np.float32)))
                alphas.append(torch.from_numpy(alpha))
                pbar.update(1)
        finally:
            del engine
            model_management.soft_empty_cache()
        return (torch.stack(colours), torch.stack(alphas))


NODE_CLASS_MAPPINGS = {
    "SpriteStudioCorridorKey": SpriteStudioCorridorKey,
    "SpriteStudioMaskFolder": SpriteStudioMaskFolder,
    "SpriteStudioMatAnyone": SpriteStudioMatAnyone,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SpriteStudioCorridorKey": "CorridorKey Green Screen Colour (SpriteTake Studio)",
    "SpriteStudioMaskFolder": "Masks From Folder (SpriteTake Studio)",
    "SpriteStudioMatAnyone": "MatAnyone 2 Video Matte (SpriteTake Studio)",
}

