"""MiniMax H3 graphs for the user's ComfyUI, built only from nodes that ComfyUI ships with."""
from __future__ import annotations

from .packs import loaded_name

H3_REF_TRANSFORMER = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
H3_I2V_TRANSFORMER = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
H3_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
H3_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
H3_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
H3_REF_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
H3_I2V_LORA = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
H3_FPS = 24.0
H3_FUN_CONTROLNET = "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"  # models/model_patches


def _base_workflow(
    transformer: str,
    lora: str,
    seed: int,
    shift_video: float,
    shift_audio: float,
) -> dict:
    """The proven four-step H3 Turbo sampling stack used by both modes."""
    return {
        # The compute dtype stays on ComfyUI's model-aware default: forcing the INT8 ConvRot
        # checkpoints to fp16 can produce non-finite latents on Blackwell, which decode to an
        # all-black video. fp16 accumulation is safe; comfy_runtime turns it on at launch.
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": loaded_name(transformer), "weight_dtype": "default"}},
        "2": {
            "class_type": "EasyCache",
            "inputs": {
                "model": ["1", 0],
                "reuse_threshold": 0.3,
                "start_percent": 0.2,
                "end_percent": 0.9,
                "verbose": False,
            },
        },
        "3": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["2", 0], "lora_name": lora, "strength_model": 1.0},
        },
        "4": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {"model": ["3", 0], "shift_video": shift_video, "shift_audio": shift_audio},
        },
        "5": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": H3_TEXT_ENCODER, "type": "minimax", "device": "default"},
        },
        "6": {"class_type": "VAELoader", "inputs": {"vae_name": H3_VIDEO_VAE}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["1", 0], "scheduler": "beta", "steps": 4, "denoise": 1.0},
        },
        "10": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["4", 0], "conditioning": ["13", 0]},
        },
        "11": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["7", 0],
                "guider": ["10", 0],
                "sampler": ["8", 0],
                "sigmas": ["9", 0],
                "latent_image": ["13", 1],
            },
        },
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["6", 0]}},
    }


def _add_video_output(workflow: dict, filename_prefix: str) -> None:
    """Save node 12's frames as H.264 at CRF 16: keying needs cleaner edges than the default 18."""
    workflow["19"] = {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": H3_FPS}}
    workflow["20"] = {"class_type": "SaveVideo", "inputs": {
        "video": ["19", 0], "filename_prefix": filename_prefix, "format": "mp4", "codec": "h264",
        "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 16.0}}


def _add_clip(workflow: dict, node: str, name: str, frames: int) -> None:
    """An uploaded clip as an image batch on `node`. Clips are prepared at 24 FPS before upload."""
    workflow[f"{node}0"] = {"class_type": "LoadVideo", "inputs": {"file": name}}
    workflow[f"{node}1"] = {"class_type": "GetVideoComponents", "inputs": {"video": [f"{node}0", 0]}}
    workflow[node] = {"class_type": "ImageFromBatch", "inputs": {"image": [f"{node}1", 0], "batch_index": 0, "length": int(frames)}}


def _video_output(filename_prefix: str) -> dict:
    """The VideoHelperSuite save node, for scripts outside the app."""
    return {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["12", 0],
            "frame_rate": 24.0,
            "loop_count": 0,
            "filename_prefix": filename_prefix,
            "format": "video/h264-mp4",
            "pix_fmt": "yuv420p",
            "crf": 16,
            "save_metadata": True,
            "trim_to_audio": False,
            "pingpong": False,
            "save_output": True,
        },
    }


def build_h3_reference_workflow(
    image_name: str,
    prompt: str,
    seed: int,
    video_frames: int = 124,
    driving_video_name: str | None = None,
    filename_prefix: str = "SpriteStudio/minimax_h3_ref2v",
    extra_reference_names: list[str] | None = None,
) -> dict:
    workflow = _base_workflow(H3_REF_TRANSFORMER, H3_REF_LORA, seed, 12.0, 3.0)
    workflow["14"] = {"class_type": "VAELoader", "inputs": {"vae_name": H3_AUDIO_VAE}}
    workflow["15"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    conditioning = {
        "clip": ["5", 0],
        "vae": ["6", 0],
        "audio_vae": ["14", 0],
        "prompt": prompt,
        "width": 768,
        "height": 768,
        "length": int(video_frames),
        "ref_image_size": "match",
        "ref_images.ref_image_0": ["15", 0],
    }
    for n, name in enumerate(extra_reference_names or [], start=1):
        node = str(30+n)
        workflow[node] = {"class_type": "LoadImage", "inputs": {"image": name}}
        conditioning[f"ref_images.ref_image_{n}"] = [node, 0]
    if driving_video_name:
        _add_clip(workflow, "16", driving_video_name, video_frames)
        conditioning["ref_videos.ref_video_0"] = ["16", 0]
    workflow["13"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": conditioning}
    _add_video_output(workflow, filename_prefix)
    return workflow


def build_h3_first_frame_workflow(
    image_name: str,
    prompt: str,
    seed: int,
    video_frames: int = 124,
    anchor_last_frame: bool = False,
    filename_prefix: str = "SpriteStudio/minimax_h3_i2v",
    last_image_name: str | None = None,
    width: int = 768,
    height: int = 768,
) -> dict:
    if last_image_name and anchor_last_frame:
        raise ValueError("Choose a distinct last image or return-to-first anchoring, not both.")
    workflow = _base_workflow(H3_I2V_TRANSFORMER, H3_I2V_LORA, seed, 6.0, 3.0)
    workflow["15"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    conditioning = {
        "clip": ["5", 0],
        "vae": ["6", 0],
        "prompt": prompt,
        "width": int(width),
        "height": int(height),
        "length": int(video_frames),
        "first_frame": ["15", 0],
    }
    if last_image_name:
        workflow["16"] = {"class_type": "LoadImage", "inputs": {"image": last_image_name}}
        conditioning["last_frame"] = ["16", 0]
    elif anchor_last_frame:
        conditioning["last_frame"] = ["15", 0]
    workflow["13"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": conditioning}
    _add_video_output(workflow, filename_prefix)
    return workflow


def build_h3_control_workflow(
    image_name: str,
    prompt: str,
    seed: int,
    control_video_name: str,
    video_frames: int = 124,
    strength: float = 1.0,
    extra_reference_names: list[str] | None = None,
    filename_prefix: str = "SpriteStudio/minimax_h3_control",
) -> dict:
    """H3 ref2v patched with the Fun ControlNet-Union, following a pose (or depth, edge) control
    video frame for frame. EasyCache is left out: it skips steps the control patch must see."""
    workflow = _base_workflow(H3_REF_TRANSFORMER, H3_REF_LORA, seed, 12.0, 3.0)
    workflow.pop("2")
    workflow["3"]["inputs"]["model"] = ["1", 0]
    workflow["15"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    conditioning = {
        "clip": ["5", 0],
        "vae": ["6", 0],
        "prompt": prompt,
        "width": 768,
        "height": 768,
        "length": int(video_frames),
        "ref_image_size": "match",
        "ref_images.ref_image_0": ["15", 0],
    }
    for n, name in enumerate(extra_reference_names or [], start=1):
        node = str(30+n)
        workflow[node] = {"class_type": "LoadImage", "inputs": {"image": name}}
        conditioning[f"ref_images.ref_image_{n}"] = [node, 0]
    workflow["13"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": conditioning}
    _add_clip(workflow, "16", control_video_name, video_frames)
    workflow["40"] = {"class_type": "ModelPatchLoader", "inputs": {"name": H3_FUN_CONTROLNET}}
    workflow["41"] = {
        "class_type": "MiniMaxH3FunControlNetApply",
        "inputs": {"model": ["4", 0], "model_patch": ["40", 0], "vae": ["6", 0], "strength": float(strength),
                   "start_percent": 0.0, "end_percent": 1.0, "control_video": ["16", 0]},
    }
    workflow["10"]["inputs"]["model"] = ["41", 0]
    _add_video_output(workflow, filename_prefix)
    return workflow


H3_SAMPLER_SETTINGS = {
    "sampler": "euler",
    "scheduler": "beta",
    "steps": 4,
    "fp16_accumulation": True,
    "easycache": {"reuse_threshold": 0.3, "start_percent": 0.2, "end_percent": 0.9},
}


ANCHOR_LENGTHS = (5, 22, 39, 56)  # clip lengths MiniMaxH3AddGuide pins exactly (17k + 5)


def build_h3_anchored_workflow(
    prompt: str,
    seed: int,
    video_frames: int,
    head_video_name: str,
    head_frames: int,
    tail_video_name: str,
    tail_frames: int,
    model: str = "i2v",
    reference_names: list[str] | None = None,
    filename_prefix: str = "SpriteStudio/minimax_h3_anchored",
) -> dict:
    """H3 render with real clips pinned at both ends (stock MiniMaxH3AddGuide).

    The outgoing clip's frames leading into the hand-over are pinned at frame 0,
    the incoming clip's frames from its hand-over are pinned at the end, and H3
    generates only the bridge between them, seeing the actual rhythm, speed and
    phase on both sides. model "i2v" uses the first/last-frame transformer with
    no first/last image; "reference" uses the reference transformer with the
    endpoint artworks as identity references."""
    if head_frames not in ANCHOR_LENGTHS or tail_frames not in ANCHOR_LENGTHS:
        raise ValueError(f"Pinned clips must be {ANCHOR_LENGTHS} frames long.")
    if head_frames+tail_frames >= int(video_frames)-4:
        raise ValueError("The pinned clips leave no frames for the transition.")
    if model == "reference":
        workflow = _base_workflow(H3_REF_TRANSFORMER, H3_REF_LORA, seed, 12.0, 3.0)
        workflow["14"] = {"class_type": "VAELoader", "inputs": {"vae_name": H3_AUDIO_VAE}}
        conditioning = {"clip": ["5", 0], "vae": ["6", 0], "audio_vae": ["14", 0], "prompt": prompt,
                        "width": 768, "height": 768, "length": int(video_frames), "ref_image_size": "match"}
        for n, name in enumerate(reference_names or []):
            node = str(30+n)
            workflow[node] = {"class_type": "LoadImage", "inputs": {"image": name}}
            conditioning[f"ref_images.ref_image_{n}"] = [node, 0]
        workflow["13"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": conditioning}
    else:
        workflow = _base_workflow(H3_I2V_TRANSFORMER, H3_I2V_LORA, seed, 6.0, 3.0)
        workflow["13"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["5", 0], "vae": ["6", 0], "prompt": prompt, "width": 768, "height": 768, "length": int(video_frames)}}
    for node, name, frames in (("15", head_video_name, head_frames), ("16", tail_video_name, tail_frames)):
        _add_clip(workflow, node, name, frames)
    workflow["40"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
        "positive": ["13", 0], "latent": ["13", 1], "frame_idx": 0, "vae": ["6", 0], "image": ["15", 0]}}
    workflow["41"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
        "positive": ["40", 0], "latent": ["13", 1], "frame_idx": -int(tail_frames), "vae": ["6", 0], "image": ["16", 0]}}
    workflow["10"]["inputs"]["conditioning"] = ["41", 0]
    _add_video_output(workflow, filename_prefix)
    return workflow

