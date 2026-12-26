"""Kimodo in SpriteTake Studio: loading the model and converting its motion to ours.

Runs in the Kimodo environment (a Kimodo folder next to this one, or SPRITE_STUDIO_KIMODO). Kimodo-SOMA-RP is a
text- and keyframe-conditioned motion diffusion model (NVIDIA Open Model License: commercial use,
NVIDIA claims no rights in outputs). It uses the same SOMA 30-joint skeleton, joint order and bone
lengths as MotionBricks, so positions move between the two with an axis change only: ours is
x forward, y left, z up; Kimodo's is x left, y up, z forward. See docs/kimodo.md.
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

HZ = 30
MODEL = "kimodo-soma-rp"
MAX_FRAMES = 300  # 10 s per prompt at 30 Hz
# Kimodo's text encoder is LLM2Vec on Llama-3-8B-Instruct. meta-llama's repo is gated; this mirror's
# safetensors have the same SHA-256, so the embeddings are the same. Override with SPRITE_STUDIO_LLAMA_REPO.
LLAMA_REPO = os.environ.get("SPRITE_STUDIO_LLAMA_REPO", "NousResearch/Meta-Llama-3-8B-Instruct")
ENCODER_DIR = Path(os.environ.get("SPRITE_STUDIO_KIMODO", Path(__file__).resolve().parents[3]/"Kimodo"))/"encoders"
JOINTS = ['Hips', 'Spine1', 'Spine2', 'Chest', 'Neck1', 'Neck2', 'Head', 'Jaw', 'LeftEye', 'RightEye', 'LeftShoulder',
          'LeftArm', 'LeftForeArm', 'LeftHand', 'LeftHandThumbEnd', 'LeftHandMiddleEnd', 'RightShoulder', 'RightArm',
          'RightForeArm', 'RightHand', 'RightHandThumbEnd', 'RightHandMiddleEnd', 'LeftLeg', 'LeftShin', 'LeftFoot',
          'LeftToeBase', 'RightLeg', 'RightShin', 'RightFoot', 'RightToeBase']
PROVENANCE = {"engine": "Kimodo-SOMA-RP (nv-tlabs/kimodo)", "model_licence": "NVIDIA Open Model License; commercial use allowed",
              "training_data": "Bones Rigplay 1 (proprietary mocap licensed by NVIDIA)",
              "text_encoder": "LLM2Vec-Meta-Llama-3-8B-Instruct (Llama 3 Community License)"}


def to_kimodo(world: np.ndarray) -> np.ndarray:
    """Ours (x forward, y left, z up) to Kimodo (x left, y up, z forward). A proper rotation."""
    return np.stack([world[..., 1], world[..., 2], world[..., 0]], -1)


def from_kimodo(points: np.ndarray) -> np.ndarray:
    return np.stack([points[..., 2], points[..., 0], points[..., 1]], -1)


def use_ungated_llama():
    """Point Kimodo's LLM2Vec text encoder at LLAMA_REPO.

    The LLM2Vec adapters name meta-llama/Meta-Llama-3-8B-Instruct as their base. Local copies of the
    adapters name LLAMA_REPO instead. config.json keeps meta-llama's _name_or_path, which LLM2Vec
    reads to choose the Llama 3 prompt format.
    """
    from huggingface_hub import snapshot_download

    loading = importlib.import_module("kimodo.model.load_model")
    kwargs = loading.TEXT_ENCODER_PRESETS["llm2vec"]["kwargs"]
    for key in ("base_model_name_or_path", "peft_model_name_or_path"):
        repo = kwargs[key]
        if Path(repo).is_dir():
            continue
        local = ENCODER_DIR/repo.split("/")[-1]
        config_path = local/"adapter_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else None
        if config is None or config.get("base_model_name_or_path") != LLAMA_REPO:
            local.mkdir(parents=True, exist_ok=True)
            for item in Path(snapshot_download(repo)).iterdir():
                if item.is_file():
                    shutil.copyfile(item.resolve(), local/item.name)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["base_model_name_or_path"] = LLAMA_REPO
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        kwargs[key] = str(local)
    os.environ.setdefault("TEXT_ENCODER_MODE", "local")


def skip_empty_conditions():
    """Let a prompt segment hold no keys of some constraint type.

    Multi-prompt generation crops every constraint set to each segment. A set with no frames in a
    segment still adds an empty entry, which Kimodo's condition writer cannot reshape. Treat an
    empty feature as absent instead.
    """
    from kimodo.motion_rep import conditioning

    gather = conditioning.ConditionWriters.gather
    if getattr(gather, "skips_empty", False):
        return

    def gather_non_empty(self, fname):
        entries = self.index_dict.get(fname) or []
        if not any(len(x) for x in entries):
            return None
        return gather(self, fname)

    gather_non_empty.skips_empty = True
    conditioning.ConditionWriters.gather = gather_non_empty


def load(device: str | None = None):
    """The Kimodo model, with the ungated text encoder and the empty-segment fix."""
    import torch
    from kimodo import load_model

    use_ungated_llama()
    skip_empty_conditions()
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    return load_model(MODEL, device=device, default_family="Kimodo")


def soma30(output: dict, joints: list[str] = JOINTS, sample: int = 0) -> np.ndarray:
    """Kimodo's SOMA77 posed joints for one sample, as SOMA30 in Kimodo axes."""
    from kimodo.skeleton import SOMASkeleton77

    names = list(SOMASkeleton77().bone_order_names)
    posed = output["posed_joints"]
    if posed.ndim == 4:  # [samples, frames, joints, 3]
        posed = posed[sample]
    return posed[:, [names.index(j) for j in joints]]


def contacts(output: dict, sample: int = 0) -> np.ndarray:
    """Foot contacts [frames, 4]: left heel, left toe, right heel, right toe, as MotionBricks orders them."""
    feet = np.asarray(output["foot_contacts"], dtype=np.float32)
    return feet[sample] if feet.ndim == 3 else feet


# --- posing Kimodo's rest skeleton onto joint positions (keys for takes) ---

def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction a onto direction b."""
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2*np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k/(1 + c)


def kabsch(rest: np.ndarray, posed: np.ndarray) -> np.ndarray:
    """Rotation R minimising |R rest - posed| over row vectors."""
    u, _, vt = np.linalg.svd(posed.T @ rest)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def fit_global_rots(points: np.ndarray, neutral: np.ndarray, parents: list[int]) -> np.ndarray:
    """Global joint rotations that pose Kimodo's rest skeleton onto the given joint positions.

    Joints with two or more children are solved by Kabsch over the child offsets. Joints with one
    child swing from the parent's rotation, so they inherit its twist. Leaves copy their parent.
    """
    count = len(parents)
    children = [[c for c in range(count) if parents[c] == j] for j in range(count)]
    rots = np.zeros(points.shape[:2] + (3, 3))
    for t in range(points.shape[0]):
        p = points[t]
        for j in range(count):
            base = np.eye(3) if parents[j] < 0 else rots[t, parents[j]]
            kids = children[j]
            if len(kids) >= 2:
                rots[t, j] = kabsch(neutral[kids] - neutral[j], p[kids] - p[j])
            elif len(kids) == 1:
                c = kids[0]
                rots[t, j] = rotation_between(base @ (neutral[c] - neutral[j]), p[c] - p[j]) @ base
            else:
                rots[t, j] = base
    return rots
