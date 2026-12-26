"""A pretend ComfyUI install and private settings, so setup tests never read or change the real ones."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import comfy_install, main, packs, settings


def fake_comfy(folder: Path, version="0.49.3") -> Path:
    root = folder / "ComfyUI"
    (root / "comfy").mkdir(parents=True)
    for name in ("diffusion_models", "text_encoders", "vae", "loras", "model_patches"):
        (root / "models" / name).mkdir(parents=True)
    for name in ("main.py", "folder_paths.py"):
        (root / name).write_text("", encoding="utf-8")
    (root / "comfyui_version.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python3")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    return root


class SetupCase(unittest.TestCase):
    """Each test gets its own settings file, user packs folder and ComfyUI."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        for target, name, value in (
            (settings, "SETTINGS_PATH", self.folder / "settings.json"),
            (packs, "USER_DIR", self.folder / "packs"),
            (comfy_install, "PATHS_FILE", self.folder / "paths.yaml"),
            (comfy_install, "_desktop_folder", lambda: self.folder / "no-desktop"),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        comfy_install.forget_index()
        self.addCleanup(comfy_install.forget_index)
        self.comfy = fake_comfy(self.folder)

    def connect(self, **changes):
        settings.save(comfy_root=str(self.comfy), **changes)
        comfy_install.forget_index()

    def put(self, kind, name, content=b"x", root=None):
        path = (root or self.comfy / "models") / kind / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        comfy_install.forget_index()
        return path

    def install_pack(self, pack_id="minimax_h3", mode=None):
        pack = packs.get(pack_id)
        for file in pack.files:
            if mode is None or file.key in pack.modes[mode].files:
                self.put(file.folder, file.name)


WAN_I2V = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan_i2v.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5.safetensors", "type": "wan"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_vae.safetensors"}},
    "4": {"class_type": "LoadImage", "inputs": {"image": "example.png"}, "_meta": {"title": "Start image"}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, static", "clip": ["2", 0]}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a dog runs", "clip": ["2", 0]}},
    "7": {"class_type": "WanImageToVideo", "inputs": {"positive": ["6", 0], "negative": ["5", 0], "vae": ["3", 0],
                                                       "start_image": ["4", 0], "width": 640, "height": 640, "length": 81, "batch_size": 1}},
    "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["7", 0], "negative": ["7", 1], "latent_image": ["7", 2],
                                                "seed": 5, "steps": 20, "cfg": 5.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
    "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
    "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": 16}},
    "11": {"class_type": "SaveVideo", "inputs": {"video": ["10", 0], "filename_prefix": "video/ComfyUI", "format": "auto", "codec": "auto"}},
}
WAN_INPUTS = {"image": [("4", "image")], "prompt": [("6", "text")], "seed": [("8", "seed")], "frames": [("7", "length")],
              "width": [("7", "width")], "height": [("7", "height")]}
WAN_RENDER = {"size": 640, "fps": 16, "lengths": [81, 121]}


class RenderCase(SetupCase):
    """The user's own workflow is chosen and its files are there; everything but ComfyUI itself is real."""

    def setUp(self):
        super().setUp()
        self.connect()
        packs.add_workflow("My Wan", "first_frame", WAN_I2V, WAN_INPUTS, WAN_RENDER)
        settings.save(pack="my-wan")
        for kind, name in (("diffusion_models", "wan_i2v"), ("text_encoders", "umt5"), ("vae", "wan_vae")):
            self.put(kind, f"{name}.safetensors")
        jobs = self.folder / "jobs"
        jobs.mkdir()
        self.queued = []
        for name, value in (("JOBS_DIR", jobs), ("ensure_comfy_running", lambda: None), ("free_memory", lambda *a, **k: None),
                            ("upload_image", lambda path: f"up_{path.name}"), ("queue_prompt", lambda graph: self.queued.append(graph) or "id"),
                            ("wait_for_prompt", lambda prompt_id: {}), ("download_generated_video", self.video)):
            patcher = patch.object(main, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def video(self, history, destination):
        import cv2
        import numpy as np
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), 16, (640, 640))
        for n in range(24):
            frame = np.full((640, 640, 3), 128, np.uint8)
            frame[200:500, 200 + 4 * n:320 + 4 * n] = (30, 60, 200)
            writer.write(frame)
        writer.release()
        return destination

    def generate(self, **data):
        import io
        from PIL import Image
        image = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
        image.paste((200, 60, 30, 255), (200, 60, 400, 560))
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return TestClient(main.app).post("/api/generate", data={"action": "walk forward", "seed": "-1", "video_frames": "192", "frame_count": "4", **data},
                                         files={"reference": ("hero.png", buffer.getvalue(), "image/png")})
