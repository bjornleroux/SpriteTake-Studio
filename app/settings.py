"""What this computer's user chose: their ComfyUI, extra model folders and model pack.

Kept in data/settings.json, which git ignores. Nothing here is a default path to someone's drive:
with no settings the app starts, opens the Models screen and asks."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "data" / "settings.json"
DEFAULTS = {
    "comfy_root": None,     # the folder with ComfyUI's main.py
    "comfy_python": None,   # only when it is not where ComfyUI installs put it
    "model_roots": [],      # extra folders laid out like ComfyUI/models
    "download_root": None,  # which models folder downloads go to; None = ComfyUI's own
    "pack": "minimax_h3",
    "versions": {},         # pack id -> the smaller version picked for it; not there = the standard files
    "licences": {},         # pack id -> the licences accepted before a download, with the date
}
_lock = threading.RLock()


def load() -> dict:
    with _lock:
        try:
            stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stored = {}
        if not isinstance(stored, dict):
            stored = {}
        return {key: stored.get(key, json.loads(json.dumps(default))) for key, default in DEFAULTS.items()}


def save(**changes) -> dict:
    unknown = set(changes) - set(DEFAULTS)
    if unknown:
        raise KeyError(", ".join(sorted(unknown)))
    with _lock:
        merged = load() | changes
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = SETTINGS_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        os.replace(temporary, SETTINGS_PATH)
        return merged
