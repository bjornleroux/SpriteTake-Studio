"""Find and describe the user's own ComfyUI: its folder, Python, version and model folders.

ComfyUI is a prerequisite; nothing here installs or changes it. The model folders are the ones
ComfyUI itself would search (its models folder and its extra_model_paths.yaml) plus any the user
added in SpriteTake Studio, which are passed to ComfyUI at launch."""
from __future__ import annotations

import functools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import settings

ROOT = Path(__file__).resolve().parents[1]
PATHS_FILE = ROOT / "data" / "comfy-model-paths.yaml"
# Folder names under a models root that ComfyUI knows; packs may only name these.
MODEL_KINDS = ("diffusion_models", "text_encoders", "vae", "loras", "checkpoints", "clip_vision", "controlnet",
               "model_patches", "latent_upscale_models", "upscale_models", "audio_encoders", "style_models", "embeddings")
LEGACY = {"unet": "diffusion_models", "clip": "text_encoders"}  # ComfyUI maps the old names the same way
MODEL_SUFFIXES = (".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth", ".bin")
INDEX_SECONDS = 4.0


class InstallError(ValueError):
    """The chosen folder cannot be used; the message is written for the user."""


@dataclass(frozen=True)
class Install:
    root: Path
    python: Path
    version: str | None

    @property
    def main(self) -> Path:
        return self.root / "main.py"


def _is_root(folder: Path) -> bool:
    return (folder / "main.py").is_file() and (folder / "folder_paths.py").is_file() and (folder / "comfy").is_dir()


def _python_candidates(root: Path) -> list[Path]:
    """Where the usual installs keep the Python that runs ComfyUI, nearest first."""
    out = []
    for base in (root, root.parent):
        for env in (".venv", "venv"):
            out += [base / env / "Scripts" / "python.exe"] if os.name == "nt" else [base / env / "bin" / "python3", base / env / "bin" / "python"]
    if os.name == "nt":
        out += [root.parent / name / "python.exe" for name in ("python_embeded", "python_embedded")]  # ComfyUI's own spelling
    return out


def read_version(root: Path) -> str | None:
    try:
        text = (root / "comfyui_version.py").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = re.search(r'__version__\s*=\s*["\']([^"\']+)', text)
    return found.group(1) if found else None


def version_tuple(version: str | None) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version or "")[:3])


def resolve(folder: str | Path, python: str | Path | None = None) -> Install:
    """The install at or just below `folder`. Raises InstallError saying what to pick instead."""
    text = str(folder or "").strip().strip('"')
    if not text:
        raise InstallError("Choose the folder ComfyUI is installed in.")
    if text.startswith(("\\\\", "//")):
        raise InstallError("Choose a folder on this computer, not a network address.")
    chosen = Path(text).expanduser()
    if not chosen.is_dir():
        raise InstallError(f"There is no folder at {chosen}.")
    if chosen.name.lower() in {"models", "custom_nodes"}:
        chosen = chosen.parent
    root = next((c for c in (chosen, chosen / "ComfyUI") if _is_root(c)), None)
    if root is None:
        hint = " It holds models, but not the program." if (chosen / "models").is_dir() else ""
        raise InstallError(f"ComfyUI is not in {chosen}.{hint} Choose the folder that contains ComfyUI's main.py.")
    root = root.resolve()
    if python:
        given = Path(str(python).strip().strip('"')).expanduser()
        if not given.is_file():
            raise InstallError(f"There is no Python at {given}.")
        return Install(root, given, read_version(root))
    found = next((c for c in _python_candidates(root) if c.is_file()), None)
    if found is None:
        raise InstallError(f"Found ComfyUI in {root}, but not the Python it runs on. Enter the path to that Python.")
    return Install(root, found, read_version(root))  # not resolved: a venv's python is a link its packages depend on


def current() -> Install | None:
    """The configured install, or None when it is not set up or has moved."""
    chosen = settings.load()
    if not chosen["comfy_root"]:
        return None
    try:
        return resolve(chosen["comfy_root"], chosen["comfy_python"])
    except InstallError:
        return None


# ---------------------------------------------------------------- suggestions

def _desktop_folder() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Comfy Desktop"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Comfy Desktop"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "Comfy Desktop"


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _fixed_drives() -> list[Path]:
    if os.name != "nt":
        return []
    import ctypes
    letters = ctypes.windll.kernel32.GetLogicalDrives()
    drives = [f"{chr(65 + n)}:\\" for n in range(26) if letters >> n & 1]
    return [Path(d) for d in drives if ctypes.windll.kernel32.GetDriveTypeW(d) == 3]  # fixed disks: network drives can hang


def suggestions() -> list[dict]:
    """Installs found in the places ComfyUI usually lives. Quick look-ups only, no disk search."""
    home = Path.home()
    places = [Path(item["installPath"]) for item in _read_json(_desktop_folder() / "installations.json") or []
              if isinstance(item, dict) and isinstance(item.get("installPath"), str)]
    for base in (home, home / "Documents", home / "Desktop", home / "Downloads", *_fixed_drives()):
        places += [base / "ComfyUI", base / "ComfyUI_windows_portable"]
    found: dict[Path, dict] = {}
    for place in places:
        try:
            install = resolve(place)
        except (InstallError, OSError):
            continue
        found.setdefault(install.root, {"root": str(install.root), "version": install.version})
    return list(found.values())


def desktop_model_roots(root: Path) -> list[str]:
    """Shared model folders Comfy Desktop gives the installs it manages, or [] for any other install."""
    installs = [Path(item["installPath"]) for item in _read_json(_desktop_folder() / "installations.json") or []
                if isinstance(item, dict) and isinstance(item.get("installPath"), str)]
    if not any(root == path or path in root.parents for path in installs):
        return []
    listed = (_read_json(_desktop_folder() / "settings.json") or {}).get("modelsDirs") or []
    own = (root / "models").resolve()
    return [str(Path(d)) for d in listed if isinstance(d, str) and Path(d).is_dir() and Path(d).resolve() != own]


def gpu() -> str | None:
    """The graphics card's name and memory, without loading torch."""
    if sys.platform == "darwin":
        return "Apple Silicon (shared memory)" if platform.machine() == "arm64" else None
    tool = shutil.which("nvidia-smi")
    if not tool:
        return None
    try:
        out = subprocess.run([tool, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        name, memory = out.strip().splitlines()[0].rsplit(",", 1)
        return f"{name.strip()}, {round(int(memory) / 1024)} GB"
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


@functools.lru_cache(maxsize=1)
def gpu_gb() -> int | None:
    """The graphics card's memory, to suggest a model version that fits. None when it is not known."""
    found = re.search(r", (\d+) GB$", gpu() or "")
    return int(found[1]) if found else None


# -------------------------------------------------------------- model folders

def model_roots() -> list[Path]:
    """Folders laid out like ComfyUI/models, in the order ComfyUI searches them: its own first."""
    install = current()
    own = [install.root / "models"] if install else []
    return own + [Path(value) for value in settings.load()["model_roots"]]


def download_root() -> Path | None:
    roots = model_roots()
    chosen = settings.load()["download_root"]
    if chosen and Path(chosen) in roots:
        return Path(chosen)
    return roots[0] if roots else None


def _yaml_folders(path: Path) -> list[tuple[str, Path]]:
    """(kind, folder) pairs from a ComfyUI extra_model_paths.yaml, read the way ComfyUI reads it."""
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return []
    out = []
    for section in config.values() if isinstance(config, dict) else []:
        if not isinstance(section, dict):
            continue
        base = os.path.expandvars(os.path.expanduser(str(section.get("base_path") or "")))
        base_folder = Path(base) if os.path.isabs(base) else path.parent / base
        for kind, value in section.items():
            if kind in {"base_path", "is_default", "custom_nodes"} or not isinstance(value, str):
                continue
            out += [(LEGACY.get(kind, kind), base_folder / line.strip()) for line in value.splitlines() if line.strip()]
    return out


def model_folders(kind: str) -> list[Path]:
    install = current()
    legacy = [old for old, new in LEGACY.items() if new == kind]
    folders = [root / name for root in model_roots() for name in (kind, *legacy)]
    if install:
        folders += [folder for listed, folder in _yaml_folders(install.root / "extra_model_paths.yaml") if listed == kind]
    return list(dict.fromkeys(folders))


_index: dict[str, tuple[float, dict[str, tuple[Path, str]]]] = {}
_index_lock = threading.Lock()


def forget_index() -> None:
    with _index_lock:
        _index.clear()


def _files(kind: str) -> dict[str, tuple[Path, str]]:
    """file name -> (path, the name ComfyUI lists it under). Models may sit in subfolders."""
    with _index_lock:
        cached = _index.get(kind)
        if cached and time.monotonic() - cached[0] < INDEX_SECONDS:
            return cached[1]
    found: dict[str, tuple[Path, str]] = {}
    for folder in model_folders(kind):
        for directory, _, names in os.walk(folder, followlinks=True):
            for name in names:
                if name.lower().endswith(MODEL_SUFFIXES):
                    path = Path(directory) / name
                    found.setdefault(name, (path, os.path.relpath(path, folder)))
    with _index_lock:
        _index[kind] = (time.monotonic(), found)
    return found


def find(kind: str, name: str) -> Path | None:
    entry = _files(kind).get(name)
    return entry[0] if entry else None


def localise(graph: dict) -> dict:
    """The graph with each model named the way this ComfyUI lists it (someone's loras/h3/x.safetensors
    is not "x.safetensors"). Names that are not found stay, so ComfyUI reports them."""
    out = {}
    for key, node in graph.items():
        inputs = dict(node.get("inputs", {}))
        for field, value in inputs.items():
            if not (isinstance(value, str) and value.lower().endswith(MODEL_SUFFIXES)):
                continue
            name = re.split(r"[\\/]", value)[-1]
            for kind in MODEL_KINDS:
                entry = _files(kind).get(name)
                if entry:
                    inputs[field] = entry[1]
                    break
        out[key] = {**node, "inputs": inputs}
    return out


def write_paths_file() -> Path:
    """extra_model_paths for the ComfyUI process SpriteTake Studio starts: the user's extra model folders
    and SpriteTake Studio's own nodes, so nothing is ever copied into their install."""
    config: dict[str, dict] = {"sprite_studio_nodes": {"base_path": str(ROOT), "custom_nodes": "comfy_nodes/"}}
    for n, value in enumerate(settings.load()["model_roots"]):
        config[f"sprite_studio_models_{n}"] = {"base_path": value} | {
            kind: "\n".join(f"{name}/" for name in (kind, *(old for old, new in LEGACY.items() if new == kind)))
            for kind in MODEL_KINDS}
    PATHS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PATHS_FILE.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return PATHS_FILE


def has_package(install: Install, name: str) -> bool:
    """Whether ComfyUI's Python has a package, judged from its site-packages folder."""
    base = install.python.parent.parent if install.python.parent.name in {"Scripts", "bin"} else install.python.parent
    return any((site / name).is_dir() for site in (base / "Lib" / "site-packages", *base.glob("lib/python*/site-packages")))


def has_option(install: Install, name: str) -> bool:
    """Whether this ComfyUI knows a start-up option. It refuses to start with one it does not know."""
    try:
        return f'"{name}"' in (install.root / "comfy" / "cli_args.py").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
