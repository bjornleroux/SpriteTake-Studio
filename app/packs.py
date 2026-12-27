"""Model packs: which model files a renderer needs, what it can do and how to drive it.

SpriteTake Studio ships no models. A pack is a folder with a pack.json: the files (link, size, checksum,
licence), and one entry per mode. Built-in packs live in packs/, the user's own in data/packs/.

  engine "minimax_h3"       graphs built in Python (minimax_workflow.py)
  engine "qwen_image_edit"  optional reference preparation (quality.py)
  engine "workflow"         a ComfyUI workflow in API format, one graph file per mode, with `inputs` saying
                            which node field takes the image, prompt, seed... Most ready-made models and
                            every workflow the user adds work this way.

Modes: reference, first_frame, first_last, guided (motion clip), pose_control (H3 only).

A pack may list `versions`: the same model compressed further, for cards with less memory. The one the
user picked takes the place of the standard files everywhere: Pack.with_version()."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from . import comfy_install, settings
from .subjects import words

ROOT = Path(__file__).resolve().parents[1]
BUILTIN_DIR = ROOT / "packs"
USER_DIR = ROOT / "data" / "packs"
H3 = "minimax_h3"
QWEN = "qwen_image_edit"
# Weights only: pickle formats (.ckpt, .pt, .pth, .bin) can run code when they load.
SAFE_NAME = re.compile(r'[^\\/:*?"<>|\x00-\x1f.][^\\/:*?"<>|\x00-\x1f]*\.(safetensors|sft|gguf)', re.I)
REQUIRED = {"reference": ("image", "prompt"), "first_frame": ("image", "prompt"),
            "first_last": ("image", "last_image", "prompt"), "guided": ("image", "motion_video", "prompt")}
ROLES = ("image", "last_image", "motion_video", "prompt", "seed", "frames", "width", "height")
_lock = threading.Lock()


class PackError(ValueError):
    pass


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Licence(_Model):
    name: str
    url: str = ""
    summary: str = ""
    commercial: Literal["yes", "conditions", "no", "unknown"] = "unknown"

    @field_validator("url")
    @classmethod
    def web_link(cls, value):
        if value and not value.startswith("https://"):
            raise ValueError("Licence links must start with https://.")
        return value


class PackFile(_Model):
    key: str = Field(pattern=r"^[a-z0-9_]{1,80}$")
    name: str
    folder: str
    url: str | None = None
    size: int | None = Field(default=None, gt=0)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    licence: str | None = None
    alternatives: list[str] = []  # other versions of the same file; one of these the user already has does as well
    _stands_for: str | None = None  # the standard file's name, which the graphs use, when this is a picked version of it

    @field_validator("name", "alternatives")
    @classmethod
    def plain_name(cls, value):
        for name in [value] if isinstance(value, str) else value:
            if not SAFE_NAME.fullmatch(name):
                raise ValueError(f"{name!r} is not a plain .safetensors, .sft or .gguf file name.")
        return value

    @field_validator("folder")
    @classmethod
    def known_folder(cls, value):
        if value not in comfy_install.MODEL_KINDS:
            raise ValueError(f"{value!r} is not a ComfyUI models folder.")
        return value

    @field_validator("url")
    @classmethod
    def https_only(cls, value):
        if value is not None and not value.startswith("https://"):
            raise ValueError("Model links must start with https://.")
        return value

    def locate(self) -> Path | None:
        """The file on this computer, or a version of it that works the same."""
        return next(filter(None, (comfy_install.find(self.folder, name) for name in (self.name, *self.alternatives))), None)


class Mode(_Model):
    label: str
    files: list[str] = []
    graph: str | None = Field(default=None, pattern=r"^[a-z0-9_-]{1,60}\.json$")
    inputs: dict[str, list[tuple[str, str]]] = {}  # role -> the (node, field) pairs that take it


class Render(_Model):
    size: int = Field(default=768, ge=256, le=2048, multiple_of=8)
    fps: float = Field(default=24, gt=0, le=120)
    lengths: list[int] = Field(default=[81], min_length=1, max_length=12)

    @field_validator("lengths")
    @classmethod
    def sensible(cls, value):
        if any(n < 5 or n > 2000 for n in value):
            raise ValueError("Video lengths must be between 5 and 2000 frames.")
        return sorted(set(value))


class VersionFile(_Model):
    name: str
    url: str
    size: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    licence: str | None = None  # None: the same as the standard file's


class Version(_Model):
    """The same model in other files. Only what differs from the standard files is listed."""
    id: str = Field(pattern=r"^[a-z0-9_-]{1,40}$")
    label: str = Field(min_length=1, max_length=60)
    note: str = Field(default="", max_length=300)
    memory_gb: int = Field(gt=0)  # suggested for graphics cards from this size
    minimum_gb: int | None = Field(default=None, gt=0)  # the smallest graphics card it was seen to work on
    files: dict[str, VersionFile] = Field(min_length=1)  # a file key of the pack -> what to load instead


class Pack(_Model):
    format: Literal[1]
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,59}$")
    name: str = Field(min_length=1, max_length=80)
    engine: Literal["minimax_h3", "qwen_image_edit", "workflow"]
    maker: str = Field(default="", max_length=60)
    summary: str = ""
    memory_gb: int | None = Field(default=None, gt=0)  # graphics memory it runs comfortably in
    minimum_gb: int | None = Field(default=None, gt=0)  # the smallest graphics card it was seen to work on
    comfyui_min: str | None = None
    render: Render = Render()
    prompt_style: Literal["h3", "plain"] = "plain"
    licences: dict[str, Licence] = {}
    files: list[PackFile] = []
    version_label: str = Field(default="Standard", max_length=60)
    version_note: str = Field(default="", max_length=300)
    versions: list[Version] = []
    modes: dict[Literal["reference", "first_frame", "first_last", "guided", "pose_control", "prepare"], Mode]
    _folder: Path | None = None
    _version: str = ""  # the picked version, "" for the standard files

    @model_validator(mode="after")
    def consistent(self):
        keys = [f.key for f in self.files]
        if len(set(keys)) != len(keys):
            raise ValueError("Two files share a key.")
        for file in self.files:
            if file.licence and file.licence not in self.licences:
                raise ValueError(f"{file.name} names a licence that is not listed.")
        if len({v.id for v in self.versions}) != len(self.versions):
            raise ValueError("Two versions share an id.")
        for version in self.versions:
            if unknown := set(version.files) - set(keys):
                raise ValueError(f"Version {version.id} replaces files that are not listed: {', '.join(sorted(unknown))}.")
            for key in version.files:
                self._replacement(version, self.file(key))  # its name, link and licence are checked like any other file's
        for name, mode in self.modes.items():
            if unknown := set(mode.files) - set(keys):
                raise ValueError(f"Mode {name} needs files that are not listed: {', '.join(sorted(unknown))}.")
            if self.engine == "workflow":
                if name not in REQUIRED or not mode.graph:
                    raise ValueError(f"A workflow pack cannot offer the mode {name}.")
                if unset := [role for role in REQUIRED[name] if not mode.inputs.get(role)]:
                    raise ValueError(f"Choose which node takes the {', '.join(unset).replace('_', ' ')}.")
                if odd := set(mode.inputs) - set(ROLES):
                    raise ValueError(f"Unknown inputs: {', '.join(sorted(odd))}.")
        return self

    @property
    def video(self) -> bool:
        return self.engine != QWEN

    @property
    def builtin(self) -> bool:
        return self._folder is not None and self._folder.parent == BUILTIN_DIR

    def file(self, key: str) -> PackFile:
        return next(f for f in self.files if f.key == key)

    def _replacement(self, version: Version, file: PackFile) -> PackFile:
        own = version.files[file.key]
        if own.licence and own.licence not in self.licences:
            raise ValueError(f"{own.name} names a licence that is not listed.")
        made = PackFile(key=file.key, folder=file.folder, **own.model_dump() | {"licence": own.licence or file.licence})
        made._stands_for = file.name
        return made

    def with_version(self, chosen: str | None) -> Pack:
        """This pack with the files of one of its versions. An unknown version, such as one that was dropped, is the standard."""
        version = next((v for v in self.versions if v.id == chosen), None)
        if version is None:
            return self
        pack = self.model_copy(update={"memory_gb": version.memory_gb, "minimum_gb": version.minimum_gb,
                                       "files": [self._replacement(version, f) if f.key in version.files else f for f in self.files]})
        pack._version = version.id
        return pack

    def missing(self, mode: str) -> list[PackFile]:
        return [f for f in map(self.file, self.modes[mode].files) if f.locate() is None]

    def offers(self, conditioning: str, ending: str = "loop") -> str | None:
        """The mode that serves a conditioning choice, or None. A clip that must end where it starts uses
        the first + last frame workflow when there is one, with the same image at both ends."""
        if conditioning == "first_frame" and "first_last" in self.modes and ending in {"loop", "return"}:
            return "first_last"
        return conditioning if conditioning in self.modes else None

    def length(self, frames: int) -> int:
        """The pack's closest length. Presets and agents ask in H3's 24 fps frames; those are matched by duration."""
        if frames in self.render.lengths:
            return frames
        wanted = frames / 24 * self.render.fps
        return min(self.render.lengths, key=lambda n: (abs(n - wanted), n))

    def names_grey(self, mode: str) -> bool:
        """Whether the workflow's own text already says the backdrop is grey, so that no other colour can be asked for."""
        spec = self.modes.get(mode)
        return bool(spec and spec.graph) and "808080" in (self._folder / spec.graph).read_text(encoding="utf-8")

    def graph(self, mode: str, values: dict, filename_prefix: str) -> dict:
        """The pack's workflow with this render's image, prompt, seed and sizes filled in. values["words"]: subjects.words()."""
        spec = self.modes[mode]
        graph = json.loads((self._folder / spec.graph).read_text(encoding="utf-8"))
        instead = {f._stands_for or f.name: (f.locate() or Path(f.name)).name for f in map(self.file, spec.files)}
        said = {f"{{{key}}}": word for key, word in (values.get("words") or words("character")).items()}
        for node in graph.values():
            for key, value in node["inputs"].items():
                if isinstance(value, str):
                    value = instead.get(value, value)
                    for blank, word in said.items():  # what the picture shows, in a text of the pack's own
                        value = value.replace(blank, word)
                    node["inputs"][key] = value
        for role, targets in spec.inputs.items():
            if role not in values:
                continue
            for node, field in targets:
                if node not in graph:
                    raise PackError(f"{self.name}: the workflow has no node {node} any more.")
                graph[node]["inputs"][field] = values[role]
        for node in graph.values():  # a name of its own per render, so ComfyUI cannot answer with an earlier video
            if node["class_type"] in _SAVES and "filename_prefix" in node["inputs"]:
                node["inputs"]["filename_prefix"] = filename_prefix
        return graph


def _read(folder: Path) -> Pack:
    pack = Pack.model_validate_json((folder / "pack.json").read_text(encoding="utf-8"))
    if pack.id != folder.name:
        raise PackError(f"The pack in {folder.name} calls itself {pack.id}.")
    if folder.parent != BUILTIN_DIR and pack.engine != "workflow":
        raise PackError("Added packs must use the workflow engine.")
    pack._folder = folder
    return pack


_cache: dict[Path, tuple[int, Pack]] = {}


def all_packs() -> tuple[list[Pack], list[dict]]:
    """Every readable pack, built-in first, and a note for each one that is not."""
    packs, problems, picked = [], [], _picked()
    for base in (BUILTIN_DIR, USER_DIR):
        for path in sorted(base.glob("*/pack.json")) if base.is_dir() else []:
            try:
                stamp = path.stat().st_mtime_ns
                if _cache.get(path, (None,))[0] != stamp:
                    _cache[path] = (stamp, _read(path.parent))
                pack = _cache[path][1]
                if any(p.id == pack.id for p in packs):
                    raise PackError("Another pack already uses this name.")
                packs.append(pack.with_version(picked.get(pack.id)))
            except (OSError, ValueError) as exc:
                problems.append({"pack": path.parent.name, "problem": _plain(exc)})
    return packs, problems


def _picked() -> dict[str, str]:
    """pack id -> the version the user picked."""
    stored = settings.load()["versions"]
    return stored if isinstance(stored, dict) else {}


def loaded_name(name: str) -> str:
    """The file to load for one of MiniMax H3's standard files: its graphs are built in Python, not by Pack.graph()."""
    file = next((f for f in get(H3).files if f._stands_for == name), None)
    return file.name if file else name


def _plain(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(str(e["msg"]).removeprefix("Value error, ") for e in exc.errors()[:3])
    return str(exc)


def get(pack_id: str) -> Pack:
    for pack in all_packs()[0]:
        if pack.id == pack_id:
            return pack
    raise PackError(f"There is no model pack called {pack_id}.")


def active() -> Pack:
    """The video pack in use; MiniMax H3 when the chosen one was removed."""
    try:
        pack = get(settings.load()["pack"])
        if pack.video:
            return pack
    except PackError:
        pass
    return get(H3)


def label(pack_id: str) -> str | None:
    return next((p.name for p in all_packs()[0] if p.id == pack_id), None)


def describe(pack: Pack) -> dict:
    """A pack for the Models screen: every file's state, and what each mode still needs."""
    files = []
    for file in pack.files:
        path = file.locate()
        size = path.stat().st_size if path else None
        files.append({"key": file.key, "name": file.name, "folder": file.folder, "url": file.url, "size": file.size,
                      "licence": file.licence, "present": path is not None, "path": str(path) if path else None,
                      "found_as": path.name if path and path.name != file.name else None,  # another version of it
                      "different_size": bool(path and path.name == file.name and file.size and size != file.size)})
    state = {f["key"]: f for f in files}
    modes = {}
    for name, mode in pack.modes.items():
        needed = [state[key] for key in mode.files if not state[key]["present"]]
        modes[name] = {"label": mode.label, "files": mode.files, "ready": not needed, "missing": [f["key"] for f in needed],
                       "missing_bytes": sum(f["size"] or 0 for f in needed)}
    versions = []
    for version in [None, *pack.versions] if pack.versions else []:
        # The standard files come from the pack as it was read: `pack` may already hold a version's.
        same = _cache[pack._folder / "pack.json"][1].with_version(version.id if version else None)
        there = {f.key: f.locate() is not None for f in same.files}
        versions.append({"id": same._version, "label": version.label if version else pack.version_label,
                         "note": version.note if version else pack.version_note, "memory_gb": same.memory_gb, "minimum_gb": same.minimum_gb,
                         "ready": any(all(there[key] for key in mode.files) for mode in same.modes.values()),
                         "complete": all(there.values()),
                         "missing_bytes": min(sum(f.size or 0 for f in map(same.file, mode.files) if not there[f.key]) for mode in same.modes.values())})
    install = comfy_install.current()
    old = bool(install and pack.comfyui_min and install.version
               and comfy_install.version_tuple(install.version) < comfy_install.version_tuple(pack.comfyui_min))
    return {"id": pack.id, "name": pack.name, "maker": pack.maker, "summary": pack.summary,
            "memory_gb": pack.memory_gb, "minimum_gb": pack.minimum_gb, "builtin": pack.builtin,
            "video": pack.video, "engine": pack.engine, "render": pack.render.model_dump(), "comfyui_min": pack.comfyui_min,
            "comfyui_too_old": old, "licences": {k: v.model_dump() for k, v in pack.licences.items()},
            "files": files, "modes": modes, "version": pack._version, "versions": versions}


class ModelPaths(dict):
    """Built-in packs' file keys -> where the file is, or where it would be. Looked up on each use,
    so a finished download or a changed ComfyUI folder counts at once."""

    def __init__(self):
        self._packs = {f.key: pack for pack in (_read(BUILTIN_DIR / name) for name in (H3, QWEN)) for f in pack.files}
        super().__init__(dict.fromkeys(self._packs))

    def __getitem__(self, key):
        override = super().__getitem__(key)
        if override is not None:
            return override
        pack = self._packs[key]
        file = pack.with_version(_picked().get(pack.id)).file(key)
        root = comfy_install.download_root() or Path("models")
        return comfy_install.find(file.folder, file.name) or root / file.folder / file.name

    def items(self):
        return [(key, self[key]) for key in self]

    def values(self):
        return [self[key] for key in self]


# ----------------------------------------------------- the user's own workflow

_IMAGE = {"LoadImage": "image", "LoadImageOutput": "image"}
_VIDEO = {"LoadVideo": "file", "VHS_LoadVideo": "video", "VHS_LoadVideoFFmpeg": "video"}
_SAVES = ("SaveVideo", "VHS_VideoCombine", "SaveWEBM")
_FOLDER_BY_FIELD = {"unet_name": "diffusion_models", "vae_name": "vae", "lora_name": "loras", "ckpt_name": "checkpoints",
                    "control_net_name": "controlnet", "style_model_name": "style_models", "audio_encoder_name": "audio_encoders"}
_FOLDER_BY_NODE = {"CLIPVisionLoader": "clip_vision", "ModelPatchLoader": "model_patches", "UpscaleModelLoader": "upscale_models",
                   "LatentUpscaleModelLoader": "latent_upscale_models"}


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def inspect_workflow(graph) -> dict:
    """What a workflow exported from ComfyUI offers: candidate nodes for each input, a first guess at
    which to use, its size, rate and lengths, and the model files it loads."""
    if isinstance(graph, dict) and isinstance(graph.get("nodes"), list):
        raise PackError("This is a normal ComfyUI save. In ComfyUI, open Workflow and choose Export (API), then add that file.")
    if not isinstance(graph, dict) or not graph or len(graph) > 2000 or not all(
            isinstance(n, dict) and isinstance(n.get("class_type"), str) and isinstance(n.get("inputs"), dict) for n in graph.values()):
        raise PackError("This file is not a ComfyUI workflow in API format.")
    found: dict[str, list[dict]] = {role: [] for role in ("image", "motion_video", "prompt", "seed", "frames", "width", "height")}
    fps, sizes, saves = None, [], 0
    negative = _upstream(graph, "negative")

    def add(role, node, field, value, first=False):
        title = str((graph[node].get("_meta") or {}).get("title") or graph[node]["class_type"])
        entry = {"node": node, "field": field, "label": f"{title} ({node})", "value": str(value)[:90]}
        found[role].insert(0, entry) if first else found[role].append(entry)

    for node, spec in graph.items():
        kind, inputs = spec["class_type"], spec["inputs"]
        title = str((spec.get("_meta") or {}).get("title") or "").lower()
        saves += kind in _SAVES
        if kind in _IMAGE and isinstance(inputs.get(_IMAGE[kind]), str):
            add("image", node, _IMAGE[kind], inputs[_IMAGE[kind]])
        if kind in _VIDEO and isinstance(inputs.get(_VIDEO[kind]), str):
            add("motion_video", node, _VIDEO[kind], inputs[_VIDEO[kind]])
        for field, value in inputs.items():
            named = title if field == "value" else field.lower()  # primitive nodes are known by their title
            if isinstance(value, str) and (field in {"text", "prompt", "positive_prompt"} or (field == "value" and "prompt" in title)):
                if "negative" not in title and node not in negative:
                    add("prompt", node, field, value)
            elif _number(value):
                if field in {"seed", "noise_seed"} or (field == "value" and "seed" in title):
                    add("seed", node, field, value)
                elif named in {"length", "num_frames", "video_frames", "frames", "video length", "frame count"}:
                    add("frames", node, field, value)
                elif named in {"width", "height"}:
                    add(named, node, field, value)
                    sizes.append(int(value))
                elif named in {"fps", "frame_rate", "frame rate"} and fps is None:
                    fps = float(value)
    if not saves:
        raise PackError("This workflow does not save a video. End it with ComfyUI's Save Video node and export it again.")
    if not found["image"]:
        raise PackError("This workflow has no Load Image node, so your character cannot be passed to it.")
    if not found["prompt"]:
        raise PackError("This workflow has no text prompt to fill in.")
    files = _workflow_files(graph)
    lengths = [int(float(c["value"])) for c in found["frames"][:1]] or [81]
    size = min(max((min(sizes) if sizes else 640) // 8 * 8, 256), 2048)
    return {"inputs": found, "render": {"size": size, "fps": fps or 16.0, "lengths": lengths}, "files": files,
            "nodes": sorted({n["class_type"] for n in graph.values()})}


def _upstream(graph: dict, field: str) -> set[str]:
    """Every node that feeds an input called `field` and nothing called "positive"."""
    def walk(name):
        seen, todo = set(), [v[0] for n in graph.values() for k, v in n["inputs"].items() if k == name and isinstance(v, list) and v]
        while todo:
            node = str(todo.pop())
            if node in seen or node not in graph:
                continue
            seen.add(node)
            todo += [v[0] for k, v in graph[node]["inputs"].items() if isinstance(v, list) and v and k not in {"positive", "negative"}]
        return seen
    return walk(field) - walk("positive")


def _workflow_files(graph: dict) -> list[dict]:
    links, out = template_links(), {}
    for spec in graph.values():
        for field, value in spec["inputs"].items():
            if not (isinstance(value, str) and value.lower().endswith(comfy_install.MODEL_SUFFIXES)):
                continue
            name = re.split(r"[\\/]", value)[-1]
            known = links.get(name, {})
            folder = (_FOLDER_BY_NODE.get(spec["class_type"]) or _FOLDER_BY_FIELD.get(field) or known.get("directory")
                      or ("text_encoders" if field.startswith("clip_name") else "diffusion_models"))
            if folder not in comfy_install.MODEL_KINDS or not SAFE_NAME.fullmatch(name):
                continue  # still used from the user's folders; just not something to download
            out[name] = {"name": name, "folder": folder, "url": known.get("url"),
                         "present": comfy_install.find(folder, name) is not None}
    return list(out.values())


_links: tuple[Path, dict] | None = None


def template_links() -> dict[str, dict]:
    """file name -> {url, directory} from the workflow templates that come with the user's ComfyUI."""
    global _links
    install = comfy_install.current()
    if install is None:
        return {}
    with _lock:
        if _links and _links[0] == install.root:
            return _links[1]
        base = install.python.parent.parent if install.python.parent.name in {"Scripts", "bin"} else install.python.parent
        sites = [base / "Lib" / "site-packages", *base.glob("lib/python*/site-packages")]
        links: dict[str, dict] = {}

        def walk(value):
            if isinstance(value, dict):
                url, name = value.get("url"), value.get("name")
                if isinstance(url, str) and isinstance(name, str) and value.get("directory") and url.startswith("https://"):
                    links.setdefault(name, {"url": url.split("?")[0].replace("/blob/", "/resolve/"), "directory": str(value["directory"])})
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)

        for site in sites:
            for path in site.glob("comfyui_workflow_templates*/templates/*.json"):
                try:
                    text = path.read_text(encoding="utf-8")
                    if '"directory"' in text:
                        walk(json.loads(text))
                except (OSError, ValueError):
                    continue
        _links = (install.root, links)
        return links


def add_workflow(name: str, mode: str, graph: dict, inputs: dict[str, list[tuple[str, str]]], render: dict) -> Pack:
    """Save the user's workflow as a pack in data/packs. Model links come from ComfyUI's templates."""
    offered = inspect_workflow(graph)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:50] or "workflow"
    taken = {p.id for p in all_packs()[0]} | ({p.name for p in USER_DIR.iterdir()} if USER_DIR.is_dir() else set())
    pack_id = next(i for i in (slug if n == 1 else f"{slug}-{n}" for n in range(1, 1000)) if i not in taken and len(i) > 1)
    for role, targets in inputs.items():
        for node, field in targets:
            if node not in graph or field not in graph[node]["inputs"]:
                raise PackError(f"The workflow has no field {field} on node {node} for the {role.replace('_', ' ')}.")
    files = [{"key": f"file_{n}", "name": f["name"], "folder": f["folder"], "url": f["url"]} for n, f in enumerate(offered["files"])]
    labels = {"reference": "Reference image", "first_frame": "First frame", "first_last": "First and last frame", "guided": "Follow a motion clip"}
    try:
        pack = Pack.model_validate({
            "format": 1, "id": pack_id, "name": name.strip(), "engine": "workflow", "render": render,
            "summary": "Your own ComfyUI workflow.", "files": files,
            "modes": {mode: {"label": labels.get(mode, mode), "files": [f["key"] for f in files], "graph": "workflow.json", "inputs": inputs}}})
    except ValidationError as exc:
        raise PackError(_plain(exc)) from exc
    folder = USER_DIR / pack_id
    folder.mkdir(parents=True)
    (folder / "workflow.json").write_text(json.dumps(copy.deepcopy(graph), indent=1), encoding="utf-8")
    temporary = folder / "pack.tmp"
    temporary.write_text(pack.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
    os.replace(temporary, folder / "pack.json")
    return get(pack_id)


def remove(pack_id: str) -> None:
    """Forget a pack the user added. Its model files stay where they are."""
    pack = get(pack_id)
    if pack.builtin:
        raise PackError("Built-in packs cannot be removed.")
    shutil.rmtree(pack._folder)
    if settings.load()["pack"] == pack_id:
        settings.save(pack=H3)
