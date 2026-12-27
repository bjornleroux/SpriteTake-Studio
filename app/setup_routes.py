"""The Models screen: connect ComfyUI, choose a model pack, download what it needs."""
from __future__ import annotations

import json
import re
import shutil
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from . import comfy_install, comfy_runtime, downloads, file_dialog, packs, settings


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ComfyRequest(Request):
    folder: str = Field(max_length=1000)
    python: str | None = Field(default=None, max_length=1000)


class PathRequest(Request):
    kind: Literal["folder", "file"]
    title: str = Field(default="Choose a folder", max_length=100)
    start: str | None = Field(default=None, max_length=1000)


class RootRequest(Request):
    folder: str = Field(max_length=1000)


class PackRequest(Request):
    pack: str = Field(max_length=60)


class VersionRequest(Request):
    pack: str = Field(max_length=60)
    version: str = Field(max_length=40)  # "" for the standard files


class DownloadRequest(Request):
    pack: str = Field(max_length=60)
    modes: list[str] = Field(min_length=1, max_length=10)
    folder: str = Field(max_length=1000)
    accept_licences: bool = False


class InspectRequest(Request):
    graph: dict


class WorkflowRequest(Request):
    name: str = Field(min_length=1, max_length=80)
    mode: Literal["reference", "first_frame", "first_last", "guided"]
    graph: dict
    inputs: dict[str, list[tuple[str, str]]]
    size: int = Field(ge=256, le=2048)
    fps: float = Field(gt=0, le=120)
    lengths: list[int] = Field(min_length=1, max_length=12)


def required_nodes(pack: packs.Pack) -> set[str]:
    """Every ComfyUI node type a pack's graphs use."""
    if pack.engine == "workflow":
        graphs = [json.loads((pack._folder / mode.graph).read_text(encoding="utf-8")) for mode in pack.modes.values()]
    elif pack.engine == packs.QWEN:
        from .quality import build_qwen_pose_workflow
        graphs = [build_qwen_pose_workflow("a.png", "p", 1)]
    else:
        from .minimax_workflow import (build_h3_anchored_workflow, build_h3_control_workflow, build_h3_first_frame_workflow,
                                       build_h3_reference_workflow)
        graphs = [build_h3_reference_workflow("a.png", "p", 1, driving_video_name="v.mp4"),
                  build_h3_first_frame_workflow("a.png", "p", 1, last_image_name="b.png"),
                  build_h3_control_workflow("a.png", "p", 1, "v.mp4"),
                  build_h3_anchored_workflow("p", 1, 124, "a.mp4", 22, "b.mp4", 5)]
    return {node["class_type"] for graph in graphs for node in graph.values()}


def install_setup_routes(app, generation_lock) -> None:
    def idle() -> None:
        if generation_lock.locked():
            raise HTTPException(409, "Wait for the current render to finish first.")

    def overview() -> dict:
        install = comfy_install.current()
        chosen = settings.load()
        listed, problems = packs.all_packs()
        roots = []
        for folder in comfy_install.model_roots():
            exists = folder.is_dir()
            roots.append({"folder": str(folder), "exists": exists, "own": bool(install and folder == install.root / "models"),
                          "free_bytes": shutil.disk_usage(folder).free if exists else None})
        target = comfy_install.download_root()
        return {
            "comfy": {"ready": install is not None, "root": str(install.root) if install else chosen["comfy_root"],
                      "python": str(install.python) if install else chosen["comfy_python"],
                      "version": install.version if install else None, "running": comfy_runtime.port_open(),
                      "moved": bool(chosen["comfy_root"] and install is None)},
            "model_roots": roots, "download_root": str(target) if target else None,
            "gpu_gb": comfy_install.gpu_gb(), "active_pack": packs.active().id, "packs": [packs.describe(p) for p in listed], "pack_problems": problems,
            "licences_accepted": chosen["licences"], "downloads": downloads.snapshot(),
        }

    @app.post("/api/choose-path")
    def choose_path(request: PathRequest):
        """Open this computer's folder or file dialog. The answer comes when the user has chosen."""
        try:
            return {"path": file_dialog.choose(request.kind, request.title, request.start, getattr(app.state, "choose_path", None))}
        except file_dialog.Busy as exc:
            raise HTTPException(409, "A window for choosing a folder or file is open already. It may be behind this one.") from exc
        except file_dialog.Unavailable as exc:
            raise HTTPException(501, "This computer cannot show a window for choosing. Type or paste the full path instead.") from exc

    @app.get("/api/setup")
    def setup_overview():
        return overview()

    @app.get("/api/setup/suggestions")
    def setup_suggestions():
        return {"installs": comfy_install.suggestions(), "gpu": comfy_install.gpu()}

    @app.post("/api/setup/comfy")
    def setup_comfy(request: ComfyRequest):
        idle()
        if downloads.busy():
            raise HTTPException(409, "Wait for the download to finish or cancel it first.")
        try:
            install = comfy_install.resolve(request.folder, request.python)
        except comfy_install.InstallError as exc:
            raise HTTPException(422, str(exc)) from exc
        changes = {"comfy_root": str(install.root), "comfy_python": str(install.python) if request.python else None}
        if settings.load()["comfy_root"] != str(install.root):
            # Comfy Desktop keeps models in shared folders and saves new ones to the first of them.
            shared = comfy_install.desktop_model_roots(install.root)
            changes |= {"model_roots": shared, "download_root": shared[0] if shared else None}
        settings.save(**changes)
        comfy_runtime.stop()
        comfy_install.forget_index()
        return overview()

    @app.post("/api/setup/model-folders")
    def add_model_folder(request: RootRequest):
        idle()
        folder = Path(request.folder.strip().strip('"')).expanduser()
        if request.folder.strip().startswith(("\\\\", "//")) or not folder.is_absolute() or not folder.is_dir():
            raise HTTPException(422, "Enter the full path of a folder on this computer.")
        if folder.resolve() == Path(folder.anchor) or not any((folder / kind).is_dir() for kind in (*comfy_install.MODEL_KINDS, *comfy_install.LEGACY)):
            raise HTTPException(422, "This is not a models folder. Choose one that has folders such as diffusion_models, vae or loras in it.")
        roots = settings.load()["model_roots"]
        if folder not in comfy_install.model_roots():
            settings.save(model_roots=[*roots, str(folder)])
            comfy_runtime.stop()  # it reads the folders when it starts
            comfy_install.forget_index()
        return overview()

    @app.post("/api/setup/model-folders/remove")
    def forget_model_folder(request: RootRequest):
        """Stop looking in a folder. The folder and its files are not touched."""
        idle()
        settings.save(model_roots=[r for r in settings.load()["model_roots"] if r != request.folder])
        comfy_runtime.stop()
        comfy_install.forget_index()
        return overview()

    @app.post("/api/setup/pack")
    def choose_pack(request: PackRequest):
        idle()
        try:
            pack = packs.get(request.pack)
        except packs.PackError as exc:
            raise HTTPException(404, str(exc)) from exc
        if not pack.video:
            raise HTTPException(422, f"{pack.name} prepares images; it does not make videos.")
        settings.save(pack=pack.id)
        return overview()

    @app.post("/api/setup/version")
    def choose_version(request: VersionRequest):
        """Use another version of a model: the same model in smaller or larger files."""
        idle()
        if downloads.busy():
            raise HTTPException(409, "Wait for the download to finish or cancel it first.")
        try:
            pack = packs.get(request.pack)
        except packs.PackError as exc:
            raise HTTPException(404, str(exc)) from exc
        if request.version and request.version not in {v.id for v in pack.versions}:
            raise HTTPException(422, f"{pack.name} has no version called {request.version}.")
        others = {key: value for key, value in settings.load()["versions"].items() if key != pack.id}
        settings.save(versions=others | ({pack.id: request.version} if request.version else {}))
        return overview()

    @app.post("/api/setup/download")
    def download(request: DownloadRequest):
        try:
            pack = packs.get(request.pack)
        except packs.PackError as exc:
            raise HTTPException(404, str(exc)) from exc
        if unknown := set(request.modes) - set(pack.modes):
            raise HTTPException(422, "Unknown features: " + ", ".join(sorted(unknown)))
        root = Path(request.folder)
        if root not in comfy_install.model_roots():
            raise HTTPException(422, "Choose one of your ComfyUI models folders.")
        files = {f.key: f for mode in request.modes for f in pack.missing(mode)}
        if not files:
            return overview()
        if not request.accept_licences:
            raise HTTPException(422, "Confirm that you have read the licences first.")
        named = sorted({f.licence for f in files.values() if f.licence})
        settings.save(download_root=str(root), licences=settings.load()["licences"] | {
            pack.id: {"licences": [pack.licences[key].name for key in named], "date": date.today().isoformat()}})
        try:
            downloads.start(list(files.values()), root)
        except downloads.DownloadError as exc:
            raise HTTPException(422, str(exc)) from exc
        return overview()

    @app.get("/api/setup/downloads")
    def download_progress():
        return downloads.snapshot()

    @app.post("/api/setup/download/cancel")
    def cancel_download():
        return downloads.cancel()

    @app.post("/api/setup/test")
    async def test_connection():
        """Start ComfyUI and check that it has every node the active pack uses."""
        idle()
        pack = packs.active()

        def check():
            comfy_runtime.ensure_running()
            stats = comfy_runtime.get_json("/system_stats")
            nodes = comfy_runtime.object_info()
            device = (stats.get("devices") or [{}])[0]
            return {"version": (stats.get("system") or {}).get("comfyui_version"), "device": re.sub(r"^\w+:\d+ | : .*$", "", device.get("name") or ""),
                    "vram_bytes": device.get("vram_total"), "pack": pack.name,
                    "missing_nodes": sorted(required_nodes(pack) - set(nodes))}
        try:
            return await run_in_threadpool(check)
        except (comfy_runtime.ComfyRuntimeError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/setup/workflow/inspect")
    def inspect(request: InspectRequest):
        try:
            return packs.inspect_workflow(request.graph)
        except packs.PackError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/setup/workflow")
    def add_workflow(request: WorkflowRequest):
        try:
            pack = packs.add_workflow(request.name, request.mode, request.graph, request.inputs,
                                      {"size": request.size, "fps": request.fps, "lengths": request.lengths})
        except packs.PackError as exc:
            raise HTTPException(422, str(exc)) from exc
        return overview() | {"added": pack.id}

    @app.delete("/api/setup/pack/{pack_id}")
    def remove_pack(pack_id: str):
        idle()
        try:
            packs.remove(pack_id)
        except packs.PackError as exc:
            raise HTTPException(422, str(exc)) from exc
        return overview()
