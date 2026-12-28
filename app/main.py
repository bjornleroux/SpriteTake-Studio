from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import socket
import threading
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image, ImageColor

from .activity import begin as begin_activity
from .activity import cancelled as cancelled_activity
from .activity import complete as complete_activity
from .activity import fail as fail_activity
from .activity import snapshot as activity_snapshot
from .activity import update as update_activity
from .pipeline import (
    BLACK_KEY,
    NATIVE_FRAME_BUDGET,
    MAX_NATIVE_FRAMES,
    add_generated_frames,
    job_frame_state,
    load_curation,
    process_video,
    rebuild_exports,
    reset_curation,
    save_curation,
)
from .comfy_client import (
    download_generated_image,
    download_generated_video,
    free_memory,
    queue_prompt,
    upload_image,
    wait_for_prompt,
)
from .comfy_runtime import PORT as COMFY_BACKEND_PORT
from .comfy_runtime import ensure_running as ensure_comfy_running
from .comfy_runtime import port_open as comfy_backend_port_open
from .comfy_runtime import stop as stop_comfy_backend
from . import comfy_install, file_dialog, job_list, packs, subjects, unfinished
from .comfy_runtime import NOT_SET_UP
from .guard import LocalOnly
from .minimax_workflow import (
    H3_SAMPLER_SETTINGS,
    build_h3_control_workflow,
    build_h3_first_frame_workflow,
    build_h3_reference_workflow, build_h3_anchored_workflow)
from .motion_source import generate_motion_guide, kimodo_available, kimodo_recipe, motion_source_record, motion_timeline
from . import updates
from .presets import create_custom_preset, delete_custom_preset, list_presets, update_custom_preset
from .quality import (QWEN_MODELS, build_qwen_pose_workflow, normalize_reference, orientation_from_preset,
                      prepare_h3_endpoint_pair, preset_of, qwen_preparation_prompt)
from .video_matte import VIDEO_MODES
from .video_models import (H3_RENDER_SIZE, PROVIDER_REGISTRY, compile_prompt, model_label, prepare_driving_video,
                           prepare_h3_driving_video, validate_video_frames)
from .game_routes import configure as configure_game, install_game_routes
from .setup_routes import install_setup_routes


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"
DATA_DIR = ROOT / "data"
JOBS_DIR = DATA_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = packs.ModelPaths()  # the built-in packs' files, wherever the user keeps them
QWEN_KEYS = ("qwen_diffusion_model", "qwen_text_encoder", "qwen_vae", "qwen_lora")
JOB_ID = re.compile(r"[a-f0-9]{12}")

app = FastAPI(title="SpriteTake Studio", version=updates.VERSION)
app.add_middleware(LocalOnly)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/jobs", StaticFiles(directory=JOBS_DIR), name="jobs")
GENERATION_LOCK = threading.Lock()
BACKGROUND_MODES = {"chroma", "rembg", "none", *VIDEO_MODES}
CANCELLATION_EVENT = threading.Event()
SHUTDOWN_STARTED = threading.Event()
SHUTDOWN_LOCK = threading.Lock()


@app.exception_handler(Exception)
async def unexpected_server_error(request: Request, exc: Exception) -> JSONResponse:
    """Keep local API failures machine-readable and visible in the console."""
    detail = f"{type(exc).__name__}: {exc}"
    fail_activity(f"Unexpected server error in {request.method} {request.url.path}: {detail}")
    return JSONResponse(status_code=500, content={"detail": detail})


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def _job_dir(job_id: str) -> Path:
    """The folder of a stored job; anything that is not a job ID cannot reach another folder."""
    path = JOBS_DIR / job_id
    if not JOB_ID.fullmatch(job_id) or not path.is_dir():
        raise HTTPException(404, "Job not found.")
    return path


def _export_payload(job_id: str, export_info) -> dict:
    base = f"/jobs/{job_id}/"
    export = export_info.__dict__.copy()
    export["frame_urls"] = [base + value for value in export["frame_urls"]]
    for key in ("sprite_sheet_url", "animation_url", "manifest_url"):
        export[key] = base + export[key]
    return export


def _job_payload(job_id: str, source_info, export_info) -> dict:
    job_dir = JOBS_DIR / job_id
    base = f"/jobs/{job_id}/"
    master_frames, curation = job_frame_state(job_dir)
    frames = [item | {"url": base + item["url"]} for item in master_frames]
    generation_path = job_dir / "generation.json"
    generation = json.loads(generation_path.read_text(encoding="utf-8")) if generation_path.is_file() else {}
    _label_stored_model(generation)
    for key in ("prepared_reference_url", "last_frame_url", "prepared_last_frame_url"):
        if generation.get(key):
            generation[key] = base + generation[key]
    if generation.get("driving_video_url"):
        generation["driving_video_url"] = base + generation["driving_video_url"]
    return {
        "job_id": job_id,
        "source": source_info.__dict__,
        "export": _export_payload(job_id, export_info),
        "frames": frames,
        "curation": curation,
        "generation": generation,
        "calibrated_workflow": (job_dir / "game_workflow.json").is_file(),
        "export_scale_policy": "legacy_contain_fit; use game export for calibrated placement",
    }


def _label_stored_model(generation: dict) -> None:
    """Jobs rendered before MiniMax H3 was added recorded no model: they are LTX 2.3 renders,
    and carry the id of today's LTX 2.3 pack."""
    if generation and "video_model" not in generation:
        generation["video_model"] = generation.get("provider") or "ltx23"  # transitions record a provider
        if generation["video_model"] == "ltx23":
            generation["model_version"] = "2.3"
    if generation.get("video_model"):
        generation["video_model_label"] = model_label(generation["video_model"], generation.get("video_model_label"))


def _write_generation_metadata(job_dir: Path, metadata: dict) -> None:
    path = job_dir / "generation.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    manifest_path = job_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(metadata)
        temporary_manifest = manifest_path.with_suffix(".tmp")
        temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(temporary_manifest, manifest_path)


def _resolve_seed(value: str, bits: int = 64) -> tuple[str, int]:
    """bits: the size of a random seed; some ComfyUI nodes refuse large ones."""
    try:
        seed = int(value.strip())
    except (AttributeError, ValueError) as exc:
        raise HTTPException(400, "Seed must be -1 or a whole number.") from exc
    if seed < -1 or seed > 2**64 - 1:
        raise HTTPException(400, "Seed must be -1 or between 0 and 18446744073709551615.")
    return str(seed), secrets.randbits(bits) if seed == -1 else seed


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "desktop.html")


@app.get("/api/health")
def health():
    """Cheap probe for the launchers and MCP. Not ready any more once closing has begun."""
    return {"ready": not SHUTDOWN_STARTED.is_set(), "service": "sprite-studio", "desktop": bool(getattr(app.state, "desktop_mode", False))}


def _model_choice(pack: packs.Pack, connected: bool) -> dict:
    """One line of the main screen's model list."""
    waiting = {name: pack.missing(name) for name in pack.modes}
    return {"id": pack.id, "label": pack.name, "ready_modes": [name for name, files in waiting.items() if connected and not files],
            "missing_bytes": {name: sum(f.size or 0 for f in files) for name, files in waiting.items()}}


@app.get("/api/update")
def update():
    return updates.check()


@app.get("/api/status")
def status():
    models = {
        name: {"path": str(path), "present": path.is_file(), "size_gib": round(path.stat().st_size / 1024**3, 2) if path.is_file() else 0}
        for name, path in MODEL_PATHS.items()
    }
    connected = comfy_install.current() is not None
    h3 = packs.get(packs.H3)
    h3_modes = {name: {"ready": connected and all(models[key]["present"] for key in mode.files),
                       "missing": [key for key in mode.files if not models[key]["present"]]} for name, mode in h3.modes.items()}
    pack = packs.active()
    modes = h3_modes if pack.id == h3.id else {
        name: {"ready": connected and not (needed := pack.missing(name)), "missing": [f.name for f in needed]} for name, mode in pack.modes.items()}
    absent = {"ready": False, "missing": [], "unsupported": True}
    conditioning = {name: modes.get(name, absent) for name in ("reference", "first_frame", "first_last")}
    if "first_last" in modes and "first_frame" not in modes:  # one image at both ends makes loops and returns
        conditioning["first_frame"] = modes["first_last"] | {"endings": ["loop", "return"]}
    conditioning["first_last"] = conditioning["first_last"] | {"requires_last_image": True}
    guided = modes.get("guided", absent)
    prompt_ready = any(mode["ready"] for mode in conditioning.values())
    is_h3 = pack.id == h3.id
    return {
        "models": models,
        "comfy_ports": {"8188": _port_open(8188), "8190": _port_open(8190), str(COMFY_BACKEND_PORT): comfy_backend_port_open()},
        "comfy_ready": connected,
        "active_model": pack.id,
        "available_models": [_model_choice(p, connected) for p in packs.all_packs()[0] if p.video],
        "generation_modes": {
            "prompt": prompt_ready,
            "guided": guided["ready"],
            "import": True,
        },
        # In-betweens, transitions and generated motion run on MiniMax H3 whichever pack is chosen.
        "features": {"inbetween": h3_modes["first_last"]["ready"], "transition": h3_modes["first_last"]["ready"],
                     "pose_control": h3_modes["pose_control"]["ready"] and kimodo_available() is None},
        "qwen_preparation": {
            "ready": connected and all(models[name]["present"] for name in QWEN_KEYS),
            "missing": [name for name in QWEN_KEYS if not models[name]["present"]],
        },
        "video_models": {
            pack.id: {
                "id": pack.id,
                "label": pack.name,
                "ready": conditioning["reference"]["ready"] if is_h3 else prompt_ready,
                "prompt_ready": prompt_ready,
                "guided_ready": guided["ready"],
                "missing": conditioning["reference"]["missing"] if is_h3 else sorted({n for m in modes.values() for n in m["missing"]}),
                "conditioning_modes": conditioning,
                "supported_workflows": [name for name, mode in (
                    ("prompt_reference", "reference"), ("prompt_first_frame", "first_frame"), ("prompt_first_last", "first_last"),
                    ("guided_motion_reference", "guided")) if not (guided if mode == "guided" else conditioning[mode]).get("unsupported")],
                "length_options": pack.render.lengths,
                "guided_frame_range": [124, 362] if is_h3 else [min(pack.render.lengths), max(pack.render.lengths)],
                "resolution": [pack.render.size, pack.render.size],
                "fps": pack.render.fps,
                "frame_rule": "17n+5" if is_h3 else "one of length_options",
                "guided_control_type": "generative motion reference" if is_h3 else "set by the workflow",
                "progress": {"sampling_steps": 4, "total_units": 7, "phases": ["preparation", "sampling", "decode", "sprite_processing"]},
                "setup_guidance": NOT_SET_UP if not connected else "Open Models in SpriteTake Studio to download missing files.",
            },
        },
        "inference_adapter": "ready",
    }


class PresetRecommendations(BaseModel):
    video_frames: Literal[124, 192]
    frame_count: int = Field(ge=2, le=64)
    fps: float = Field(gt=0, le=60)


class PresetInput(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    group: str = Field(default="My presets", min_length=1, max_length=80)
    prompt: str = Field(min_length=1, max_length=2000)
    ending_behavior: subjects.Ending = "loop"
    orientation: str = Field(default="Match the intended in-game facing direction", max_length=160)
    subject: subjects.Kind = "character"
    subject_name: str = Field(default="", max_length=200)
    room: subjects.Room = "auto"
    centred: bool = False  # placed in the middle although it has a body: it flies
    recommendations: PresetRecommendations


class PromptPreviewRequest(BaseModel):
    action: str = Field(min_length=1, max_length=2000)
    ending_behavior: subjects.Ending = "loop"
    enhance_prompt: bool = True
    conditioning_mode: Literal["reference", "first_frame", "first_last"] = "reference"
    video_frames: int = 124
    guided: bool = False
    subject: subjects.Kind = "character"
    subject_name: str = Field(default="", max_length=200)
    background_hex: str = Field(default="", pattern=r"^(?:#[0-9a-fA-F]{6})?$")


@app.get("/api/prompt-presets")
def prompt_presets():
    return {"presets": list_presets()}


@app.post("/api/prompt-presets")
def add_prompt_preset(request: PresetInput):
    return {"preset": create_custom_preset(request.model_dump())}


@app.put("/api/prompt-presets/{preset_id}")
def edit_prompt_preset(preset_id: str, request: PresetInput):
    try:
        return {"preset": update_custom_preset(preset_id, request.model_dump())}
    except KeyError as exc:
        raise HTTPException(404, "Custom preset not found.") from exc


@app.delete("/api/prompt-presets/{preset_id}")
def remove_prompt_preset(preset_id: str):
    try:
        delete_custom_preset(preset_id)
    except KeyError as exc:
        raise HTTPException(404, "Custom preset not found.") from exc
    return {"deleted": True}


@app.post("/api/backdrop")
async def automatic_backdrop(picture: UploadFile = File(...), last: UploadFile | None = File(None)):
    """The backdrop colour an effect made from this picture (and ending on the last one) is rendered on, unless another is asked for."""
    return {"background_hex": await run_in_threadpool(subjects.backdrop, "effect", "", picture.file, "", last.file if last else None)}


@app.post("/api/prompt-preview")
def prompt_preview(request: PromptPreviewRequest):
    colour = subjects.backdrop(request.subject, request.background_hex, ending=request.ending_behavior)
    if request.guided and packs.active().names_grey("guided"):
        colour = None
    return {
        "effective_prompt": compile_prompt(
            request.action,
            request.ending_behavior,
            request.enhance_prompt,
            request.conditioning_mode,
            request.video_frames,
            request.guided,
            background_hex=colour,
            style=packs.active().prompt_style,
            kind=request.subject,
            name=request.subject_name,
        )
    }


@app.get("/api/activity")
def activity():
    return activity_snapshot()


@app.post("/api/cancel")
def cancel_generation():
    if not GENERATION_LOCK.locked():
        return {"cancelled": False, "message": "No local generation is running."}
    CANCELLATION_EVENT.set()
    update_activity("cancelling", "Stopping the private Comfy backend and cancelling this generation.")
    stop_comfy_backend()
    return {"cancelled": True, "message": "Cancellation requested."}


def _shutdown_services() -> None:
    """Release GPU resources, stop the private backend, then exit Uvicorn cleanly."""
    CANCELLATION_EVENT.set()
    file_dialog.close()
    try:
        if comfy_backend_port_open():
            try:
                free_memory(timeout=20.0)
            except Exception as exc:
                # Terminating the owned backend below is the guaranteed VRAM
                # release even when Comfy's cooperative /free request fails.
                print(f"SpriteTake Studio model-unload warning: {type(exc).__name__}: {exc}", flush=True)
    finally:
        stop_comfy_backend(for_good=True)

    server = getattr(app.state, "uvicorn_server", None)
    if server is not None:
        server.should_exit = True

    callback = getattr(app.state, "desktop_shutdown_callback", None)
    if callback is not None:
        try:
            callback()
        except Exception as exc:
            print(f"SpriteTake Studio window-close warning: {type(exc).__name__}: {exc}", flush=True)


def request_shutdown(*, delay: float = 0.0) -> bool:
    """Start the one shared application shutdown sequence exactly once."""
    with SHUTDOWN_LOCK:
        if SHUTDOWN_STARTED.is_set():
            return False
        SHUTDOWN_STARTED.set()
        update_activity("shutting_down", "Unloading local models and closing SpriteTake Studio.")
        timer = threading.Timer(delay, _shutdown_services)
        timer.daemon = True
        timer.start()
        return True


@app.post("/api/shutdown")
def shutdown_application():
    started = request_shutdown(delay=0.2)
    message = "Unloading models and closing SpriteTake Studio." if started else "SpriteTake Studio is already closing."
    return {"closing": True, "message": message}


@app.post("/api/desktop/activate")
def activate_desktop_window():
    callback = getattr(app.state, "desktop_activate_callback", None)
    if callback is None:
        raise HTTPException(409, "SpriteTake Studio is running in browser mode.")
    callback()
    return {"activated": True}


def create_app() -> FastAPI:
    """Return the shared application used by browser and desktop launchers."""
    return app


def _missing_models(names: list[str], purpose: str) -> str:
    """What to tell someone whose render cannot start: connect ComfyUI first, or which files to get."""
    if comfy_install.current() is None:
        return NOT_SET_UP
    return f"{purpose} needs model files that are not there yet: {', '.join(names)}. Open Models to download them."


def _check_background(mode: str, kind: str, vanishes: bool = False) -> None:
    if mode not in BACKGROUND_MODES:
        raise HTTPException(400, "Unknown background-removal mode.")
    try:
        subjects.check_background(mode, kind, vanishes)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _pack_for(conditioning_mode: str, ending_behavior: str) -> packs.Pack:
    """The chosen model pack, checked: it offers this kind of clip and its files are there."""
    pack = packs.active()
    if pack.id == packs.H3:
        mode = pack.modes[conditioning_mode]
        missing = [name for name in mode.files if not MODEL_PATHS[name].is_file()]
    else:
        mode = pack.offers(conditioning_mode, ending_behavior)
        if mode is None:
            offered = ", ".join(m.label.lower() for m in pack.modes.values())
            raise HTTPException(422, f"{pack.name} cannot make this kind of clip. It offers: {offered}. Choose another model in Models.")
        missing = [f.name for f in pack.missing(mode)]
    if missing:
        raise HTTPException(400, _missing_models(missing, pack.name))
    return pack


def _pack_graph(pack: packs.Pack, mode: str, prefix: str, video_frames: int, **values) -> dict:
    return pack.graph(mode, values | {"frames": video_frames, "width": pack.render.size, "height": pack.render.size}, prefix)


def _h3_source(video_frames: int) -> dict:
    return {"source_fps": 24, "source_frame_count": video_frames, "source_duration": video_frames / 24}


def _pack_metadata(pack: packs.Pack, mode: str) -> dict:
    """The generation.json fields that differ from H3's when the user's own workflow rendered the clip."""
    return {
        "video_model": pack.id,
        "video_model_label": pack.name,
        "model_version": None,
        "workflow_mode": mode,
        "component_filenames": {f.key: (f.locate() or Path(f.name)).name for f in map(pack.file, pack.modes[mode].files)},
        "sampler_settings": None,
    }


def _cut_frames(job_dir: Path, settings: dict, made: dict):
    """The steps after a render: the video's sprite frames, and what generation.json says about them.
    settings: process_video's arguments; made: what was known before the render."""
    update_activity("processing", "Extracting, removing the background and stabilising sprite frames.")
    result = process_video(job_dir / unfinished.VIDEO, job_dir, **settings)
    source_info, export_info = result
    if source_info.rejected_indices:
        update_activity(
            "processing",
            f"Detected {len(source_info.rejected_indices)} near-black model collapse frame(s) and sampled nearby healthy frames instead.",
        )
    return result, {
        "source_fps": source_info.source_fps,
        "source_frame_count": source_info.source_frames,
        "source_duration": source_info.duration_seconds,
    } | made | {
        "render_width": source_info.width,
        "render_height": source_info.height,
        "master_width": source_info.master_width,
        "master_height": source_info.master_height,
        "export_width": export_info.cell_size,
        "export_height": export_info.cell_size,
        "loop_terminal_excluded": source_info.loop_terminal_excluded,
    }


def _sentence(text: str) -> str:
    return text if text.endswith((".", "!", "?")) else f"{text}."


def render_failed(job_dir: Path, exc: Exception, cancelled: str, status_code: int = 400) -> JSONResponse:
    """Answer for a render that did not give an animation. A video that had already arrived stays, to be
    finished without rendering again (see app.unfinished); without one there is nothing to keep."""
    stopped = CANCELLATION_EVENT.is_set()
    message = cancelled if stopped else str(exc) or type(exc).__name__
    answer = {"detail": message}
    if not unfinished.keep(job_dir, message):
        shutil.rmtree(job_dir, ignore_errors=True)
    elif unfinished.is_waiting(job_dir):
        answer = {"detail": _sentence(message) + " The finished video is kept: open it from the top of Setup & Render.",
                  "reason": message, "unfinished_job_id": job_dir.name}
    else:
        answer = {"detail": f"{_sentence(message)} The finished video is kept in {job_dir}: Import video can open it from there."}
    (cancelled_activity if stopped else fail_activity)(answer["detail"])
    return JSONResponse(status_code=status_code, content=answer)


def _render(job_dir: Path, details: dict, work, *args, **kwargs):
    """A whole render in one thread, down to its last file. When the app closes, the request of an agent is
    cancelled but the thread still ends what it began, so nothing may be left for after it."""
    result, generation = work(*args, **kwargs)
    _write_generation_metadata(job_dir, generation | details)
    unfinished.done(job_dir)
    return result


def _generate_and_process(
    reference_path: Path,
    job_dir: Path,
    effective_prompt: str,
    seed: int,
    video_frames: int,
    frame_count: int,
    columns: int,
    cell_size: int,
    fps: float,
    background_mode: str,
    threshold: float,
    feather: float,
    position_lock: bool,
    ending_behavior: str,
    first_frame_prep: str,
    prepared_orientation: str,
    downscale_mode: str,
    conditioning_mode: str,
    last_frame_path: Path | None = None,
    background_hex: str | None = None,
    pack: packs.Pack | None = None,
    subject: str = "character",
    subject_name: str = "",
    framing: dict | None = None,
):
    """pack: the user's own workflow; None renders with MiniMax H3. framing: subjects.framing's room around the picture."""
    render_size, model_name = (pack.render.size, pack.name) if pack else (H3_RENDER_SIZE, "MiniMax H3")
    pack_mode = pack.offers(conditioning_mode, ending_behavior) if pack else None
    normalized_path = job_dir / "normalized_reference.png"
    prepared_path = job_dir / "prepared_reference.png"
    reference_size = 1024 if first_frame_prep == "qwen" else render_size
    prepared_last = job_dir / "prepared_last_frame.png"
    canvas = ImageColor.getrgb(background_hex or "#808080")  # the colour the prompt names
    normalization = (prepare_h3_endpoint_pair(reference_path, last_frame_path, normalized_path, prepared_last, canvas, render_size)
        if last_frame_path else normalize_reference(reference_path, normalized_path, reference_size, background=canvas, **(framing or {})))
    if normalization.get("small_source_warning", False):
        update_activity(
            "preparing_reference",
            "What the picture shows is smaller than the recommended 512 pixels; it will be enlarged locally before generation.",
        )
    preparation_prompt = None
    with GENERATION_LOCK:
        update_activity("backend_startup", "Starting the private ComfyUI backend on port 8191.")
        ensure_comfy_running()
        if first_frame_prep == "qwen":
            update_activity("preparing_reference", "Loading local Qwen Image Edit 2511 to prepare the animation reference.")
            qwen_source_name = upload_image(normalized_path)
            preparation_prompt = qwen_preparation_prompt(prepared_orientation, subject, subject_name)
            qwen_workflow = build_qwen_pose_workflow(
                qwen_source_name,
                preparation_prompt,
                seed,
                size=1024,
                orientation=prepared_orientation,
                filename_prefix=f"SpriteStudio/{job_dir.name}_prepared",
            )
            qwen_prompt_id = queue_prompt(qwen_workflow)
            update_activity("preparing_reference", "Qwen is preparing the picture with the requested direction and framing.", qwen_prompt_id)
            qwen_history = wait_for_prompt(qwen_prompt_id)
            qwen_raw_path = download_generated_image(qwen_history, job_dir / "qwen_prepared_raw.png")
            normalize_reference(qwen_raw_path, prepared_path, render_size, background=canvas, **(framing or {}))
            update_activity("unloading", f"Qwen preparation finished. Unloading Qwen before {model_name} starts.")
            free_memory()
        else:
            shutil.copy2(normalized_path, prepared_path)
        update_activity("uploading", "Uploading the prepared high-resolution reference to local ComfyUI.")
        uploaded_name = upload_image(prepared_path)
        update_activity("unloading", f"Freeing other models before loading {model_name}.")
        free_memory()
        update_activity("building", f"Building the {model_name} {conditioning_mode.replace('_', '-')} workflow.")
        if pack:
            ends = {"last_image": upload_image(prepared_last) if last_frame_path else uploaded_name} if pack_mode == "first_last" else {}
            workflow = _pack_graph(pack, pack_mode, f"SpriteStudio/{job_dir.name}_{pack.id}", video_frames,
                                   image=uploaded_name, prompt=effective_prompt, seed=seed,
                                   words=subjects.words(subject, subject_name), **ends)
        elif conditioning_mode in {"first_frame", "first_last"}:
            workflow = build_h3_first_frame_workflow(
                uploaded_name,
                effective_prompt,
                seed,
                video_frames=video_frames,
                anchor_last_frame=ending_behavior in {"loop", "return"},
                filename_prefix=f"SpriteStudio/{job_dir.name}_h3_i2v",
                last_image_name=upload_image(prepared_last) if last_frame_path else None,
            )
        else:
            workflow = build_h3_reference_workflow(
                uploaded_name,
                effective_prompt,
                seed,
                video_frames=video_frames,
                filename_prefix=f"SpriteStudio/{job_dir.name}_h3_ref2v",
            )
        component_keys = PROVIDER_REGISTRY["minimax_h3"]["model_keys" if conditioning_mode == "reference" else "first_frame_model_keys"]
        made = {
            "video_model": "minimax_h3",
            "model_version": "H3",
            "conditioning_mode": conditioning_mode,
            "component_filenames": {name: MODEL_PATHS[name].name for name in component_keys},
            "sampler_settings": H3_SAMPLER_SETTINGS,
            "downscale_mode": downscale_mode,
            "first_frame_prep": first_frame_prep,
            "prepared_orientation": prepared_orientation,
            "prepared_reference_url": "prepared_reference.png",
            "last_frame_url": last_frame_path.name if last_frame_path else None,
            "prepared_last_frame_url": prepared_last.name if last_frame_path else None,
            "preparation_prompt": preparation_prompt,
            "preparation_seed": str(seed) if first_frame_prep == "qwen" else None,
            "preparation_denoise": (0.35 if prepared_orientation == "preserve" else 1.0) if first_frame_prep == "qwen" else None,
            "preparation_models": QWEN_MODELS if first_frame_prep == "qwen" else None,
            "normalization": normalization,
            "background_hex": background_hex,
            "anchor_mode": (
                "distinct_first_last" if last_frame_path else (
                    ("first_last" if ending_behavior in {"loop", "return"} else "first_only")
                    if conditioning_mode == "first_frame" else "identity_reference")
            ),
        } | (_pack_metadata(pack, pack_mode) if pack else _h3_source(video_frames))
        settings = {
            "frame_count": frame_count, "columns": columns, "cell_size": cell_size, "output_fps": fps,
            "background_mode": background_mode, "background_hex": background_hex, "threshold": threshold, "feather": feather,
            "position_lock": position_lock, "master_size": render_size, "downscale_mode": downscale_mode, "exclude_terminal": ending_behavior == "loop",
            "subject": subject, "subject_name": subject_name, "vanishes": ending_behavior == "vanish",
        }
        unfinished.note(job_dir, settings=settings, generation=made)  # from here on the video can be finished whatever happens
        prompt_id = queue_prompt(workflow)
        update_activity(
            "generating",
            f"Workflow queued. ComfyUI is loading {model_name} and making the video.",
            prompt_id,
        )
        history = wait_for_prompt(prompt_id)
        update_activity("downloading_output", f"{model_name} finished. Copying the local video into this job.")
        download_generated_video(history, job_dir / unfinished.VIDEO)
    return _cut_frames(job_dir, settings, made)


def _generate_guided_and_process(
    reference_path: Path,
    driving_path: Path,
    job_dir: Path,
    effective_prompt: str,
    seed: int,
    video_frames: int,
    guide_strength: float,
    frame_count: int,
    columns: int,
    cell_size: int,
    fps: float,
    background_mode: str,
    threshold: float,
    feather: float,
    position_lock: bool,
    downscale_mode: str,
    seamless_loop: bool,
    motion: dict | None = None,
    pack: packs.Pack | None = None,
    subject: str = "character",
    subject_name: str = "",
    framing: dict | None = None,
    background_hex: str | None = None,
):
    """motion: a Kimodo motion (motion_source.generate_motion_guide) whose keypoint control video is
    driving_path. H3 then follows it through the Fun ControlNet-Union, frame for frame, at
    guide_strength, instead of reading the clip as a generative motion reference.
    pack: the user's own motion-clip workflow; None renders with MiniMax H3."""
    render_size, model_name = (pack.render.size, pack.name) if pack else (H3_RENDER_SIZE, "MiniMax H3")
    prepared_path = job_dir / "prepared_reference.png"
    normalization = normalize_reference(
        reference_path,
        prepared_path,
        render_size,
        background=ImageColor.getrgb(background_hex or "#808080"),
        **({"foreground_height_fraction": 0.68, "ground_line_fraction": 0.88} | (framing or {})),
    )
    if normalization["small_source_warning"]:
        update_activity(
            "preparing_reference",
            "What the picture shows is smaller than the recommended 512 pixels; it will be enlarged locally before generation.",
        )
    driving_metadata = None
    workflow_driving_path = driving_path
    if motion:  # already 768², 24 FPS and the render's length
        video_frames = int(motion["frames"])
    else:
        workflow_driving_path = job_dir / "prepared_driving.mp4"
        update_activity("preparing_guide", f"Fitting the driving clip to {model_name}: {render_size}×{render_size}, without cropping.")
        driving_metadata = (prepare_driving_video(driving_path, workflow_driving_path, seamless_loop, render_size, pack.render.fps, pack.render.lengths)
                            if pack else prepare_h3_driving_video(driving_path, workflow_driving_path, seamless_loop))
        video_frames = int(driving_metadata["effective_frame_count"])
    with GENERATION_LOCK:
        update_activity("backend_startup", "Starting the private ComfyUI backend on port 8191.")
        ensure_comfy_running()
        update_activity("uploading", "Uploading the picture and the driving clip to local ComfyUI.")
        reference_name = upload_image(prepared_path)
        driving_name = upload_image(workflow_driving_path)
        update_activity("unloading", f"Freeing other models before loading {model_name}.")
        free_memory()
        if pack:
            update_activity("building", f"Building the {model_name} motion-clip workflow.")
            workflow = _pack_graph(pack, "guided", f"SpriteStudio/{job_dir.name}_{pack.id}_guided", video_frames,
                                   image=reference_name, motion_video=driving_name, prompt=effective_prompt, seed=seed,
                                   words=subjects.words(subject, subject_name))
        elif motion:
            update_activity("building", "Building the MiniMax H3 Fun ControlNet workflow on the Kimodo keypoint guide.")
            workflow = build_h3_control_workflow(
                reference_name,
                effective_prompt,
                seed,
                driving_name,
                video_frames=video_frames,
                strength=guide_strength,
                filename_prefix=f"SpriteStudio/{job_dir.name}_h3_motion",
            )
        else:
            update_activity("building", "Building the MiniMax H3 generative motion-reference workflow.")
            workflow = build_h3_reference_workflow(
                reference_name,
                effective_prompt,
                seed,
                video_frames=video_frames,
                driving_video_name=driving_name,
                filename_prefix=f"SpriteStudio/{job_dir.name}_h3_guided",
            )
        made = {
            "generation_mode": "guided",
            "video_model": "minimax_h3",
            "model_version": "H3",
            "conditioning_mode": "reference",
            "component_filenames": {name: MODEL_PATHS[name].name for name in PROVIDER_REGISTRY["minimax_h3"]["model_keys"]},
            "sampler_settings": H3_SAMPLER_SETTINGS,
            "downscale_mode": downscale_mode,
            "first_frame_prep": "normalize",
            "prepared_orientation": "preserve",
            "prepared_reference_url": "prepared_reference.png",
            "normalization": normalization,
            "anchor_mode": "identity_and_motion_reference",
            "control_type": "generative_motion_reference",
            "control_strength": None,
            "driving_video_url": driving_path.name,
            "driving_frame_limit": video_frames,
            "driving_reference": driving_metadata,
            "driving_reference_treatment": driving_metadata.get("driving_reference_treatment") if driving_metadata else None,
            "driving_source_fps": driving_metadata.get("source_fps") if driving_metadata else None,
            "driving_source_frame_count": driving_metadata.get("source_frame_count") if driving_metadata else None,
            "driving_source_duration": driving_metadata.get("source_duration") if driving_metadata else None,
            "seamless_loop": seamless_loop,
        } | (_motion_metadata(motion, driving_path, job_dir, guide_strength) if motion else {}) | (
            _pack_metadata(pack, "guided") | {"control_type": "motion_clip"} if pack else _h3_source(video_frames))
        settings = {
            "frame_count": frame_count, "columns": columns, "cell_size": cell_size, "output_fps": fps,
            "background_mode": background_mode, "background_hex": background_hex, "threshold": threshold, "feather": feather,
            "position_lock": position_lock, "master_size": render_size, "downscale_mode": downscale_mode, "exclude_terminal": seamless_loop,
            "subject": subject, "subject_name": subject_name,
        }
        unfinished.note(job_dir, settings=settings, generation=made)  # from here on the video can be finished whatever happens
        prompt_id = queue_prompt(workflow)
        update_activity(
            "generating",
            (
                "MiniMax H3 is following the Kimodo keypoint guide frame for frame through the Fun ControlNet."
                if motion
                else f"{model_name} is following the motion clip."
                if pack
                else "MiniMax H3 is using the clip as a generative motion reference; it transfers action and cadence rather than exact skeleton coordinates."
            ),
            prompt_id,
        )
        history = wait_for_prompt(prompt_id)
        update_activity("downloading_output", f"{model_name} finished. Copying the local video into this job.")
        download_generated_video(history, job_dir / unfinished.VIDEO)
    return _cut_frames(job_dir, settings, made)


def _motion_metadata(motion: dict, control_path: Path, job_dir: Path, strength: float) -> dict:
    """generation.json fields that differ when H3 follows a Kimodo keypoint guide."""
    return {
        "component_filenames": {name: MODEL_PATHS[name].name for name in (
            "h3_ref_transformer", "h3_text_encoder", "h3_video_vae", "h3_ref_lora", "h3_fun_controlnet")},
        "sampler_settings": {key: value for key, value in H3_SAMPLER_SETTINGS.items() if key != "easycache"},
        "anchor_mode": "identity_reference_and_pose_control",
        "control_type": "fun_controlnet_union_pose",
        "control_strength": strength,
        "driving_video_url": control_path.relative_to(job_dir).as_posix(),
        "driving_reference": None,
        "driving_reference_treatment": "kimodo_keypoints_24fps",
        "motion_source": motion_source_record(motion, control_path.parent, job_dir),
    }


@app.post("/api/generate")
async def generate(
    reference: UploadFile = File(...),
    action: str = Form(...),
    ending_behavior: subjects.Ending = Form("loop"),
    seed: str = Form("1"),
    video_frames: int = Form(124),
    frame_count: int = Form(16),
    columns: int = Form(4),
    cell_size: int = Form(256),
    fps: float = Form(12.0),
    background_mode: str = Form("chroma"),
    threshold: float = Form(28.0),
    feather: float = Form(20.0),
    position_lock: bool | None = Form(None),  # None: on for a body, off for anything that may fly or burst
    enhance_prompt: bool = Form(True),
    first_frame_prep: Literal["normalize", "qwen"] = Form("normalize"),
    prepared_orientation: Literal["auto", "preserve", "front", "left", "right"] = Form("auto"),
    preset_id: str = Form(""),
    downscale_mode: Literal["crisp", "smooth", "nearest"] = Form("crisp"),
    conditioning_mode: Literal["reference", "first_frame", "first_last"] = Form("reference"),
    workflow: str = Form(""),
    last_frame: UploadFile | None = File(None),
    background_hex: str = Form(""),  # backdrop H3 renders on; "" = neutral grey #808080, or a coloured screen for an effect
    subject: subjects.Kind = Form("character"),
    subject_name: str = Form(""),
    room: subjects.Room = Form("auto"),
):
    if background_hex and not re.fullmatch(r"#[0-9a-fA-F]{6}", background_hex):
        raise HTTPException(422, "background_hex is a #rrggbb colour.")
    if background_hex and workflow:
        raise HTTPException(422, "A backdrop colour applies to plain renders; calibrated workflows set their own.")
    if conditioning_mode == "first_last" or last_frame is not None:
        if conditioning_mode != "first_last" or last_frame is None:
            raise HTTPException(422, "Provide last_frame with conditioning_mode=first_last.")
        if ending_behavior != "hold" or first_frame_prep != "normalize":
            raise HTTPException(422, "Distinct first/last frames require hold ending and normalize preparation; Qwen rewriting changes the supplied anchors.")
        if Path(last_frame.filename or "").suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise HTTPException(422, "Last frame must be PNG, JPEG or WebP.")
    if not action.strip():
        raise HTTPException(400, "Describe the action to animate.")
    if frame_count < 2 or frame_count > MAX_NATIVE_FRAMES:
        raise HTTPException(400, "Frame count must be between 2 and 64.")
    _check_background(background_mode, subject, ending_behavior == "vanish")
    if GENERATION_LOCK.locked():
        raise HTTPException(409, "Another local generation is already running.")
    pack = _pack_for(conditioning_mode, ending_behavior)
    is_h3 = pack.id == packs.H3
    try:
        video_frames = validate_video_frames(video_frames) if is_h3 else pack.length(video_frames)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if first_frame_prep == "qwen":
        missing = [name for name in QWEN_KEYS if not MODEL_PATHS[name].is_file()]
        if missing:
            raise HTTPException(400, _missing_models(missing, "Turning the picture with Qwen"))

    requested_seed, resolved_seed = _resolve_seed(seed, 64 if is_h3 else 31)
    subject_name = subjects.clean_name(subject_name)
    position_lock = subjects.is_body(subject) if position_lock is None else position_lock
    preset = preset_of(preset_id, list_presets())
    colour = subjects.backdrop(subject, background_hex, reference.file, ending_behavior, last_frame.file if last_frame else None)
    for upload in filter(None, (reference, last_frame)):
        upload.file.seek(0)
    effective_prompt = compile_prompt(action, ending_behavior, enhance_prompt, conditioning_mode, video_frames,
                                      background_hex=colour, style=pack.prompt_style, kind=subject, name=subject_name)
    resolved_orientation = orientation_from_preset(prepared_orientation, preset_id, list_presets())

    suffix = Path(reference.filename or "reference.png").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise HTTPException(400, "Reference image must be PNG, JPEG or WebP.")
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    if workflow:
        try:
            if first_frame_prep == "qwen":
                raise ValueError("Calibrated generation uses measured reference preparation; Qwen pose rewriting requires a newly calibrated reference.")
            effective_prompt = configure_game(job_dir, DATA_DIR, workflow, action, ending_behavior, pack.render.size, colour, subject, subject_name)
        except ValueError as exc:
            shutil.rmtree(job_dir)
            raise HTTPException(422, str(exc)) from exc
    CANCELLATION_EVENT.clear()
    begin_activity(job_id, four_steps=is_h3)
    reference_path = job_dir / f"reference{suffix}"
    last_frame_path = job_dir / ("last_frame"+Path(last_frame.filename).suffix.lower()) if last_frame else None
    try:
        with reference_path.open("wb") as output:
            shutil.copyfileobj(reference.file, output)
        if last_frame_path:
            with last_frame_path.open("wb") as output:
                shutil.copyfileobj(last_frame.file, output)
        details = {
            "requested_seed": requested_seed,
            "resolved_seed": str(resolved_seed),
            "action": action.strip(),
            "effective_prompt": effective_prompt,
            "ending_behavior": ending_behavior,
            "position_lock": position_lock,
            "enhance_prompt": enhance_prompt,
            "preset_id": preset_id,
            "video_model": pack.id,
            "conditioning_mode": conditioning_mode,
            "subject": subject,
            "subject_name": subject_name,
        }
        unfinished.start(job_dir)
        unfinished.note(job_dir, generation=details)
        source_info, export_info = await run_in_threadpool(
            _render,
            job_dir,
            details,
            _generate_and_process,
            reference_path,
            job_dir,
            effective_prompt,
            resolved_seed,
            video_frames,
            frame_count,
            columns,
            cell_size,
            fps,
            background_mode,
            threshold,
            feather,
            position_lock,
            ending_behavior,
            first_frame_prep,
            resolved_orientation,
            downscale_mode,
            conditioning_mode,
            **({"last_frame_path": last_frame_path} if last_frame_path else {}),
            background_hex=colour,
            **({} if is_h3 else {"pack": pack}),
            **({} if subject == "character" and not subject_name else {"subject": subject, "subject_name": subject_name}),
            **({"framing": framing} if (framing := subjects.framing(subject, room, preset, ending_behavior)) else {}),
        )
    except Exception as exc:
        return render_failed(job_dir, exc, "Generation cancelled. The private backend was stopped safely.")
    complete_activity(f"Finished {export_info.frame_count} stable sprite frames.")
    return _job_payload(job_id, source_info, export_info)


@app.post("/api/generate-guided")
async def generate_guided(
    reference: UploadFile = File(...),
    driving_video: UploadFile | None = File(None),  # required unless motion_source is kimodo
    action: str = Form("Follow the driving pose sequence exactly"),
    seed: str = Form("-1"),
    video_frames: int = Form(124),
    guide_strength: float = Form(1.0),  # Fun ControlNet strength on a Kimodo guide; an uploaded clip has none
    frame_count: int = Form(16),
    columns: int = Form(4),
    cell_size: int = Form(256),
    fps: float = Form(12.0),
    background_mode: str = Form("chroma"),
    threshold: float = Form(28.0),
    feather: float = Form(20.0),
    position_lock: bool | None = Form(None),  # None: on for a body, off for anything that may fly or burst
    enhance_prompt: bool = Form(True),
    seamless_loop: bool = Form(True),
    downscale_mode: Literal["crisp", "smooth", "nearest"] = Form("crisp"),
    workflow: str = Form(""),
    # Kimodo: generate the motion from motion_prompt instead of a clip; H3 follows its keypoint
    # guide through the Fun ControlNet.
    motion_source: Literal["upload", "kimodo"] = Form("upload"),
    motion_prompt: str = Form(""),
    motion_seed: int = Form(1),
    character_height_m: float = Form(1.7),
    body_fractions: str = Form(""),  # JSON: hip, shoulder, eye, arm, head_length as fractions of standing height
    subject: subjects.Kind = Form("character"),
    subject_name: str = Form(""),
    room: subjects.Room = Form("auto"),
):
    recipe = None
    subject_name = subjects.clean_name(subject_name)
    position_lock = subjects.is_body(subject) if position_lock is None else position_lock
    if motion_source == "kimodo":
        if subject != "character":
            raise HTTPException(422, "Kimodo makes human movement. Upload a driving clip to move anything else.")
        if driving_video is not None:
            raise HTTPException(422, "Send either a driving clip or motion_source=kimodo, not both.")
        if workflow:
            raise HTTPException(422, "Calibrated workflows do not take a Kimodo motion yet.")
        try:
            fractions = json.loads(body_fractions) if body_fractions.strip() else None
            recipe = kimodo_recipe(motion_prompt, character_height_m, fractions, video_frames, motion_seed)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        if reason := kimodo_available():
            raise HTTPException(400, f"The Kimodo motion source is unavailable: {reason}.")
        if missing := [key for key in packs.get(packs.H3).modes["pose_control"].files if not MODEL_PATHS[key].is_file()]:
            raise HTTPException(400, _missing_models(missing, "Following a Kimodo motion with MiniMax H3"))
        seamless_loop = False  # a generated motion plays once and holds its final pose
        if action.strip() == "Follow the driving pose sequence exactly":
            action = ""
    elif driving_video is None:
        raise HTTPException(422, "Upload a driving clip, or set motion_source to kimodo.")
    elif not action.strip():
        raise HTTPException(400, "Describe the action, or how the picture should follow the clip.")
    if frame_count < 2 or frame_count > MAX_NATIVE_FRAMES:
        raise HTTPException(400, "Frame count must be between 2 and 64.")
    if recipe and (guide_strength < 0.0 or guide_strength > 1.0):
        raise HTTPException(400, "Pose-guide strength must be between 0 and 1.")
    _check_background(background_mode, subject)
    if GENERATION_LOCK.locked():
        raise HTTPException(409, "Another local generation is already running.")
    pack = packs.get(packs.H3) if recipe else _pack_for("guided", "loop" if seamless_loop else "hold")
    is_h3 = pack.id == packs.H3
    try:
        video_frames = validate_video_frames(video_frames, guided=True) if is_h3 else pack.length(video_frames)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    requested_seed, resolved_seed = _resolve_seed(seed, 64 if is_h3 else 31)
    ending_behavior = "loop" if seamless_loop else "hold"
    colour = None if pack.names_grey("guided") else subjects.backdrop(subject, "", reference.file)
    reference.file.seek(0)
    effective_prompt = compile_prompt(action, ending_behavior, enhance_prompt, "reference", video_frames, guided=True,
                                      background_hex=colour, style=pack.prompt_style, kind=subject, name=subject_name)
    reference_suffix = Path(reference.filename or "reference.png").suffix.lower()
    if reference_suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise HTTPException(400, "Reference image must be PNG, JPEG or WebP.")
    video_suffix = ".mp4" if recipe else Path(driving_video.filename or "driving.mp4").suffix.lower()
    if video_suffix not in {".mp4", ".webm", ".mov", ".mkv", ".avi", ".gif"}:
        raise HTTPException(400, "Driving clip must be MP4, WebM, MOV, MKV, AVI or GIF.")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    if workflow:
        try:
            effective_prompt = configure_game(job_dir, DATA_DIR, workflow, action, ending_behavior, pack.render.size, colour, subject, subject_name)
        except ValueError as exc:
            shutil.rmtree(job_dir)
            raise HTTPException(422, str(exc)) from exc
    CANCELLATION_EVENT.clear()
    begin_activity(job_id, four_steps=is_h3)
    reference_path = job_dir / f"reference{reference_suffix}"
    driving_path = job_dir / ("motion/control.mp4" if recipe else f"driving_video{video_suffix}")
    motion = None
    try:
        with reference_path.open("wb") as output:
            shutil.copyfileobj(reference.file, output)
        if recipe:
            update_activity("preparing_guide", "Kimodo is generating the motion from the prompt, then drawing its keypoint guide.")
            motion = await run_in_threadpool(generate_motion_guide, recipe, driving_path.parent)
            effective_prompt = compile_prompt(action, ending_behavior, enhance_prompt, "reference", video_frames,
                                              timeline=motion_timeline(motion), kind=subject, name=subject_name)
        else:
            with driving_path.open("wb") as output:
                shutil.copyfileobj(driving_video.file, output)
        details = {
            "requested_seed": requested_seed,
            "resolved_seed": str(resolved_seed),
            "action": action.strip(),
            "effective_prompt": effective_prompt,
            "position_lock": position_lock,
            "enhance_prompt": enhance_prompt,
            "video_model": pack.id,
            "conditioning_mode": "reference",
            "ending_behavior": ending_behavior,
            "subject": subject,
            "subject_name": subject_name,
        }
        unfinished.start(job_dir)
        unfinished.note(job_dir, generation=details)
        source_info, export_info = await run_in_threadpool(
            _render,
            job_dir,
            details,
            _generate_guided_and_process,
            reference_path,
            driving_path,
            job_dir,
            effective_prompt,
            resolved_seed,
            video_frames,
            guide_strength,
            frame_count,
            columns,
            cell_size,
            fps,
            background_mode,
            threshold,
            feather,
            position_lock,
            downscale_mode,
            seamless_loop,
            motion,
            **({} if is_h3 else {"pack": pack}),
            **({} if subject == "character" and not subject_name else {"subject": subject, "subject_name": subject_name}),
            **({"framing": framing} if (framing := subjects.framing(subject, room)) else {}),
            **({"background_hex": colour} if colour else {}),
        )
    except Exception as exc:
        return render_failed(job_dir, exc, "Guided generation cancelled. The private backend was stopped safely.")
    complete_activity(f"Finished {export_info.frame_count} guided sprite frames.")
    return _job_payload(job_id, source_info, export_info)


class FinishRequest(BaseModel):
    """What to do differently this time; anything left out stays as it was asked for."""
    background_mode: str | None = None
    threshold: float | None = Field(default=None, ge=0, le=255)
    feather: float | None = Field(default=None, ge=1, le=128)
    frame_count: int | None = Field(default=None, ge=2, le=MAX_NATIVE_FRAMES)


def _finish_render(job_dir: Path, changes: dict):
    plan = unfinished.read(job_dir)
    unfinished.settle(job_dir)
    unfinished.clear_frames(job_dir)
    return _render(job_dir, {}, _cut_frames, job_dir, plan["settings"] | changes, plan.get("generation") or {})


@app.get("/api/unfinished")
def list_unfinished():
    """Finished videos that have no frames yet, newest first."""
    return {"renders": unfinished.waiting(JOBS_DIR)}


@app.post("/api/unfinished/{job_id}")
async def finish_render(job_id: str, request: FinishRequest | None = None):
    """Make the frames of a finished video. Nothing is rendered again."""
    changes = request.model_dump(exclude_none=True) if request else {}
    if changes.get("background_mode", "none") not in BACKGROUND_MODES:
        raise HTTPException(422, "Unknown background-removal mode.")
    job_dir = _job_dir(job_id)
    if "background_mode" in changes:
        made = unfinished.read(job_dir).get("settings") or {}
        _check_background(changes["background_mode"], made.get("subject") or "character", bool(made.get("vanishes")))
    if not GENERATION_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Another local generation is already running.")
    try:
        if not unfinished.take(job_dir):
            raise HTTPException(404, "This animation has no video waiting to be finished.")
        CANCELLATION_EVENT.clear()
        begin_activity(job_id)
        try:
            source_info, export_info = await run_in_threadpool(_finish_render, job_dir, changes)
        except Exception as exc:
            return render_failed(job_dir, exc, "Cancelled.")
    finally:
        GENERATION_LOCK.release()
    complete_activity(f"Finished {export_info.frame_count} sprite frames.")
    return _job_payload(job_id, source_info, export_info)


@app.delete("/api/unfinished/{job_id}")
def discard_unfinished(job_id: str):
    job_dir = _job_dir(job_id)
    if not unfinished.take(job_dir):
        raise HTTPException(404, "This animation has no video waiting to be finished.")
    try:
        unfinished.discard(job_dir)
    except OSError as exc:
        raise HTTPException(409, "The video is still open somewhere, so it was not deleted. Close it and try again.") from exc
    finally:
        unfinished.give_back(job_dir)
    return {"deleted": True}


@app.post("/api/process")
async def process(
    video: UploadFile = File(...),
    frame_count: int = Form(16),
    columns: int = Form(4),
    cell_size: int = Form(256),
    fps: float = Form(12.0),
    background_mode: str = Form("chroma"),
    background_hex: str = Form(""),
    threshold: float = Form(24.0),
    feather: float = Form(18.0),
    workflow: str = Form(""),
    preserve_source: bool = Form(True),
    subject: subjects.Kind = Form("character"),
    subject_name: str = Form(""),
):
    if frame_count < 2 or frame_count > MAX_NATIVE_FRAMES:
        raise HTTPException(400, "Frame count must be between 2 and 64.")
    _check_background(background_mode, subject)

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    if workflow:
        try:
            configure_game(job_dir, DATA_DIR, workflow)
        except ValueError as exc:
            shutil.rmtree(job_dir)
            raise HTTPException(422, str(exc)) from exc
    suffix = Path(video.filename or "source.mp4").suffix.lower() or ".mp4"
    source_path = job_dir / f"source{suffix}"
    try:
        with source_path.open("wb") as output:
            shutil.copyfileobj(video.file, output)
        source_info, export_info = await run_in_threadpool(
            process_video,
            source_path,
            job_dir,
            frame_count,
            columns,
            cell_size,
            fps,
            background_mode,
            background_hex or None,
            threshold,
            feather,
            subjects.is_body(subject),
            None,
            "nearest",
            False,
            preserve_source,
            subject,
            subjects.clean_name(subject_name),
        )
        if video.filename:
            source_file = job_dir / "source.json"
            source_file.write_text(json.dumps(json.loads(source_file.read_text(encoding="utf-8")) | {"file_name": Path(video.filename).name}, indent=2), encoding="utf-8")
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(400, str(exc)) from exc
    return _job_payload(job_id, source_info, export_info)


class FrameCurationItem(BaseModel):
    item_id: str | None = Field(default=None, min_length=1, max_length=80)
    source_id: str | None = Field(default=None, min_length=1, max_length=80)
    frame_id: str | None = Field(default=None, min_length=1, max_length=80)
    enabled: bool = True


class CurationRequest(BaseModel):
    frames: list[FrameCurationItem]


class ExportRequest(BaseModel):
    job_id: str = Field(pattern=r"^[a-f0-9]{12}$")
    frames: list[FrameCurationItem] | None = None
    frame_order: list[int] | None = None
    columns: int = Field(default=4, ge=1, le=256)
    fps: float = Field(default=12.0, gt=0, le=60)
    cell_size: int | None = Field(default=None, ge=32, le=2048)
    downscale_mode: Literal["crisp", "smooth", "nearest"] = "crisp"
    frame_width: int | None = Field(default=None, ge=1, le=16383)
    frame_height: int | None = Field(default=None, ge=1, le=16383)
    sheet_width: int | None = Field(default=None, ge=1, le=64_000_000)
    sheet_height: int | None = Field(default=None, ge=1, le=64_000_000)


class InbetweenRequest(BaseModel):
    first_item_id: str = Field(min_length=1, max_length=80)
    last_item_id: str = Field(min_length=1, max_length=80)
    prompt: str = Field(default="", max_length=1200)  # "" asks for a smooth change from the first picture into the last
    seed: str = "-1"
    frame_count: int = Field(default=1, ge=1, le=7)
    background_mode: Literal["chroma", "rembg", "none"] = "chroma"
    threshold: float = Field(default=28.0, ge=0, le=255)
    feather: float = Field(default=20.0, ge=1, le=128)
    video_frames: Literal[124, 192] = 124


def _curation_payload(job_id: str, job_dir: Path, curation: list[dict]) -> dict:
    base = f"/jobs/{job_id}/"
    master_frames, _ = job_frame_state(job_dir)
    return {
        "job_id": job_id,
        "frames": [item | {"url": base + item["url"]} for item in master_frames],
        "curation": curation,
    }


@app.put("/api/jobs/{job_id}/curation")
def update_job_curation(job_id: str, request: CurationRequest):
    job_dir = _job_dir(job_id)
    try:
        curation = save_curation(job_dir, [item.model_dump() for item in request.frames])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _curation_payload(job_id, job_dir, curation)


@app.post("/api/jobs/{job_id}/curation/reset")
def reset_job_curation(job_id: str):
    job_dir = _job_dir(job_id)
    return _curation_payload(job_id, job_dir, reset_curation(job_dir))


def _prepare_endpoint(source: Path, destination: Path, size: tuple[int, int], background_hex: str | None = None) -> Path:
    """Composite endpoint artwork onto the backdrop colour at the top left of a render canvas, unscaled."""
    with Image.open(source) as opened:
        rgba = opened.convert("RGBA")
    if rgba.width > size[0] or rgba.height > size[1]:
        raise ValueError("Endpoint exceeds the calibrated provider canvas; choose an explicit scale change.")
    colour = ImageColor.getrgb(background_hex or "#808080")
    background = Image.new("RGBA", rgba.size, (*colour, 255))
    background.alpha_composite(rgba)
    canvas = Image.new("RGB", size, colour)
    canvas.paste(background.convert("RGB"), (0, 0))
    canvas.save(destination)
    return destination


def _backdrop_plate(destination: Path, background_hex: str | None, size: tuple[int, int] = (768, 768)) -> Path:
    """An empty frame of the generation background: H3's location reference (Picture 3)."""
    Image.new("RGB", size, ImageColor.getrgb(background_hex or "#808080")).save(destination)
    return destination


# H3 render canvases at the character's own scale: 768 on the short edge (H3's native
# size), 1344 on the long edge (16:9). Tall gives room to jump, climb and fall; wide
# gives room to travel across the frame.
H3_CANVASES = {"square": (768, 768), "tall": (768, 1344), "wide": (1344, 768)}


def _h3_canvas(job_dir: Path) -> tuple[int, int]:
    """H3 render size for a job: its master canvas when that is an H3 canvas, else the square."""
    if not (job_dir / "game_workflow.json").is_file():
        return H3_CANVASES["square"]
    from .pipeline import ensure_frame_sources
    with Image.open(job_dir / ensure_frame_sources(job_dir)[0]["url"]) as opened:
        size = opened.size
    return size if size in H3_CANVASES.values() else H3_CANVASES["square"]


def _require_h3_endpoints():
    """In-betweens and transitions pin both ends of a render, which only the H3 pack does so far."""
    missing = [name for name in PROVIDER_REGISTRY["minimax_h3"]["first_frame_model_keys"] if not MODEL_PATHS[name].is_file()]
    if missing:
        raise ValueError(_missing_models(missing, "Rendering between two poses with MiniMax H3"))


def _generate_inbetween(job_dir, first_source, last_source, after_item_id, prompt, seed, count, background_mode, threshold, feather,
                        exact=True, video_frames=124, background_hex=None):
    """H3 first/last render between two endpoint artworks; `count` frames sampled from it join the timeline."""
    from .pipeline import read_video_frames
    _require_h3_endpoints()
    validate_video_frames(video_frames)
    work = job_dir / f".h3-transition-{uuid.uuid4().hex}"
    work.mkdir()
    try:
        # Curated endpoints already inhabit one master coordinate system; the render
        # uses the job's own H3 canvas (square, tall or wide) at that scale.
        calibrated = (job_dir / "game_workflow.json").is_file()
        canvas = _h3_canvas(job_dir)
        if calibrated:
            first = _prepare_endpoint(first_source, work / "first.png", canvas, background_hex)
            last = _prepare_endpoint(last_source, work / "last.png", canvas, background_hex)
            preparation = {"policy": "transparent_padding", "scale": 1, "translation": [0, 0], "prepared_dimensions": list(canvas)}
        else:
            preparation = prepare_h3_endpoint_pair(first_source, last_source, work / "first.png", work / "last.png",
                                                   ImageColor.getrgb(background_hex or "#808080"))
            first, last = work / "first.png", work / "last.png"
        with GENERATION_LOCK:
            ensure_comfy_running()
            free_memory()
            graph = build_h3_first_frame_workflow(upload_image(first), prompt, seed, video_frames,
                filename_prefix=f"SpriteStudio/{job_dir.name}_h3_transition", last_image_name=upload_image(last),
                width=canvas[0] if calibrated else 768, height=canvas[1] if calibrated else 768)
            prompt_id = queue_prompt(graph)
            update_activity("generating", f"H3 is rendering {video_frames} source frames between the two anchors.", prompt_id)
            history = wait_for_prompt(prompt_id)
            originals = job_dir / "generated_videos"
            originals.mkdir(exist_ok=True)
            raw_video = download_generated_video(history, originals / f"h3_{uuid.uuid4().hex[:16]}.mp4")
        # Larger canvases keep fewer native candidates within the same pixel budget.
        count = max(1, min(count, NATIVE_FRAME_BUDGET//(canvas[0]*canvas[1])-2)) if calibrated else count
        pixels, info = read_video_frames(raw_video, count+2, max_pixels=NATIVE_FRAME_BUDGET, loose=subjects.cut_of(job_dir)[0])
        if len(pixels) != count+2:
            raise RuntimeError(f"H3 returned too few readable frames for {count} interior samples; native video retained for inspection.")
        if calibrated and (info.width, info.height) != canvas:
            raise RuntimeError(f"The H3 render is {info.width}x{info.height}, not {canvas[0]}x{canvas[1]}; its frames would not line up with the endpoints.")
        if calibrated:
            _require_backdrop(pixels[1:-1], background_hex, job_dir=job_dir)
        paths = []
        for n, rgb in enumerate(pixels):
            path = work / f"frame_{n:03d}.png"
            Image.fromarray(rgb, "RGB").save(path)
            paths.append(path)
        selected = paths[1:-1] if exact else paths
        result = add_generated_frames(job_dir, selected, after_item_id, background_mode, threshold, feather, background_hex)
        for source, index, timestamp in zip(result[1], info.selected_indices[1:-1] if exact else info.selected_indices,
                                            info.selected_timestamps[1:-1] if exact else info.selected_timestamps):
            metadata = {"provider": "minimax_h3", "conditioning": "first_last", "source_video": str(raw_video.relative_to(job_dir)),
                        "source_index": index, "source_timestamp": timestamp, "source_frame_count": info.source_frames,
                        "source_duration_seconds": info.duration_seconds, "source_fps": info.source_fps,
                        "source_dimensions": [info.width, info.height], "timestamp_provenance": info.timestamp_provenance,
                        "endpoint_preparation": preparation, "background_hex": background_hex,
                        "background_threshold": threshold, "background_feather": feather, "requested_duration_is_separate": True}
            source["generation_source"] = metadata
            (job_dir / "generated_frames" / f"{source['source_id']}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return result
    finally:
        shutil.rmtree(work)


def _generate_h3_guided_inbetween(job_dir, first_source, last_source, guide_video, video_frames, after_item_id, prompt, seed, count,
                                  background_mode, threshold, feather, background_hex=None):
    """MiniMax H3 reference-to-video: both endpoint artworks as identity references,
    the loop-built guide as the motion reference. H3 cannot also pin first/last
    frames, so every rendered frame is a candidate between the exact endpoints; pick
    the frames that bridge them on the timeline (select_sprite_frames)."""
    from .pipeline import read_video_frames
    validate_video_frames(video_frames, guided=True)
    work = job_dir / f".h3-guided-{uuid.uuid4().hex}"
    work.mkdir()
    try:
        first = _prepare_endpoint(first_source, work / "first.png", (768, 768), background_hex)
        last = _prepare_endpoint(last_source, work / "last.png", (768, 768), background_hex)
        with GENERATION_LOCK:
            ensure_comfy_running()
            free_memory()
            update_activity("uploading", "Uploading both endpoint artworks and the motion guide built from the linked clips.")
            first_name, last_name = upload_image(first), upload_image(last)
            plate_name = upload_image(_backdrop_plate(work / "backdrop.png", background_hex))
            guide_name = upload_image(guide_video)
            workflow = build_h3_reference_workflow(first_name, prompt, seed, video_frames=video_frames,
                driving_video_name=guide_name, filename_prefix=f"SpriteStudio/{job_dir.name}_h3_guided_transition",
                extra_reference_names=[last_name, plate_name])
            prompt_id = queue_prompt(workflow)
            update_activity("generating", f"H3 is rendering {video_frames} frames with the linked clips as its motion reference.", prompt_id)
            history = wait_for_prompt(prompt_id)
            originals = job_dir / "generated_videos"
            originals.mkdir(exist_ok=True)
            raw_video = download_generated_video(history, originals / f"h3_guided_{uuid.uuid4().hex[:16]}.mp4")
        pixels, info = read_video_frames(raw_video, count, max_pixels=NATIVE_FRAME_BUDGET, loose=subjects.cut_of(job_dir)[0])
        if info.width != 768 or info.height != 768:
            raise RuntimeError(f"The H3 render is {info.width}x{info.height}, not 768x768; its frames would not line up with the endpoints.")
        _require_backdrop(pixels, background_hex, job_dir=job_dir)
        paths = []
        for n, rgb in enumerate(pixels):
            path = work / f"frame_{n:03d}.png"
            Image.fromarray(rgb, "RGB").save(path)
            paths.append(path)
        result = add_generated_frames(job_dir, paths, after_item_id, background_mode, threshold, feather, background_hex)
        for source, index, timestamp in zip(result[1], info.selected_indices, info.selected_timestamps):
            metadata = {"provider": "minimax_h3", "conditioning": "reference_images_and_motion_guide",
                        "source_video": str(raw_video.relative_to(job_dir)), "source_index": index, "source_timestamp": timestamp,
                        "source_frame_count": info.source_frames, "source_fps": info.source_fps,
                        "source_dimensions": [info.width, info.height], "guide_video": str(guide_video),
                        "background_hex": background_hex, "background_threshold": threshold, "background_feather": feather}
            source["generation_source"] = metadata
            (job_dir / "generated_frames" / f"{source['source_id']}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _generate_h3_anchored_inbetween(job_dir, first_source, last_source, anchors, video_frames, after_item_id, prompt, seed, count,
                                   background_mode, threshold, feather, background_hex=None, model="i2v"):
    """H3 render with the linked clips pinned at both ends; only the bridge between the
    pinned clips becomes candidate frames (the pinned frames are the clips' own)."""
    validate_video_frames(video_frames, guided=True)
    head_n, tail_n = anchors["head_frames"], anchors["tail_frames"]
    work = job_dir / f".h3-anchored-{uuid.uuid4().hex}"
    work.mkdir()
    try:
        with GENERATION_LOCK:
            ensure_comfy_running()
            free_memory()
            update_activity("uploading", "Uploading the pinned clips cut from the linked loops.")
            head_name, tail_name = upload_image(Path(anchors["head_video"])), upload_image(Path(anchors["tail_video"]))
            references = None
            if model == "reference":
                first = _prepare_endpoint(first_source, work / "first.png", (768, 768), background_hex)
                last = _prepare_endpoint(last_source, work / "last.png", (768, 768), background_hex)
                references = [upload_image(first), upload_image(last), upload_image(_backdrop_plate(work / "backdrop.png", background_hex))]
            workflow = build_h3_anchored_workflow(prompt, seed, video_frames, head_name, head_n, tail_name, tail_n,
                model=model, reference_names=references, filename_prefix=f"SpriteStudio/{job_dir.name}_h3_anchored")
            prompt_id = queue_prompt(workflow)
            update_activity("generating", f"H3 is bridging {video_frames-head_n-tail_n} frames between {head_n} pinned and {tail_n} pinned frames.", prompt_id)
            history = wait_for_prompt(prompt_id)
            originals = job_dir / "generated_videos"
            originals.mkdir(exist_ok=True)
            raw_video = download_generated_video(history, originals / f"h3_anchored_{uuid.uuid4().hex[:16]}.mp4")
        pixels = _decode_all_frames(raw_video)  # exact positions matter: the bridge sits between the pinned clips
        height, width = pixels[0].shape[:2]
        if width != 768 or height != 768:
            raise RuntimeError(f"The H3 render is {width}x{height}, not 768x768; its frames would not line up with the endpoints.")
        # Every bridge frame: the pinned clips play at the loops' own rate, so the bridge
        # is already at game timing and subsampling it would speed the change up.
        bridge = list(range(head_n, len(pixels)-tail_n))
        _require_backdrop([pixels[i] for i in bridge], background_hex, job_dir=job_dir)
        paths = []
        for n, index in enumerate(bridge):
            path = work / f"frame_{n:03d}.png"
            Image.fromarray(pixels[index], "RGB").save(path)
            paths.append(path)
        result = add_generated_frames(job_dir, paths, after_item_id, background_mode, threshold, feather, background_hex)
        for source, index in zip(result[1], bridge):
            metadata = {"provider": "minimax_h3", "conditioning": f"pinned_clips_{model}", "source_video": str(raw_video.relative_to(job_dir)),
                        "source_index": index, "source_timestamp": index/24, "source_frame_count": len(pixels), "source_fps": 24,
                        "source_dimensions": [width, height], "pinned_head_frames": head_n, "pinned_tail_frames": tail_n,
                        "background_hex": background_hex, "background_threshold": threshold, "background_feather": feather}
            source["generation_source"] = metadata
            (job_dir / "generated_frames" / f"{source['source_id']}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _decode_all_frames(path: Path) -> list:
    import cv2
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"Could not decode {path.name}.")
    return frames


BACKDROP_BORDER = 8         # px of frame border sampled
BACKDROP_DISTANCE = 60.0    # a border pixel within this RGB distance of the backdrop colour is backdrop
BACKDROP_KEPT_SHARE = .6    # a frame keeps its backdrop when this share of its border does


def _require_backdrop(frames, background_hex: str | None, label: str = "H3", job_dir: Path | None = None) -> None:
    """Refuse a render whose background drifted away from the requested flat colour
    (H3 sometimes turns it black or into a gradient); keying it would cut the subject apart.
    A flash or smoke may fill the frame up to its edges, and is cut by the backdrop's hue; only a black border is a loss there."""
    import numpy as np
    may_fill = bool(job_dir) and subjects.cut_of(job_dir)[1]
    colour = np.asarray(ImageColor.getrgb(background_hex or "#808080"), dtype=np.float32)
    lost = []
    for n, rgb in enumerate(frames):
        b = BACKDROP_BORDER
        border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3), rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
        kept = np.linalg.norm(border.astype(np.float32)-colour, axis=1) <= BACKDROP_DISTANCE
        if (kept | (border.max(axis=1) > BLACK_KEY) if may_fill else kept).mean() < BACKDROP_KEPT_SHARE:
            lost.append(n)
    if lost:
        raise RuntimeError(f"{label} lost the {background_hex or '#808080'} backdrop in {len(lost)} of {len(frames)} frames "
                           f"(first at {lost[0]}); the render is not usable for keying.")


# Appended by the transition route to plain-format prompts (prompt_format="plain").
H3_ANCHORED_SUFFIX = ("The video opens with the character already in motion and ends with the character in the new motion; "
                      "continue the opening motion with the same speed, rhythm and direction, change smoothly into the closing "
                      "motion, and keep the same camera, scale, side view, identity and outfit throughout. The background stays "
                      "exactly as in the opening frames for the whole video: one flat colour, nothing added.")

def transition_suffix(anchored: bool, kind: str = "character", name: str = "") -> str:
    text = (H3_ANCHORED_SUFFIX if anchored else H3_GUIDED_SUFFIX).replace("the character", f"the {subjects.noun(kind, name)}")
    if not subjects.is_body(kind):  # it may be seen from above
        text = text.replace(", side view,", ",").replace("scale, background and side view", "scale and background")
    return text if kind == "character" else text.replace(", identity and outfit", " and design")


H3_GUIDED_SUFFIX = ("Reference images: the character's exact appearance at the start and at the end of the motion. Reference video: "
                    "the motion to perform, its rhythm and the change between the two movements. Keep the same camera, scale, "
                    "background and side view throughout.")


@app.post("/api/jobs/{job_id}/inbetween")
async def generate_inbetween(job_id: str, request: InbetweenRequest):
    job_dir = _job_dir(job_id)
    if GENERATION_LOCK.locked():
        raise HTTPException(409, "Another local generation is already running.")
    curation = load_curation(job_dir)
    indices = {item["item_id"]: index for index, item in enumerate(curation)}
    if request.first_item_id not in indices or request.last_item_id not in indices:
        raise HTTPException(400, "One of the selected keyframes is no longer in the sequence.")
    first_index = indices[request.first_item_id]
    last_index = indices[request.last_item_id]
    if abs(first_index - last_index) != 1:
        raise HTTPException(400, "Choose two adjacent frames to generate an in-between.")
    if last_index < first_index:
        first_index, last_index = last_index, first_index
    first_item = curation[first_index]
    last_item = curation[last_index]
    frame_sources, _ = job_frame_state(job_dir)
    source_map = {item["source_id"]: item for item in frame_sources}
    first_source = job_dir / source_map[first_item["source_id"]]["url"]
    last_source = job_dir / source_map[last_item["source_id"]]["url"]
    requested_seed, resolved_seed = _resolve_seed(request.seed)
    try:
        _require_h3_endpoints()
        if (job_dir / "game_workflow.json").is_file():
            canvas = _h3_canvas(job_dir)
            for path in (first_source, last_source):
                with Image.open(path) as image:
                    if image.width > canvas[0] or image.height > canvas[1]:
                        raise ValueError(f"H3 endpoints must fit {canvas[0]}×{canvas[1]} without scaling. Choose an explicit recorded scale reduction.")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    kind, name = subjects.of(job_dir)
    if subjects.is_body(kind) and subjects.cut_of(job_dir)[1]:  # it comes apart or fades: no whole body to ask for
        kind, name = "object", subjects.noun(kind, name)
    action = request.prompt.strip() or (f"The {subjects.noun(kind, name)} moves smoothly and naturally from the first pose into the last pose, with clear readable intermediate poses." if subjects.is_body(kind)
                                        else f"The {subjects.noun(kind, name)} changes smoothly from the first picture into the last picture.")
    colour = subjects.screen_of(job_dir, first_source)
    effective_prompt = compile_prompt(action, "hold", True, "first_last", request.video_frames, background_hex=colour, kind=kind, name=name)
    if (job_dir / "game_workflow.json").is_file():
        from .game_workflow import load_workflow, structured_prompt
        settings, profile = load_workflow(job_dir)
        effective_prompt = structured_prompt(action, settings, profile.visual_style, "hold", colour, kind, name)
    CANCELLATION_EVENT.clear()
    begin_activity(job_id)
    videos = set(job_dir.glob("generated_videos/*.mp4"))
    try:
        saved, generated_sources = await run_in_threadpool(
            _generate_inbetween,
            job_dir,
            first_source,
            last_source,
            first_item["item_id"],
            effective_prompt,
            resolved_seed,
            request.frame_count,
            request.background_mode,
            request.threshold,
            request.feather,
            video_frames=request.video_frames,
            **({"background_hex": colour} if colour else {}),
        )
    except Exception as exc:
        stopped = CANCELLATION_EVENT.is_set()
        message = "In-between generation cancelled safely." if stopped else str(exc) or type(exc).__name__
        for video in set(job_dir.glob("generated_videos/*.mp4")) - videos:
            message = f"{_sentence(message)} The finished video is kept: Import video can open it from {video}."
        (cancelled_activity if stopped else fail_activity)(message)
        raise HTTPException(400, message) from exc
    complete_activity(f"Generated and inserted {len(generated_sources)} MiniMax H3 in-between frame(s).")
    payload = _curation_payload(job_id, job_dir, saved)
    source_payloads = [source | {"url": f"/jobs/{job_id}/" + source["url"]} for source in generated_sources]
    payload.update(
        {
            "generated_source": source_payloads[0],
            "generated_sources": source_payloads,
            "requested_seed": requested_seed,
            "resolved_seed": str(resolved_seed),
            "effective_prompt": effective_prompt,
            "video_model": "minimax_h3",
        }
    )
    return payload


@app.post("/api/export")
async def export(request: ExportRequest):
    job_dir = JOBS_DIR / request.job_id
    if not job_dir.is_dir():
        raise HTTPException(404, "Job not found.")
    try:
        if request.frames is not None:
            curation = [item.model_dump() for item in request.frames]
        elif request.frame_order is not None:
            current = load_curation(job_dir)
            if any(index < 0 or index >= len(current) for index in request.frame_order):
                raise ValueError("Legacy frame order contains an invalid frame index.")
            selected = [current[index] for index in request.frame_order]
            selected_ids = {item["item_id"] for item in selected}
            curation = [item | {"enabled": True} for item in selected]
            curation.extend(item | {"enabled": False} for item in current if item["item_id"] not in selected_ids)
        else:
            curation = load_curation(job_dir)
        result = await run_in_threadpool(
            rebuild_exports,
            job_dir,
            curation,
            request.columns,
            request.fps,
            request.cell_size,
            request.downscale_mode,
            request.frame_width,
            request.frame_height,
            request.sheet_width,
            request.sheet_height,
        )
    except (ValueError, IndexError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc
    master_frames, saved_curation = job_frame_state(job_dir)
    return {
        "job_id": request.job_id,
        "export": _export_payload(request.job_id, result),
        "frames": [item | {"url": f"/jobs/{request.job_id}/" + item["url"]} for item in master_frames],
        "curation": saved_curation,
    }


@app.get("/api/jobs")
def list_saved_jobs(search: str = "", offset: int = 0, limit: int = 40):
    if offset < 0 or not 1 <= limit <= 100:
        raise HTTPException(422, "Limit must be between 1 and 100.")
    return job_list.listing(JOBS_DIR, search, offset, limit)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job_dir = _job_dir(job_id)
    manifest_path = job_dir / "manifest.json"
    source_path = job_dir / "source.json"
    if not manifest_path.is_file():
        raise HTTPException(404, "Job not found.")
    base = f"/jobs/{job_id}/"
    master_frames, curation = job_frame_state(job_dir)
    generation_path = job_dir / "generation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    export = {
        key: manifest[key]
        for key in ("frame_urls", "sprite_sheet_url", "animation_url", "manifest_url", "frame_count", "columns", "rows", "cell_size", "fps")
    }
    export["downscale_mode"] = manifest.get("downscale_mode", "nearest")
    for key in ("frame_width", "frame_height", "sheet_width", "sheet_height"):
        export[key] = manifest.get(key, manifest["cell_size"] * (
            manifest["columns"] if key == "sheet_width" else manifest["rows"] if key == "sheet_height" else 1))
    export["frame_urls"] = [base + value for value in export["frame_urls"]]
    for key in ("sprite_sheet_url", "animation_url", "manifest_url"):
        export[key] = base + export[key]
    generation = json.loads(generation_path.read_text(encoding="utf-8")) if generation_path.is_file() else {}
    _label_stored_model(generation)
    for key in ("prepared_reference_url", "last_frame_url", "prepared_last_frame_url"):
        if generation.get(key):
            generation[key] = base + generation[key]
    if generation.get("driving_video_url"):
        generation["driving_video_url"] = base + generation["driving_video_url"]
    return {
        "job_id": job_id,
        "source": json.loads(source_path.read_text(encoding="utf-8")) if source_path.is_file() else {},
        "manifest": manifest,
        "calibrated_workflow": (job_dir / "game_workflow.json").is_file(),
        "export_scale_policy": manifest.get("scale_policy", "legacy_contain_fit"),
        "export": export,
        "frames": [item | {"url": base + item["url"]} for item in master_frames],
        "curation": curation,
        "generation": generation,
    }


from .automation import install_automation_routes

install_setup_routes(app, GENERATION_LOCK)
install_automation_routes(app, DATA_DIR, JOBS_DIR, GENERATION_LOCK)
install_game_routes(app, DATA_DIR, JOBS_DIR)


if __name__ == "__main__":
    import sys
    import webbrowser

    from . import local_server

    open_browser = "--no-browser" not in sys.argv
    try:
        claim = local_server.claim()
    except local_server.AlreadyRunning as running:
        print(running, flush=True)
        if running.url and open_browser:
            webbrowser.open(running.url)
        raise SystemExit(0 if running.url else 1)
    except RuntimeError as exc:
        raise SystemExit(str(exc))
    print(f"SpriteTake Studio: {claim.url}\n{claim.note}".strip(), flush=True)
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(claim.url)).start()
    server = claim.server(app)
    app.state.uvicorn_server = server
    server.run(sockets=[claim.socket])
