from __future__ import annotations

import hashlib
import http.client
import json
import mimetypes
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from .comfy_install import localise
from .comfy_runtime import API_URL, WORK_DIR, ensure_running
from .unfinished import patiently


class ComfyJobError(RuntimeError):
    pass


def _request_json(path: str, payload: dict | None = None, timeout: float = 60.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        f"{API_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise ComfyJobError(f"ComfyUI returned HTTP {exc.code}: {body}") from exc


def upload_image(path: Path) -> str:
    """Send an image or clip to ComfyUI's input folder; returns the name to use in a workflow.
    The name carries a hash of the content: jobs all call theirs prepared_reference.png."""
    ensure_running()
    content = path.read_bytes()
    name = f"{hashlib.sha256(content).hexdigest()[:16]}_{path.name}"
    boundary = f"----SpriteStudio{uuid.uuid4().hex}"
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + content + (
        f"\r\n--{boundary}\r\n"
        'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
        "true\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{API_URL}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    subfolder = result.get("subfolder", "")
    return f"{subfolder}/{result['name']}".lstrip("/")


def queue_prompt(workflow: dict) -> str:
    ensure_running()
    result = _request_json("/prompt", {"prompt": localise(workflow), "client_id": uuid.uuid4().hex})
    if "prompt_id" not in result:
        raise ComfyJobError(f"ComfyUI rejected the workflow: {result}")
    return str(result["prompt_id"])


def free_memory(timeout: float = 120.0) -> None:
    """Ask the private Comfy backend to unload the current model before the next stage."""
    ensure_running()
    data = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
    request = urllib.request.Request(
        f"{API_URL}/free",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise ComfyJobError(f"ComfyUI could not unload its models: HTTP {exc.code}: {body}") from exc


def wait_for_prompt(prompt_id: str, timeout: float = 3600.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        history = _request_json(f"/history/{prompt_id}", timeout=30)
        if prompt_id in history:
            job = history[prompt_id]
            status = job.get("status", {})
            if status.get("status_str") == "error" or not status.get("completed", True):
                messages = status.get("messages", [])
                raise ComfyJobError(f"ComfyUI generation failed: {messages[-1] if messages else status}")
            return job
        time.sleep(1.0)
    raise ComfyJobError(f"ComfyUI generation timed out after {timeout / 60:.0f} minutes.")


def _find_video(value: Any) -> dict | None:
    """The saved video, or a previewed one when the workflow saves none."""
    return _first_video(value, saved=True) or _first_video(value, saved=False)


def _first_video(value: Any, saved: bool) -> dict | None:
    if isinstance(value, dict):
        filename = str(value.get("filename", ""))
        if filename.lower().endswith((".mp4", ".webm", ".mov", ".gif")) and (not saved or value.get("type", "output") == "output"):
            return value
        for child in value.values():
            found = _first_video(child, saved)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _first_video(child, saved)
            if found:
                return found
    return None


def _find_image(value: Any) -> dict | None:
    if isinstance(value, dict):
        filename = str(value.get("filename", ""))
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            return value
        for child in value.values():
            found = _find_image(child)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_image(child)
            if found:
                return found
    return None


def download_generated_video(history_job: dict, destination: Path) -> Path:
    descriptor = _find_video(history_job.get("outputs", {}))
    if descriptor is None:
        raise ComfyJobError("ComfyUI completed but did not report a generated video file.")
    query = urllib.parse.urlencode(
        {
            "filename": descriptor["filename"],
            "subfolder": descriptor.get("subfolder", ""),
            "type": descriptor.get("type", "output"),
        }
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")  # a half-copied video must not pass for a finished one
    try:
        with urllib.request.urlopen(f"{API_URL}/view?{query}", timeout=300) as response:
            part.write_bytes(response.read())
        patiently(lambda: os.replace(part, destination))  # a virus scanner looks into every new file
    except (OSError, http.client.HTTPException) as exc:
        with suppress(OSError):
            part.unlink(missing_ok=True)
        folder = WORK_DIR / descriptor.get("type", "output") / descriptor.get("subfolder", "")
        raise ComfyJobError(f"The video was made but could not be copied ({exc}). It is still in {folder} as {descriptor['filename']}.") from exc
    return destination


def download_generated_image(history_job: dict, destination: Path) -> Path:
    descriptor = _find_image(history_job.get("outputs", {}))
    if descriptor is None:
        raise ComfyJobError("ComfyUI completed but did not report a generated image file.")
    query = urllib.parse.urlencode(
        {
            "filename": descriptor["filename"],
            "subfolder": descriptor.get("subfolder", ""),
            "type": descriptor.get("type", "output"),
        }
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{API_URL}/view?{query}", timeout=300) as response:
        destination.write_bytes(response.read())
    return destination
