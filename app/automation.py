"""Backend-owned asynchronous jobs; renders survive MCP client disconnects."""
from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import File, Form, HTTPException, UploadFile
from pydantic import ValidationError

from . import unfinished
from .mcp_models import AnimationOptions, ImportOptions, SheetOptions


def install_automation_routes(app, data_dir: Path, jobs_dir: Path, generation_lock) -> None:
    task_root = data_dir / "automation"
    task_root.mkdir(parents=True, exist_ok=True)
    running: dict[str, asyncio.Task] = {}
    app.state.automation_tasks = running  # Strong references until completion.

    def interrupted(record: dict) -> None:
        advice = "Submit a new task."
        if record["kind"] in {"animate", "import", "finish"} and (jobs_dir / (record.get("job_id") or "-") / "manifest.json").is_file():
            advice = "Its animation is finished all the same: read it with get_sprite_job. Only the sheet layout may be missing; export_sprite_sheet makes that."
        elif record["kind"] in {"animate", "guided", "cross_clip", "finish"}:
            advice = ("Look in list_sprite_jobs first. A new entry under \"jobs\" is the finished animation. An entry under \"unfinished\" "
                      "is its video: make the frames with finish_sprite_render. Submit a new task only when it is in neither.")
        record.update(status="interrupted", error="SpriteTake Studio closed before this task was completed. " + advice)

    def write(record: dict) -> None:
        path = task_root / record["task_id"] / "task.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(temporary, path)

    def read(task_id: str) -> dict:
        if not re.fullmatch(r"[a-f0-9]{16}", task_id):
            raise HTTPException(400, "Invalid task ID.")
        path = task_root / task_id / "task.json"
        if not path.is_file():
            raise HTTPException(404, "Task not found.")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["status"] in {"queued", "running"} and task_id not in running:
            interrupted(record)
            write(record)
        return record

    def check(response: httpx.Response, record: dict, sheet: SheetOptions | None = None) -> None:
        if response.is_error:
            answer = response.json()
            if kept := answer.get("unfinished_job_id"):  # its video is there: finish it instead of rendering again
                record["unfinished_job_id"] = kept
                if sheet:
                    with suppress(OSError):
                        unfinished.note(jobs_dir / kept, sheet=sheet.model_dump())
            raise RuntimeError(answer.get("detail", response.text))

    async def run(record: dict, media: Path, name: str, endpoint: str, field: str, options: dict, sheet: SheetOptions, last_media: Path | None = None):
        record["status"] = "running"
        write(record)
        try:
            # Dispatch through existing routes so validation, GPU locking and job
            # metadata are identical to the UI. Only the HTTP submission is short.
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://sprite-studio", timeout=None) as client:
                with ExitStack() as stack:
                    files = {field: (name, stack.enter_context(media.open("rb")))}
                    if last_media:
                        files["last_frame"] = (last_media.name, stack.enter_context(last_media.open("rb")))
                    response = await client.post(endpoint, data=options, files=files)
                check(response, record, sheet)
                result = response.json()
                record["job_id"] = result["job_id"]
                write(record)
                response = await client.post("/api/export", json={"job_id": result["job_id"], **sheet.model_dump()})
                check(response, record)
                record.update(status="completed", result=result | response.json())
        except asyncio.CancelledError:
            interrupted(record)
            raise
        except Exception as exc:
            record.update(status="failed", error=str(exc))
        finally:
            record["finished_at"] = datetime.now(timezone.utc).isoformat()
            write(record)
            media.unlink(missing_ok=True)
            if last_media:
                last_media.unlink(missing_ok=True)

    async def submit(upload: UploadFile, action: str | None, options_text: str, sheet_text: str, importing: bool, last_upload: UploadFile | None = None):
        try:
            options = (ImportOptions if importing else AnimationOptions).model_validate_json(options_text)
            sheet = SheetOptions.model_validate_json(sheet_text)
            sheet.check_layout(options.frame_count)
            if not importing and ((options.conditioning_mode == "first_last") != (last_upload is not None)):
                raise ValueError("first_last requires a last_frame upload; other conditioning modes do not accept it.")
        except (ValidationError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        if not importing and (not action or not action.strip() or len(action) > 2000):
            raise HTTPException(422, "Action must contain between 1 and 2000 characters.")
        suffix = Path(upload.filename or "").suffix.lower()
        supported = {".mp4", ".webm", ".mov", ".gif"} if importing else {".png", ".jpg", ".jpeg", ".webp"}
        if suffix not in supported:
            raise HTTPException(422, "Unsupported media type: " + ", ".join(sorted(supported)))
        if last_upload and Path(last_upload.filename or "").suffix.lower() not in supported:
            raise HTTPException(422, "Last frame must be PNG, JPEG or WebP.")
        if running or generation_lock.locked():
            raise HTTPException(409, "Another SpriteTake Studio task or local generation is running. Retry after it completes.")
        task_id = uuid.uuid4().hex[:16]
        directory = task_root / task_id
        directory.mkdir()
        media = directory / f"input{suffix}"
        last_media = directory / ("last"+Path(last_upload.filename).suffix.lower()) if last_upload else None
        record = {"task_id": task_id, "status": "queued", "kind": "import" if importing else "animate",
                  "created_at": datetime.now(timezone.utc).isoformat()}
        # Reserve before yielding while copying the upload.
        running[task_id] = asyncio.current_task()
        try:
            limit = (256 if importing else 32) * 1024 * 1024
            size = 0
            with media.open("wb") as stream:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"Media exceeds {limit // (1024 * 1024)} MiB.")
                    stream.write(chunk)
            if not size:
                raise HTTPException(422, "Media is empty.")
            if last_upload:
                last_size = 0
                with last_media.open("wb") as stream:
                    while chunk := await last_upload.read(1024*1024):
                        last_size += len(chunk)
                        if last_size > 32*1024*1024:
                            raise HTTPException(413, "Last frame exceeds 32 MiB.")
                        stream.write(chunk)
                if not last_size:
                    raise HTTPException(422, "Last frame is empty.")
            data = options.model_dump(exclude_none=True)
            if options.workflow is None:
                data.pop("workflow", None)
            else:
                data["workflow"] = options.workflow.model_dump_json()
            data.update(columns=min(sheet.columns, 16), cell_size=256, fps=sheet.fps)
            if not importing:
                data["action"] = action
            # httpx serializes booleans as lower-case strings for FastAPI forms.
            write(record)
            task = asyncio.create_task(run(record, media, Path(upload.filename).name, "/api/process" if importing else "/api/generate",
                                           "video" if importing else "reference", data, sheet, last_media))
            running[task_id] = task
            task.add_done_callback(lambda _: running.pop(task_id, None))
            return record.copy()
        except BaseException:
            running.pop(task_id, None)
            media.unlink(missing_ok=True)
            if last_media:
                last_media.unlink(missing_ok=True)
            raise

    @app.post("/api/automation/animate")
    async def animate(reference: UploadFile = File(...), action: str = Form(...),
                      options: str = Form("{}"), sheet: str = Form("{}"), last_frame: UploadFile | None = File(None)):
        return await submit(reference, action, options, sheet, False, last_frame)

    @app.post("/api/automation/import")
    async def import_video(video: UploadFile = File(...), options: str = Form("{}"), sheet: str = Form("{}")):
        return await submit(video, None, options, sheet, True)

    @app.get("/api/automation/tasks/{task_id}")
    async def get_task(task_id: str):
        record = read(task_id)
        if record["status"] == "running" and record["kind"] == "animate":
            from .activity import snapshot
            record = record | {"activity": snapshot()}
        return record

    @app.get("/api/automation/jobs")
    async def list_jobs(limit: int = 20):
        if not 1 <= limit <= 100:
            raise HTTPException(422, "Limit must be between 1 and 100.")
        manifests = sorted((p for p in jobs_dir.glob("*/manifest.json") if re.fullmatch(r"[a-f0-9]{12}", p.parent.name)),
                           key=lambda p: p.stat().st_mtime, reverse=True)
        return {"jobs": [{"job_id": p.parent.name, "modified_at": p.stat().st_mtime} for p in manifests[:limit]],
                "unfinished": unfinished.waiting(jobs_dir)[:limit]}

    @app.post("/api/automation/operation")
    async def operation(request: dict):
        """Backend-owned wrappers around existing long-running endpoints."""
        kind = request.get("kind")
        arguments = request.get("arguments", {})
        if not isinstance(arguments, dict):
            raise HTTPException(422, "arguments must be an object.")
        job_id = request.get("job_id", "")
        if kind == "inbetween":
            if not re.fullmatch(r"[a-f0-9]{12}", job_id):
                raise HTTPException(422, "Invalid job ID.")
            endpoint = f"/api/jobs/{job_id}/inbetween"
        elif kind == "cross_clip":
            endpoint = "/api/game/transitions"
        elif kind == "game_export":
            if not re.fullmatch(r"[a-f0-9]{12}", job_id):
                raise HTTPException(422, "Invalid job ID.")
            endpoint = f"/api/game/jobs/{job_id}/export"
        elif kind == "finish":
            if not re.fullmatch(r"[a-f0-9]{12}", job_id):
                raise HTTPException(422, "Invalid job ID.")
            endpoint = f"/api/unfinished/{job_id}"
        elif kind == "guided":
            endpoint = "/api/generate-guided"
        else:
            raise HTTPException(422, "Supported operations: guided, inbetween, cross_clip, game_export, finish.")
        if running or generation_lock.locked():
            raise HTTPException(409, "Another task or local generation is running.")
        paths = {}
        if kind == "guided":
            allowed = {"action", "seed", "video_frames", "frame_count", "columns", "cell_size", "fps", "background_mode",
                       "threshold", "feather", "position_lock", "enhance_prompt", "seamless_loop", "downscale_mode", "workflow",
                       "subject", "subject_name", "room"}
            if set(arguments)-allowed:
                raise HTTPException(422, "Unsupported guided settings: "+", ".join(sorted(set(arguments)-allowed)))
            for field, key in [("reference", "image_path"), ("driving_video", "video_path")]:
                path = Path(request.get(key, "")).expanduser().resolve()
                if not path.is_file() or path.stat().st_size > (32 if field == "reference" else 256)*1024*1024:
                    raise HTTPException(422, "Provide a valid local image_path and video_path within media limits.")
                paths[field] = path
            if isinstance(arguments.get("workflow"), dict):
                arguments["workflow"] = json.dumps(arguments["workflow"])
        task_id = uuid.uuid4().hex[:16]
        record = {"task_id": task_id, "status": "queued", "kind": kind, "job_id": job_id or None,
                  "created_at": datetime.now(timezone.utc).isoformat(), "settings": request}
        (task_root / task_id).mkdir()

        sheet = unfinished.read(jobs_dir / job_id).get("sheet") if kind == "finish" else None

        async def execute():
            record["status"] = "running"
            write(record)
            try:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://sprite-studio", timeout=None) as client:
                    with ExitStack() as stack:
                        if paths:
                            files = {field: (path.name, stack.enter_context(path.open("rb"))) for field, path in paths.items()}
                            response = await client.post(endpoint, data=arguments, files=files)
                        else:
                            response = await client.post(endpoint, json=arguments)
                    check(response, record)
                    result = response.json()
                    if sheet:  # the layout asked for when the render began
                        response = await client.post("/api/export", json={"job_id": job_id, **sheet})
                        result |= response.json() if response.is_success else {"sheet_error":
                            f"The frames are made, but not in the sheet layout first asked for: {response.json().get('detail')} Use export_sprite_sheet."}
                    record.update(status="completed", result=result, job_id=result.get("job_id", job_id))
            except asyncio.CancelledError:
                interrupted(record)
                raise
            except Exception as exc:
                record.update(status="failed", error=str(exc))
            finally:
                record["finished_at"] = datetime.now(timezone.utc).isoformat()
                write(record)
        write(record)
        task = asyncio.create_task(execute())
        running[task_id] = task
        task.add_done_callback(lambda _: running.pop(task_id, None))
        return record.copy()
