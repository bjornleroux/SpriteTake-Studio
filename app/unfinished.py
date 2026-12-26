"""Finished videos whose frames were never made.

A render takes minutes and the steps after it can still fail: background removal, a full disk, a cancel,
the app closing. So how to finish a render is written down before it starts (unfinished.json in the job's
folder) and is only removed once the frames are there. A folder that holds both this file and its video
can be finished at any time without rendering again."""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path

from . import job_list

RECORD = "unfinished.json"
VIDEO = "source.mp4"
FRAME_FOLDERS = ("source_frames", "master_frames", "generated_frames", "generated_sources")
_lock = threading.Lock()
_busy: set[Path] = set()  # being rendered or finished right now, so not to be offered, finished or deleted
_errors: dict[Path, str] = {}  # what went wrong last, for when the disk is too full to write it down


def _write(job_dir: Path, record: dict) -> None:
    temporary = job_dir / f".{RECORD}.{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(temporary, job_dir / RECORD)
    finally:
        temporary.unlink(missing_ok=True)


def read(job_dir: Path) -> dict:
    try:
        record = json.loads((job_dir / RECORD).read_text(encoding="utf-8"))
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


def patiently(action) -> None:
    """Windows refuses while another program has the file open, often only for a moment."""
    for attempt in range(8):
        try:
            return action()
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.25)


def _video(job_dir: Path) -> Path | None:
    """A transition's video arrives in generated_videos, beside the pictures of the two clips it joins."""
    if (job_dir / VIDEO).is_file():
        return job_dir / VIDEO
    return next(job_dir.glob("generated_videos/*.mp4"), None)


def settle(job_dir: Path) -> None:
    """Put a transition's video where every other render has it. It opens as an animation of its own, without
    the calibration that placed the two clips. Only renames, which a full disk cannot stop."""
    video = _video(job_dir)
    if video and video.name != VIDEO:
        with suppress(FileNotFoundError):
            os.replace(job_dir / "game_workflow.json", job_dir / "transition_workflow.json")
        os.replace(video, job_dir / VIDEO)


def start(job_dir: Path) -> bool:
    """Take the job; False when something else is working on it. done(), keep() or give_back() returns it."""
    with _lock:
        if job_dir in _busy:
            return False
        _busy.add(job_dir)
        return True


def give_back(job_dir: Path) -> None:
    with _lock:
        _busy.discard(job_dir)


def note(job_dir: Path, **parts: dict) -> None:
    """Add to the record. settings: process_video's arguments; generation: what generation.json will say."""
    record = read(job_dir)
    _write(job_dir, record | {name: value | record.get(name, {}) for name, value in parts.items()})


def done(job_dir: Path) -> None:
    with suppress(OSError):  # a job that has its frames is not offered, record or no record
        (job_dir / RECORD).unlink(missing_ok=True)
    give_back(job_dir)


def keep(job_dir: Path, error: str) -> bool:
    """After a failure: True when the video had arrived and so stays; False when there is nothing to keep."""
    try:
        if not _video(job_dir):
            return False
        with suppress(OSError):
            settle(job_dir)
        _errors[job_dir] = error
        with suppress(OSError):  # a full disk is one of the reasons to be here
            _write(job_dir, read(job_dir) | {"error": error})
        with suppress(OSError):  # the very last step can fail too; with a manifest the job would pass for a finished one
            patiently(lambda: (job_dir / "manifest.json").unlink(missing_ok=True))
        return True
    finally:
        give_back(job_dir)


def _can_finish(job_dir: Path) -> bool:
    return bool(_video(job_dir) and not (job_dir / "manifest.json").is_file() and read(job_dir).get("settings"))


def is_waiting(job_dir: Path) -> bool:
    with _lock:
        if job_dir in _busy:
            return False
    return _can_finish(job_dir)


def take(job_dir: Path) -> bool:
    """Take a waiting job, to finish or delete it; False when it is not waiting (any more)."""
    if not start(job_dir):
        return False
    if _can_finish(job_dir):
        return True
    give_back(job_dir)
    return False


def waiting(jobs_dir: Path) -> list[dict]:
    """The videos to offer, newest first."""
    found = []
    for path in jobs_dir.glob(f"*/{RECORD}"):
        folder = path.parent
        if not job_list.JOB_ID.fullmatch(folder.name) or not is_waiting(folder):
            continue
        record = read(folder)
        with suppress(OSError):  # before anyone plays it: Windows does not move a video that is open
            settle(folder)
        try:
            made_at = (folder / VIDEO).stat().st_mtime
        except OSError:
            continue  # deleted a moment ago
        found.append({"job_id": folder.name, "title": job_list.asked_for(record.get("generation") or {}), "made_at": made_at,
                      "error": _errors.get(folder) or record.get("error"), "video_url": f"/jobs/{folder.name}/{VIDEO}",
                      "background_mode": record["settings"].get("background_mode"), "frame_count": record["settings"].get("frame_count")})
    return sorted(found, key=lambda item: item["made_at"], reverse=True)


def clear_frames(job_dir: Path) -> None:
    """Remove what a failed try left, so that its frames do not mix with the new ones."""
    for name in FRAME_FOLDERS:
        shutil.rmtree(job_dir / name, ignore_errors=True)


def discard(job_dir: Path) -> None:
    """Delete the whole job. Moved aside first: when Windows still has the video open, nothing is half deleted."""
    aside = job_dir.with_name(f".deleted-{job_dir.name}-{uuid.uuid4().hex[:6]}")
    patiently(lambda: job_dir.rename(aside))
    shutil.rmtree(aside, ignore_errors=True)
