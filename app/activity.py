from __future__ import annotations

import re
import threading
import zlib
from collections import deque
from datetime import datetime

from .comfy_runtime import LOG_PATH


_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|$))")
_H3_STEP_RE = re.compile(r"(?<!\d)(\d+)\s*/\s*4(?!\d)")
_STEP_RE = re.compile(r"(?<!\d)(\d+)\s*/\s*(\d+)\s*\[")  # any sampler's progress bar: "7/20 [00:31<..."
PROGRESS_UNITS = 7  # preparation, four H3 sampling steps, decode, sprite processing
_lock = threading.Lock()
_events: deque[dict] = deque(maxlen=100)
_event_sequence = 0
_state = {
    "active": False,
    "stage": "idle",
    "message": "No generation is running.",
    "job_id": None,
    "prompt_id": None,
    "progress_current": 0,
    "progress_total": PROGRESS_UNITS,
    "progress_log_offset": None,
    "four_steps": True,
}


def _event(message: str, level: str = "info") -> None:
    global _event_sequence
    _event_sequence += 1
    timestamp = datetime.now().strftime("%H:%M:%S")
    _events.append(
        {
            "id": f"app-{_event_sequence}",
            "timestamp": timestamp,
            "level": level,
            "source": "sprite-studio",
            "message": message,
        }
    )


def begin(job_id: str, four_steps: bool = True) -> None:
    """four_steps: H3 Turbo's sampler; other models report however many steps their workflow takes."""
    with _lock:
        _events.clear()
        _state.update(
            active=True,
            stage="preparing",
            message="Preparing the local generation job.",
            job_id=job_id,
            prompt_id=None,
            progress_current=0,
            progress_log_offset=None,
            four_steps=four_steps,
        )
        _event(f"Job {job_id} created.")


def update(stage: str, message: str, prompt_id: str | None = None) -> None:
    with _lock:
        _state.update(stage=stage, message=message)
        if prompt_id is not None:
            _state["prompt_id"] = prompt_id
        # Capture before the prompt is queued so even a very fast first
        # sampler step cannot land before our per-job log window.
        if stage in {"building", "generating"} and _state.get("progress_log_offset") is None:
            try:
                _state["progress_log_offset"] = LOG_PATH.stat().st_size
            except OSError:
                _state["progress_log_offset"] = 0
        _event(message)


def complete(message: str) -> None:
    with _lock:
        _state.update(active=False, stage="complete", message=message, progress_current=_state["progress_total"])
        _event(message)


def fail(message: str) -> None:
    with _lock:
        _state.update(active=False, stage="error", message=message)
        _event(message, "error")


def cancelled(message: str = "Generation cancelled.") -> None:
    with _lock:
        _state.update(active=False, stage="cancelled", message=message)
        _event(message)


def _line_level(line: str) -> str:
    lowered = line.lower()
    if "[error]" in lowered or "traceback" in lowered or "exception" in lowered:
        return "error"
    if "[warning]" in lowered or "warning:" in lowered or "warn" in lowered:
        return "warning"
    return "info"


def _backend_tail(line_count: int = 70) -> list[dict]:
    if not LOG_PATH.is_file():
        return []
    try:
        text = LOG_PATH.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    cleaned = _ANSI_RE.sub("", text).replace("\r", "\n")
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    filtered: list[str] = []
    skipping_socket_reset = False
    for line in lines:
        if "Exception in callback _ProactorBasePipeTransport._call_connection_lost" in line:
            skipping_socket_reset = True
            continue
        if skipping_socket_reset:
            if line.startswith("[INFO]"):
                skipping_socket_reset = False
            elif line.startswith("[ERROR]"):
                skipping_socket_reset = "_ProactorBasePipeTransport" in line
                if skipping_socket_reset:
                    continue
            else:
                continue
        filtered.append(line)
    entries: list[dict] = []
    occurrences: dict[int, int] = {}
    for line in filtered[-line_count:]:
        digest = zlib.crc32(line.encode("utf-8"))
        occurrence = occurrences.get(digest, 0)
        occurrences[digest] = occurrence + 1
        entries.append(
            {
                "id": f"comfy-{digest:08x}-{occurrence}",
                "timestamp": "",
                "level": _line_level(line),
                "source": "comfy",
                "message": line,
            }
        )
    return entries


def h3_sampling_progress(text: str) -> int:
    """Read H3 Turbo's four sampling iterations from the private Comfy log."""
    cleaned = _ANSI_RE.sub("", text).replace("\r", "\n")
    values = [int(step) for step in _H3_STEP_RE.findall(cleaned)]
    if values:
        return min(4, max(values))
    lowered = cleaned.lower()
    if "prompt executed" in lowered or "generation complete" in lowered:
        return 4
    return 0


def sampling_progress(text: str) -> int:
    """Any sampler's progress as quarters, 0 to 4."""
    bars = [(int(done), int(total)) for done, total in _STEP_RE.findall(_ANSI_RE.sub("", text)) if int(total) > 1]
    if bars:
        return int(4 * max(min(1.0, done / total) for done, total in bars))
    return 4 if "prompt executed" in text.lower() else 0


def h3_phase_progress(stage: str, sampling_steps: int) -> int:
    """Map preparation + four samples + decode/processing onto seven units."""
    if stage in {"downloading_output", "processing"}:
        return 6
    if stage == "generating":
        return 1 + min(4, max(0, int(sampling_steps)))
    if stage in {"preparing", "preparing_reference", "preparing_guide", "backend_startup", "uploading", "unloading", "building"}:
        return 1
    return 0


def _progress_since(offset: int | None, four_steps: bool = True) -> int:
    if offset is None or not LOG_PATH.is_file():
        return 0
    try:
        size = LOG_PATH.stat().st_size
        with LOG_PATH.open("rb") as source:
            source.seek(offset if 0 <= offset <= size else 0)
            text = source.read().decode("utf-8", errors="replace")
    except OSError:
        return 0
    return h3_sampling_progress(text) if four_steps else sampling_progress(text)


def snapshot() -> dict:
    with _lock:
        state = dict(_state)
        events = list(_events)
    backend = _backend_tail()
    if state["active"]:
        state["progress_current"] = h3_phase_progress(state.get("stage", "preparing"),
                                                      _progress_since(state.get("progress_log_offset"), state["four_steps"]))
    state["events"] = events
    state["backend_log"] = backend
    state["entries"] = events + backend
    return state
