from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from threading import Lock

from . import comfy_install


ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "data" / "comfy-backend.log"
WORK_DIR = ROOT / "data" / "comfy"  # this process's own input, output and temp: the user's ComfyUI folders stay untouched
HOST = "127.0.0.1"
PORT = 8191
BASE_URL = f"http://{HOST}:{PORT}"
API_URL = f"{BASE_URL}/api"
KEEP_FREE_GB = 2  # of graphics memory: H3 renders took up to four times as long on a completely full 32 GB card
LARGE_CARD_GB = 24  # smaller cards need all of theirs, and ComfyUI keeps a little free by itself
NOT_SET_UP = "ComfyUI is not set up yet. Open Models and choose the folder ComfyUI is installed in."

_lock = Lock()
_process: subprocess.Popen | None = None
_log_handle = None
_closed = False  # SpriteTake Studio is closing: a job that is still finishing must not start ComfyUI again


class ComfyRuntimeError(RuntimeError):
    pass


def port_open() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=0.25):
            return True
    except OSError:
        return False


def server_ready(timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"{API_URL}/system_stats", timeout=timeout) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def _tail_log(lines: int = 30) -> str:
    if not LOG_PATH.is_file():
        return ""
    return "\n".join(LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def launch_command(install: comfy_install.Install) -> list[str]:
    for name in ("input", "output", "temp"):
        (WORK_DIR / name).mkdir(parents=True, exist_ok=True)
    command = [
        str(install.python), str(install.main),
        "--listen", HOST, "--port", str(PORT),
        "--extra-model-paths-config", str(comfy_install.write_paths_file()),
        "--database-url", f"sqlite:///{(ROOT / 'data' / 'comfyui.db').as_posix()}",
        "--input-directory", str(WORK_DIR / "input"),
        "--output-directory", str(WORK_DIR / "output"),
        "--temp-directory", str(WORK_DIR / "temp"),
        "--disable-auto-launch",
    ]
    if sys.platform != "darwin" and comfy_install.gpu():  # faster on NVIDIA cards; renders look the same
        command += ["--fast", "fp16_accumulation"]
        if comfy_install.has_package(install, "sageattention"):  # ComfyUI stops at start-up without it
            command.append("--use-sage-attention")
        if (comfy_install.gpu_gb() or 0) >= LARGE_CARD_GB and comfy_install.has_option(install, "--vram-headroom"):
            command += ["--vram-headroom", str(KEEP_FREE_GB)]
    return command


def ensure_running(timeout: float = 300.0) -> str:
    global _process, _log_handle
    if not _closed and server_ready():
        return BASE_URL

    with _lock:
        if _closed:
            raise ComfyRuntimeError("SpriteTake Studio is closing.")
        if server_ready():
            return BASE_URL
        process = _process
        if process is None or process.poll() is not None:  # else ours is running, only too busy to answer yet
            if port_open():
                if server_ready(timeout=10.0):
                    return BASE_URL
                raise ComfyRuntimeError(f"Port {PORT} is occupied by a service that is not a ready ComfyUI server.")
            install = comfy_install.current()
            if install is None:
                raise ComfyRuntimeError(NOT_SET_UP)

            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            _log_handle = LOG_PATH.open("w", encoding="utf-8")
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            child_env = os.environ.copy()
            child_env["PYTHONUTF8"] = "1"
            process = _process = subprocess.Popen(
                launch_command(install),
                cwd=install.root,
                stdin=subprocess.DEVNULL,
                stdout=_log_handle,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
                env=child_env,
            )

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server_ready():
            return BASE_URL
        if _process is not process:  # stop() was called: cancelling must not wait for the timeout
            raise ComfyRuntimeError("Starting ComfyUI was cancelled.")
        if process.poll() is not None:
            raise ComfyRuntimeError(f"ComfyUI stopped during startup.\n{_tail_log()}")
        time.sleep(0.5)
    raise ComfyRuntimeError(f"ComfyUI did not become ready within {timeout:.0f}s.\n{_tail_log()}")


def get_json(path: str, timeout: float = 60.0) -> dict:
    with urllib.request.urlopen(f"{API_URL}{path}", timeout=timeout) as response:
        return json.load(response)


def object_info(node_name: str | None = None) -> dict:
    """The node types this ComfyUI has, by name; one of them when node_name is given."""
    ensure_running()
    return get_json(f"/object_info/{node_name}" if node_name else "/object_info")


def stop(for_good: bool = False) -> None:
    global _process, _log_handle, _closed
    with _lock:
        _closed = _closed or for_good
        process = _process
        _process = None
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    if _log_handle is not None:
        _log_handle.close()
        _log_handle = None


atexit.register(stop)
