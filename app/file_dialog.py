"""The computer's own dialog for choosing a folder or a file.

A web page cannot learn the full path of something its visitor picks, so SpriteTake Studio opens the dialog
itself: through its window when it has one, else in a small helper process on the same computer."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path


class Unavailable(RuntimeError):
    """This computer offers no dialog; the path has to be typed."""


class Busy(RuntimeError):
    """A dialog is open already."""


_open = threading.Lock()
_helper: subprocess.Popen | None = None

# Runs in its own process: Tk needs a main thread, and the server's is taken.
_TK = """
import json, sys
import tkinter
from tkinter import filedialog
ask = json.loads(sys.argv[1])
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)  # else it opens behind the browser
options = {"parent": root, "title": ask["title"], "initialdir": ask["start"] or None}
path = filedialog.askdirectory(mustexist=True, **options) if ask["kind"] == "folder" else filedialog.askopenfilename(**options)
sys.stdout.buffer.write(json.dumps(path or None).encode("ascii"))
"""
_OSASCRIPT = """
on run {askFor, headingText, startPath}
  activate
  if askFor is "folder" then
    if startPath is "" then return POSIX path of (choose folder with prompt headingText)
    return POSIX path of (choose folder with prompt headingText default location (POSIX file startPath))
  end if
  if startPath is "" then return POSIX path of (choose file with prompt headingText)
  return POSIX path of (choose file with prompt headingText default location (POSIX file startPath))
end run
"""
_CANCELLED = "(-128)"  # AppleScript's error number for the Cancel button


def nearest_folder(start: str | None) -> str:
    """Where to open: the given folder or the closest one above it that exists, or "" for the system's choice."""
    text = (start or "").strip().strip('"')
    if not text or text.startswith(("\\\\", "//")):  # a network address can hang for a minute
        return ""
    try:
        path = Path(text).expanduser()
        if not path.is_absolute():
            return ""
        return next((str(p) for p in (path, *path.parents) if p.is_dir()), "")
    except (OSError, RuntimeError, ValueError):
        return ""


def _run(command: list[str]) -> tuple[int, str, str]:
    """Exit code, answer and error text of the dialog's process."""
    global _helper
    _helper = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        out, errors = (stream.decode("utf-8", errors="replace").rstrip("\r\n") for stream in _helper.communicate())
        return _helper.returncode, out, errors
    finally:
        _helper = None


def _tk(kind: str, title: str, start: str) -> str | None:
    code, out, _ = _run([sys.executable, "-c", _TK, json.dumps({"kind": kind, "title": title, "start": start})])
    if code != 0 or not out:
        raise Unavailable
    return json.loads(out)


def _system(kind: str, title: str, start: str) -> str | None:
    if sys.platform == "darwin":
        code, out, errors = _run(["osascript", "-e", _OSASCRIPT, kind, title, start])
        if code != 0 and _CANCELLED not in errors:
            raise Unavailable(errors)
        return out if code == 0 and out else None
    if os.name != "nt":
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise Unavailable
        command = None
        if tool := shutil.which("zenity"):
            command = [tool, "--file-selection", f"--title={title}"] + (["--directory"] if kind == "folder" else []) + ([f"--filename={start}/"] if start else [])
        elif tool := shutil.which("kdialog"):
            command = [tool, "--title", title, "--getexistingdirectory" if kind == "folder" else "--getopenfilename", start or str(Path.home())]
        if command:
            code, out, errors = _run(command)
            # 1 = cancelled, but also what GTK ends with when it cannot reach the screen
            if code not in (0, 1) or (code == 1 and "open" in errors.lower() and "display" in errors.lower()):
                raise Unavailable(errors)
            return out or None
    return _tk(kind, title, start)


def choose(kind: str, title: str, start: str | None = None, window=None) -> str | None:
    """The chosen path, or None when the user cancels. `window` is SpriteTake Studio's own dialog, if it has a window."""
    if not _open.acquire(blocking=False):
        raise Busy
    try:
        folder = nearest_folder(start)
        chosen = window(kind, title, folder) if window else _system(kind, title, folder)
        return str(Path(chosen)) if chosen else None
    except OSError as exc:
        raise Unavailable from exc
    finally:
        _open.release()


def close() -> None:
    """SpriteTake Studio is closing: an open dialog must not keep the server waiting."""
    helper = _helper
    if helper is not None and helper.poll() is None:
        helper.terminate()
