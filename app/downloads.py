"""Download model files into the user's ComfyUI models folder, one at a time.

Rules: only files a pack lists, only after the user accepted their licences, never over an existing
file, and nothing is deleted except this module's own unfinished .part files that fail their check.
A download resumes where it stopped. A file gets its real name only once its size and SHA-256 match."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from . import comfy_install
from .packs import PackFile

CHUNK = 4 * 1024 * 1024
RETRIES = 5
SPARE_BYTES = 2 * 1024 ** 3  # left free on the disk after a download
HEADERS = {"User-Agent": "sprite-studio-model-downloader", "Accept-Encoding": "identity"}
ALLOW_HTTP = False  # tests only


class DownloadError(RuntimeError):
    """Written for the user. `final` errors are not retried."""

    def __init__(self, message: str, final: bool = True):
        super().__init__(message)
        self.final = final


class Cancelled(Exception):
    pass


@dataclass
class Item:
    name: str
    folder: str
    url: str
    size: int | None
    sha256: str | None
    root: str
    status: str = "waiting"  # waiting, downloading, checking, done, failed, cancelled
    received: int = 0
    error: str | None = None


_lock = threading.Lock()
_items: list[Item] = []
_worker: threading.Thread | None = None
_stop = threading.Event()
_speed = 0.0


class _HttpsRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_url(url: str) -> None:
    if urllib.parse.urlparse(url).scheme != "https" and not ALLOW_HTTP:
        raise DownloadError("The link does not use a secure connection.")


def _open(url: str, headers: dict | None = None, method: str = "GET"):
    _check_url(url)
    request = urllib.request.Request(url, headers=HEADERS | (headers or {}), method=method)
    try:
        return urllib.request.build_opener(_HttpsRedirects).open(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403}:
            raise DownloadError("The site wants you to sign in or accept its terms first. Open the link in your browser and save the file there.") from exc
        if exc.code == 404:
            raise DownloadError("The file is no longer at this link.") from exc
        raise DownloadError(f"The site answered with error {exc.code}.", final=exc.code not in {408, 416, 429, 500, 502, 503, 504}) from exc


def lookup(url: str) -> tuple[int | None, str | None]:
    """Size and SHA-256 that Hugging Face publishes for a file; (size, None) for other sites."""
    class Stay(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    _check_url(url)
    request = urllib.request.Request(url, headers=HEADERS, method="HEAD")
    try:
        response = urllib.request.build_opener(Stay).open(request, timeout=20)
    except urllib.error.HTTPError as exc:
        response = exc  # Hugging Face answers with a redirect that already carries both
    except OSError:
        return None, None
    headers = response.headers
    tag = (headers.get("X-Linked-Etag") or "").strip('"')
    if headers.get("X-Linked-Size"):
        return int(headers["X-Linked-Size"]), tag if re.fullmatch(r"[0-9a-f]{64}", tag) else None
    if getattr(response, "status", None) == 200 and headers.get("Content-Length"):
        return int(headers["Content-Length"]), None
    return None, None


def _paths(item: Item) -> tuple[Path, Path, Path]:
    target = Path(item.root) / item.folder / item.name
    return target, target.with_name(target.name + ".part"), target.with_name(target.name + ".part.json")


def _fetch(item: Item) -> None:
    global _speed
    target, part, note = _paths(item)
    if target.exists():
        item.status, item.received = "done", target.stat().st_size
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    # A .part is only continued when it is known to be the start of this same file.
    source = {"url": item.url, "sha256": item.sha256, "size": item.size}
    try:
        same = json.loads(note.read_text(encoding="utf-8")) == source
    except (OSError, ValueError):
        same = False
    if part.exists() and not same:
        if not note.exists():
            raise DownloadError(f"{part.name} is already in {part.parent} and SpriteTake Studio did not make it. Move it away first.")
        part.unlink()
    note.write_text(json.dumps(source), encoding="utf-8")
    digest = hashlib.sha256()
    item.received = 0
    if part.exists():
        item.status = "checking"
        with part.open("rb") as stream:
            while chunk := stream.read(CHUNK):
                _raise_if_stopped()
                digest.update(chunk)
                item.received += len(chunk)
    if item.size and item.received > item.size:
        part.unlink()
        raise DownloadError("The unfinished file was longer than expected, so it was removed. Try again.", final=False)
    item.status = "downloading"
    if not item.size or item.received < item.size:
        with _open(item.url, {"Range": f"bytes={item.received}-"} if item.received else None) as response:
            if item.received and response.status != 206:  # the site cannot resume: start this file again
                digest, item.received = hashlib.sha256(), 0
            expected = response.headers.get("Content-Length")
            if item.size is None and expected:
                item.size = item.received + int(expected)
            _check_space(item, target.parent)
            clock, counted = time.monotonic(), 0
            with part.open("ab" if item.received else "wb") as out:
                while chunk := response.read(CHUNK):
                    _raise_if_stopped()
                    out.write(chunk)
                    digest.update(chunk)
                    item.received += len(chunk)
                    counted += len(chunk)
                    if item.size and item.received > item.size:
                        raise DownloadError("The site sent more data than the file should have.")
                    if (elapsed := time.monotonic() - clock) >= 2:
                        _speed, clock, counted = counted / elapsed, time.monotonic(), 0
    if item.size and item.received != item.size:
        raise DownloadError("The connection closed before the file was complete.", final=False)
    if item.sha256 and digest.hexdigest() != item.sha256:
        part.unlink()
        note.unlink(missing_ok=True)
        raise DownloadError("The downloaded file does not match its published checksum, so it was removed.")
    if target.exists():
        raise DownloadError(f"{target.name} appeared in the folder while downloading. It was left as it is.")
    os.rename(part, target)
    note.unlink(missing_ok=True)
    comfy_install.forget_index()
    item.status = "done"


def _raise_if_stopped() -> None:
    if _stop.is_set():
        raise Cancelled


def _check_space(item: Item, folder: Path) -> None:
    needed = max(0, (item.size or 0) - item.received)
    free = shutil.disk_usage(folder).free
    if free < needed + SPARE_BYTES:
        raise DownloadError(f"Not enough space on the disk: this file needs {needed / 1e9:.1f} GB and {free / 1e9:.1f} GB is free.")


def _run() -> None:
    global _speed, _worker
    while True:
        with _lock:
            item = next((i for i in _items if i.status == "waiting"), None)
            if item is None or _stop.is_set():
                _worker, _speed = None, 0.0
                return
            item.status = "downloading"
        for attempt in range(RETRIES + 1):
            try:
                _fetch(item)
                break
            except Cancelled:
                item.status = "cancelled"
                break
            except (DownloadError, OSError) as exc:
                final = getattr(exc, "final", False) or attempt == RETRIES
                if final:
                    item.status = "failed"
                    item.error = str(exc) if isinstance(exc, DownloadError) else f"The download stopped: {exc}"
                    break
                if _stop.wait(min(30, 2 ** attempt)):
                    item.status = "cancelled"
                    break
            except Exception as exc:  # the queue must go on, and the screen must say why this one did not
                item.status, item.error = "failed", f"{type(exc).__name__}: {exc}"
                break


def start(files: list[PackFile], root: Path) -> dict:
    """Queue files that are missing. Checks the disk for the whole batch before the first byte."""
    global _worker
    if not root.is_dir():
        raise DownloadError(f"The models folder {root} does not exist.")
    if unlinked := [f.name for f in files if not f.url]:
        raise DownloadError("There is no download link for " + ", ".join(unlinked) + ".")
    fresh = [Item(f.name, f.folder, f.url, f.size, f.sha256, str(root)) for f in files if comfy_install.find(f.folder, f.name) is None]
    for item in fresh:
        if item.size is None or item.sha256 is None:
            size, digest = lookup(item.url)
            item.size, item.sha256 = item.size or size, item.sha256 or digest
    with _lock:
        if _worker is not None:
            raise DownloadError("A download is already running. Wait for it or cancel it first.")
        needed = sum(max(0, (i.size or 0) - (_paths(i)[1].stat().st_size if _paths(i)[1].exists() else 0)) for i in fresh)
        free = shutil.disk_usage(root).free
        if free < needed + SPARE_BYTES:
            raise DownloadError(f"Not enough space on the disk: these files need {needed / 1e9:.1f} GB and {free / 1e9:.1f} GB is free.")
        _items[:] = fresh
        _stop.clear()
        if fresh:
            _worker = threading.Thread(target=_run, name="model-downloads", daemon=True)
            _worker.start()
    return snapshot()


def cancel() -> dict:
    """Stop after the current block. Unfinished files stay, so the next download continues them."""
    _stop.set()
    with _lock:
        for item in _items:
            if item.status == "waiting":
                item.status = "cancelled"
    return snapshot()


def busy() -> bool:
    return _worker is not None


def snapshot() -> dict:
    with _lock:
        items = [asdict(i) for i in _items]
    total, received = sum(i["size"] or 0 for i in items), sum(i["received"] for i in items)
    return {"active": busy(), "files": items, "total_bytes": total, "received_bytes": received, "bytes_per_second": round(_speed)}
