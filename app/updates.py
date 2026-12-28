"""Is there a newer SpriteTake Studio? Asks GitHub for the number of the newest release and nothing else.

It only tells: nothing is downloaded or changed. Without a connection the app stays silent about it."""
from __future__ import annotations

import http.client
import json
import re
import threading
import time
import urllib.request

VERSION = "0.2.3"
REPOSITORY = "bjornleroux/SpriteTake-Studio"
LATEST_URL = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
HEADERS = {"User-Agent": "SpriteTake-Studio", "Accept": "application/vnd.github+json"}
KEEP_SECONDS = 6 * 3600  # GitHub answers an address only so often an hour
RETRY_SECONDS = 600
TAG = re.compile(r"v?(\d{1,6}(?:\.\d{1,6}){1,3})")
_lock = threading.Lock()
_found: tuple[float, str | None] | None = None  # when to ask again, the newest release's tag


def numbers(version: str) -> tuple[int, ...]:
    """1.0 and 1.0.0 are the same version, and 0.10 comes after 0.9."""
    parts = [int(part) for part in version.split(".")]
    return tuple(parts + [0] * (4 - len(parts)))


def _ask() -> str | None:
    try:
        with urllib.request.urlopen(urllib.request.Request(LATEST_URL, headers=HEADERS), timeout=5) as response:
            tag = json.loads(response.read(1_000_000))["tag_name"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None
    return tag if isinstance(tag, str) and TAG.fullmatch(tag) else None


def check() -> dict:
    global _found
    with _lock:
        if _found is None or time.monotonic() >= _found[0]:
            tag = _ask()
            _found = time.monotonic() + (KEEP_SECONDS if tag else RETRY_SECONDS), tag
        tag = _found[1]
    latest = TAG.fullmatch(tag)[1] if tag else None
    return {"version": VERSION, "latest": latest, "newer": bool(latest) and numbers(latest) > numbers(VERSION),
            "url": f"https://github.com/{REPOSITORY}/releases/tag/{tag}" if tag else None}
