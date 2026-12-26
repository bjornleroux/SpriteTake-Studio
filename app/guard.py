"""Keep other websites out of the local app.

Any page open in the user's browser can send requests to 127.0.0.1. Browsers say where a request
comes from, so changes are refused unless they come from SpriteTake Studio's own page or from a program
(agents, scripts), which sends no Origin. The Host check stops a website that points its own domain
name at this computer to pass as the same site."""
from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _served_over_network(scope) -> bool:
    """False for in-process calls (automation tasks, scripts and tests use ASGITransport): those name
    a host of their own choosing, while a real server reports the address of its socket."""
    server = scope.get("server")
    try:
        ipaddress.ip_address(server[0])
        return True
    except (TypeError, IndexError, ValueError):
        return False


def refusal(method: str, headers: dict[str, str]) -> str | None:
    host = headers.get("host", "")
    try:
        name = urlsplit(f"//{host}").hostname
    except ValueError:
        name = None
    if name not in LOCAL_HOSTS:
        return "SpriteTake Studio only answers on this computer's own address."
    if method in SAFE_METHODS:
        return None
    origin = headers.get("origin")
    if origin is not None:
        return None if origin == f"http://{host}" else "Another website tried to control SpriteTake Studio. The request was blocked."
    if headers.get("sec-fetch-site", "none") not in {"none", "same-origin"}:
        return "Another website tried to control SpriteTake Studio. The request was blocked."
    return None


class LocalOnly:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and _served_over_network(scope):
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
            if reason := refusal(scope["method"], headers):
                return await JSONResponse({"detail": reason}, status_code=403)(scope, receive, send)
        await self.app(scope, receive, send)
