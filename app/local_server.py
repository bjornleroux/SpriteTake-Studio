"""Which port SpriteTake Studio runs on, and how the window, the browser version and MCP find it.

It uses 7865, or the next free one of PORTS when another program has that. A taken port used to be what
stopped two copies running on the same data, so that is now a lock file: the system releases it when the
process ends, however it ends. Imports only the standard library, because the MCP server uses it from its own environment."""
from __future__ import annotations

import errno
import http.client
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "127.0.0.1"
PREFERRED_PORT = 7865
PORTS = (PREFERRED_PORT, *range(7867, 7875))  # 7866 is the MCP server's own HTTP port
# Python's usual event loop on Windows can lose track of a connection that was dropped at the wrong moment, and
# the server then waits for it forever when it closes. That process would keep the lock, so use the other loop.
EVENT_LOOP = "asyncio:SelectorEventLoop" if os.name == "nt" else "auto"
LOCK_PATH = Path(__file__).resolve().parents[1] / "data" / "server.lock"


def address(port: int) -> str:
    return f"http://{HOST}:{port}"


class AlreadyRunning(RuntimeError):
    def __init__(self, url: str | None):
        self.url = url
        super().__init__(
            f"SpriteTake Studio is already running at {url}. Open that address and use Close App there before starting it again."
            if url else "SpriteTake Studio is still starting, or finishing its last job before it closes. Wait a moment and try again.")


def answers(port: int, timeout: float = 2.0) -> bool:
    """True when SpriteTake Studio runs on this port and is not closing. Anything at all may be listening there."""
    connection = http.client.HTTPConnection(HOST, port, timeout=0.25)
    try:
        connection.connect()  # Windows takes two seconds to refuse a closed port, hence the short limit
        connection.sock.settimeout(timeout)
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        payload = json.loads(response.read(4096))
        return (response.status == 200 and isinstance(payload, dict)
                and payload.get("service") == "sprite-studio" and bool(payload.get("ready")))
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        connection.close()


def find_running() -> str | None:
    with ThreadPoolExecutor(len(PORTS)) as pool:
        return next((address(port) for port, found in zip(PORTS, pool.map(answers, PORTS)) if found), None)


def _lock(handle) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        # Any other error means this drive has no file locks: start anyway instead of never.
        return exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}
    return True


def _listen(port: int) -> socket.socket | None:
    try:
        # A program listening on every address does not always stop a second one binding this address.
        socket.create_connection((HOST, port), timeout=0.25).close()
        return None
    except OSError:
        pass
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name != "nt":  # on Windows this option would share a port that is in use
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((HOST, port))
        return listener
    except OSError:  # taken, or reserved by Windows
        listener.close()
        return None


class Claim:
    """The right to run: the lock and an open port, held until close() or the end of the process."""

    def __init__(self, handle, listener: socket.socket, port: int):
        self._handle = handle
        self.socket = listener
        self.port = port
        self.url = address(port)

    @property
    def note(self) -> str:
        return "" if self.port == PREFERRED_PORT else f"Another program uses port {PREFERRED_PORT}, so this is on {self.port}."

    def server(self, app):
        """The web server for this port. Start it with run(sockets=[self.socket])."""
        import uvicorn
        return uvicorn.Server(uvicorn.Config(app, host=HOST, port=self.port, loop=EVENT_LOOP, log_level="info"))

    def close(self) -> None:
        self.socket.close()
        self._handle.close()


def claim(wait: float = 15.0) -> Claim:
    """Take the lock and the first free port. Raises AlreadyRunning when SpriteTake Studio is up."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = LOCK_PATH.open("a+b")
    try:
        deadline = time.monotonic() + wait
        while not _lock(handle):
            # Another start holds it. It may need a moment to answer, or be about to end.
            if url := find_running():
                raise AlreadyRunning(url)
            if time.monotonic() >= deadline:
                raise AlreadyRunning(None)
            time.sleep(0.25)
        if url := find_running():  # another folder's copy, or one started some other way
            raise AlreadyRunning(url)
        for port in PORTS:
            if listener := _listen(port):
                return Claim(handle, listener, port)
        raise RuntimeError(f"Ports {PREFERRED_PORT} and {PORTS[1]} to {PORTS[-1]} are all used by other programs or reserved "
                           "by the system. Close one of those programs or restart the computer, then start SpriteTake Studio again.")
    except BaseException:
        handle.close()
        raise
