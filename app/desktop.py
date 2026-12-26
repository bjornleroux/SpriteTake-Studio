from __future__ import annotations

import ctypes
import html
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import uvicorn

from . import local_server, main


MINIMUM_SIZE = (1180, 720)
DEFAULT_SIZE = (1600, 950)


def _local_app_dir() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return root / "SpriteStudio"


APP_DATA_DIR = _local_app_dir()
STATE_PATH = APP_DATA_DIR / "window-state.json"
LOG_PATH = APP_DATA_DIR / "sprite-studio.log"
ICON_PATH = Path(__file__).resolve().parents[1] / "static" / "app-icon.ico"


def _write_log(message: str) -> None:
    try:
        APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {message}\n")
    except OSError:
        # Logging must never turn a recoverable startup or shutdown issue into
        # a second failure (for example, when LOCALAPPDATA is unavailable).
        return


def _health_ready(port: int, timeout: float = 12.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if local_server.answers(port, timeout=0.5):
            return True
        time.sleep(0.12)
    return False


def _activate_existing(url: str) -> bool:
    """Bring the open window forward. False when SpriteTake Studio runs without one (browser version or MCP)."""
    request = urllib.request.Request(f"{url}/api/desktop/activate", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            response.read()
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def _read_window_state() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "width": DEFAULT_SIZE[0],
        "height": DEFAULT_SIZE[1],
        "x": None,
        "y": None,
        "maximized": True,
    }
    try:
        loaded = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return defaults
    if not isinstance(loaded, dict):
        return defaults
    defaults.update({key: loaded.get(key, value) for key, value in defaults.items()})
    defaults["width"] = max(MINIMUM_SIZE[0], int(defaults["width"] or DEFAULT_SIZE[0]))
    defaults["height"] = max(MINIMUM_SIZE[1], int(defaults["height"] or DEFAULT_SIZE[1]))
    return defaults


class DesktopApi:
    def __init__(self, host: "DesktopHost"):
        # pywebview exposes public js_api attributes recursively. Keep the
        # native host private so only the explicit bridge methods cross into JS.
        self._host = host

    def close_app(self) -> dict[str, Any]:
        return self._host.request_close(confirm_active=True)

    def activate(self) -> dict[str, bool]:
        self._host.activate()
        return {"activated": True}


class DesktopHost:
    def __init__(self):
        self.window: Any = None
        self.claim: local_server.Claim | None = None
        self.server: uvicorn.Server | None = None
        self.server_thread: threading.Thread | None = None
        self.server_started = False
        self.allow_window_close = False
        self.close_requested = False
        self.is_maximized = False
        self.state = _read_window_state()
        self.save_timer: threading.Timer | None = None
        self.api = DesktopApi(self)

    def start_server(self) -> None:
        self.claim = local_server.claim()
        app = main.create_app()
        app.state.desktop_mode = True
        app.state.desktop_activate_callback = self.activate
        app.state.desktop_shutdown_callback = self._after_shutdown
        app.state.choose_path = self.choose_path
        self.server = self.claim.server(app)
        app.state.uvicorn_server = self.server
        self.server_thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.claim.socket]}, name="sprite-studio-server", daemon=False)
        self.server_thread.start()
        self.server_started = True
        if not _health_ready(self.claim.port):
            self.server.should_exit = True
            raise RuntimeError("The SpriteTake Studio server did not become ready within 12 seconds.")
        _write_log(f"Desktop server ready at {self.claim.url}. {self.claim.note}".strip())

    def activate(self) -> None:
        if self.window is None:
            return
        try:
            self.window.restore()
            self.window.show()
        except Exception as exc:
            _write_log(f"Window activation warning: {type(exc).__name__}: {exc}")

    def choose_path(self, kind: str, title: str, start: str) -> str | None:
        """The window's own folder or file dialog, which opens in front of it."""
        import webview

        dialog = webview.FileDialog.FOLDER if kind == "folder" else webview.FileDialog.OPEN
        chosen = self.window.create_file_dialog(dialog, directory=start)
        return (chosen if isinstance(chosen, str) else chosen[0]) if chosen else None

    def _snapshot_window(self) -> None:
        if self.window is None or self.is_maximized:
            return
        try:
            self.state.update(
                {
                    "width": max(MINIMUM_SIZE[0], int(self.window.width)),
                    "height": max(MINIMUM_SIZE[1], int(self.window.height)),
                    "x": int(self.window.x),
                    "y": int(self.window.y),
                    "maximized": False,
                }
            )
        except (AttributeError, TypeError, ValueError):
            return

    def _save_state_now(self) -> None:
        self._snapshot_window()
        try:
            APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
            temporary = STATE_PATH.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            os.replace(temporary, STATE_PATH)
        except OSError as exc:
            _write_log(f"Window-state save warning: {type(exc).__name__}: {exc}")

    def _schedule_state_save(self, *_args: Any) -> None:
        if self.save_timer:
            self.save_timer.cancel()
        self.save_timer = threading.Timer(0.3, self._save_state_now)
        self.save_timer.daemon = True
        self.save_timer.start()

    def _on_maximized(self, *_args: Any) -> None:
        self.is_maximized = True
        self.state["maximized"] = True
        self._schedule_state_save()

    def _on_restored(self, *_args: Any) -> None:
        self.is_maximized = False
        self.state["maximized"] = False
        self._schedule_state_save()

    def request_close(self, *, confirm_active: bool) -> dict[str, Any]:
        if self.close_requested:
            return {"closing": True, "message": "SpriteTake Studio is already closing."}
        if confirm_active and main.GENERATION_LOCK.locked() and self.window is not None:
            confirmed = self.window.create_confirmation_dialog(
                "Close SpriteTake Studio?",
                "A local generation is still running. Cancel it, unload all models, and close SpriteTake Studio?",
            )
            if not confirmed:
                return {"closing": False, "message": "Close cancelled."}
        self.close_requested = True
        self._save_state_now()
        main.request_shutdown()
        return {"closing": True, "message": "Unloading models and closing SpriteTake Studio."}

    def _on_closing(self) -> bool:
        if self.allow_window_close:
            return True
        result = self.request_close(confirm_active=True)
        # pywebview cancels a closing event when a subscriber returns False.
        return False if result.get("closing") else False

    def _after_shutdown(self) -> None:
        self.allow_window_close = True
        if self.window is not None:
            try:
                self.window.destroy()
            except Exception as exc:
                _write_log(f"Window destroy warning: {type(exc).__name__}: {exc}")

    def run(self) -> None:
        import webview

        self.start_server()
        state = self.state
        self.is_maximized = bool(state.get("maximized"))
        self.window = webview.create_window(
            "SpriteTake Studio",
            self.claim.url,
            js_api=self.api,
            width=int(state["width"]),
            height=int(state["height"]),
            x=state.get("x"),
            y=state.get("y"),
            min_size=MINIMUM_SIZE,
            resizable=True,
            maximized=self.is_maximized,
            background_color="#121212",
            text_select=True,
        )
        self.window.events.closing += self._on_closing
        self.window.events.resized += self._schedule_state_save
        self.window.events.moved += self._schedule_state_save
        self.window.events.maximized += self._on_maximized
        self.window.events.restored += self._on_restored
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
        storage = APP_DATA_DIR / "webview"
        storage.mkdir(parents=True, exist_ok=True)
        webview.start(
            gui="edgechromium",
            private_mode=False,
            storage_path=str(storage),
            debug=False,
            icon=str(ICON_PATH) if ICON_PATH.exists() else None,
        )

    def finish(self) -> None:
        if self.save_timer:
            self.save_timer.cancel()
        if self.server_started and not main.SHUTDOWN_STARTED.is_set():
            self.close_requested = True
            main.request_shutdown()
        if self.server_thread and self.server_thread.is_alive():
            # A long job can outlive this wait. The lock stays with the process until that has ended too.
            self.server_thread.join(timeout=25)


class StartupErrorApi:
    def __init__(self, message: str):
        self._message = message

    def get_logs(self) -> str:
        try:
            previous = LOG_PATH.read_text(encoding="utf-8")
        except OSError:
            previous = ""
        return f"{self._message}\n\n{previous}".strip()

    def open_log_folder(self) -> None:
        APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(APP_DATA_DIR)  # type: ignore[attr-defined]


def _show_startup_error(message: str) -> None:
    import webview

    _write_log(f"Startup error: {message}")
    safe = html.escape(message)
    page = f"""
    <!doctype html><html><head><meta charset='utf-8'><style>
    body{{margin:0;background:#121212;color:#ededed;font:15px/1.5 Segoe UI,sans-serif;display:grid;place-items:center;height:100vh}}
    main{{width:min(560px,calc(100% - 48px));padding:28px;border-radius:12px;background:#1d1d1d}}
    h1{{font-size:22px;margin:0 0 10px}}p{{color:#b3b3b3;white-space:pre-wrap}}button{{margin:14px 8px 0 0;padding:9px 14px;border:0;border-radius:6px;background:#353535;color:#ededed;font:inherit;font-size:14px;cursor:pointer}}button:hover{{background:#434343}}
    </style></head><body><main><h1>SpriteTake Studio could not start</h1><p>{safe}</p>
    <button onclick="pywebview.api.get_logs().then(text => navigator.clipboard.writeText(text))">Copy logs</button>
    <button onclick="pywebview.api.open_log_folder()">Open log folder</button></main></body></html>
    """
    webview.create_window("SpriteTake Studio · Startup error", html=page, js_api=StartupErrorApi(message), width=680, height=420, resizable=False)
    webview.start(gui="edgechromium", debug=False, icon=str(ICON_PATH) if ICON_PATH.exists() else None)


def main_entry() -> int:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Local.SpriteStudio.Desktop")
        except Exception:
            pass
    host = DesktopHost()
    try:
        host.run()
        return 0
    except local_server.AlreadyRunning as running:
        if running.url and _activate_existing(running.url):
            return 0
        _show_startup_error(str(running))
        return 1
    except Exception as exc:
        _show_startup_error(f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        host.finish()


if __name__ == "__main__":
    raise SystemExit(main_entry())
