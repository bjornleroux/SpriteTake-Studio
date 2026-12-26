from __future__ import annotations

import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from fastapi.testclient import TestClient

import app.desktop as desktop
import app.main as main


class DesktopHostTest(unittest.TestCase):
    def setUp(self):
        main.SHUTDOWN_STARTED.clear()
        main.CANCELLATION_EVENT.clear()

    def test_health_identifies_desktop_mode(self):
        original = getattr(main.app.state, "desktop_mode", None)
        main.app.state.desktop_mode = True
        try:
            response = TestClient(main.app).get("/api/health")
        finally:
            if original is None:
                delattr(main.app.state, "desktop_mode")
            else:
                main.app.state.desktop_mode = original
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"ready": True, "service": "sprite-studio", "desktop": True})

    def test_window_state_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            state_path = Path(folder) / "window-state.json"
            with patch.object(desktop, "STATE_PATH", state_path), patch.object(desktop, "APP_DATA_DIR", Path(folder)):
                host = desktop.DesktopHost()
                host.is_maximized = False
                host.window = Mock(width=1420, height=860, x=90, y=70)
                host._save_state_now()
                saved = json.loads(state_path.read_text(encoding="utf-8"))
                restored = desktop._read_window_state()
        self.assertEqual(saved["width"], 1420)
        self.assertEqual(restored["height"], 860)
        self.assertEqual(restored["x"], 90)

    def test_active_generation_can_cancel_native_close(self):
        host = desktop.DesktopHost()
        host.window = Mock()
        host.window.create_confirmation_dialog.return_value = False
        with patch.object(main, "GENERATION_LOCK", Mock(locked=Mock(return_value=True))), patch.object(main, "request_shutdown") as shutdown:
            result = host.request_close(confirm_active=True)
        self.assertFalse(result["closing"])
        shutdown.assert_not_called()

    def test_confirmed_native_close_uses_shared_shutdown(self):
        host = desktop.DesktopHost()
        host.window = Mock()
        host.window.create_confirmation_dialog.return_value = True
        with patch.object(main, "GENERATION_LOCK", Mock(locked=Mock(return_value=True))), patch.object(main, "request_shutdown", return_value=True) as shutdown:
            result = host.request_close(confirm_active=True)
        self.assertTrue(result["closing"])
        shutdown.assert_called_once_with()

    def test_a_running_backend_stops_the_window_before_uvicorn_starts(self):
        host = desktop.DesktopHost()
        running = desktop.local_server.AlreadyRunning("http://127.0.0.1:7867")
        with patch.object(desktop.local_server, "claim", side_effect=running):
            with self.assertRaisesRegex(RuntimeError, "already running at http://127.0.0.1:7867"):
                host.start_server()
        self.assertFalse(host.server_started)
        with patch.object(main, "request_shutdown") as shutdown:
            host.finish()
        shutdown.assert_not_called()  # the running one is not this window's to close

    def test_the_window_opens_on_the_port_it_got(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        host = desktop.DesktopHost()
        claim = desktop.local_server.Claim(Mock(), listener, port)
        with patch.object(desktop.local_server, "claim", return_value=claim), patch.object(desktop, "_write_log") as log:
            host.start_server()
        try:
            self.assertTrue(desktop.local_server.answers(port))
            self.assertEqual(host.server.config.loop, desktop.local_server.EVENT_LOOP)
            self.assertIn(f"http://127.0.0.1:{port}. Another program uses port 7865", log.call_args.args[0])
            window = MagicMock()
            with tempfile.TemporaryDirectory() as folder, patch.object(desktop, "APP_DATA_DIR", Path(folder)), \
                    patch.object(host, "start_server"), patch.dict("sys.modules", {"webview": window}):
                host.run()
            self.assertEqual(window.create_window.call_args.args[1], claim.url)
        finally:
            host.server.should_exit = True
            host.server_thread.join(timeout=15)
            with patch.object(main, "request_shutdown"):
                host.finish()
            for name in ("desktop_mode", "desktop_activate_callback", "desktop_shutdown_callback", "uvicorn_server"):
                delattr(main.app.state, name)
        self.assertFalse(host.server_thread.is_alive())

    def launch(self, running, activates):
        with patch.object(desktop.local_server, "claim", side_effect=desktop.local_server.AlreadyRunning(running)), \
                patch.object(desktop, "ctypes"), patch.object(desktop, "_show_startup_error") as error, \
                patch.object(desktop.urllib.request, "urlopen") as opened, patch.dict("sys.modules", {"webview": Mock()}):
            opened.return_value.__enter__.return_value.status = 200
            opened.side_effect = None if activates else desktop.urllib.error.URLError("no window")
            return desktop.main_entry(), opened, error

    def test_a_second_launch_brings_the_open_window_forward_whatever_its_port(self):
        code, opened, error = self.launch("http://127.0.0.1:7868", activates=True)
        self.assertEqual(code, 0)
        self.assertEqual(opened.call_args.args[0].full_url, "http://127.0.0.1:7868/api/desktop/activate")
        error.assert_not_called()

    def test_running_without_a_window_or_still_closing_is_explained(self):
        code, _, error = self.launch("http://127.0.0.1:7868", activates=False)
        self.assertEqual(code, 1)
        self.assertIn("already running at http://127.0.0.1:7868", error.call_args.args[0])
        code, opened, error = self.launch(None, activates=True)
        self.assertEqual(code, 1)
        self.assertIn("still starting, or finishing", error.call_args.args[0])
        opened.assert_not_called()

    def test_a_job_that_outlives_the_window_keeps_the_lock(self):
        host = desktop.DesktopHost()
        host.claim, host.server_thread = Mock(), Mock(is_alive=Mock(return_value=True))
        host.finish()
        host.claim.close.assert_not_called()

    def test_startup_error_log_folder_is_created_before_opening(self):
        with tempfile.TemporaryDirectory() as folder:
            app_data_dir = Path(folder) / "SpriteStudio"
            with patch.object(desktop, "APP_DATA_DIR", app_data_dir), patch.object(desktop.os, "startfile", create=True) as startfile:
                desktop.StartupErrorApi("test").open_log_folder()
            self.assertTrue(app_data_dir.exists())
            startfile.assert_called_once_with(app_data_dir)

    def test_prompt_and_guided_candidate_generation_controls_are_wired(self):
        html = (main.STATIC_DIR / "desktop.html").read_text(encoding="utf-8")
        javascript = (main.STATIC_DIR / "app.js").read_text(encoding="utf-8")
        for element_id in (
            'id="candidateCount"',
            'id="guidedCandidateCount"',
            'id="generationCandidatesDialog"',
            'id="generationCandidateGrid"',
            'id="useGenerationCandidateButton"',
        ):
            self.assertIn(element_id, html)
        self.assertIn("function seedForCandidate", javascript)
        self.assertIn("BigInt(text) + BigInt(index)", javascript)
        self.assertIn("showGenerationCandidates('prompt'", javascript)
        self.assertIn("showGenerationCandidates('guided'", javascript)

    def test_onion_skin_controls_and_canvas_compositor_are_wired(self):
        html = (main.STATIC_DIR / "desktop.html").read_text(encoding="utf-8")
        javascript = (main.STATIC_DIR / "app.js").read_text(encoding="utf-8")
        for element_id in (
            'id="onionSkinEnabled"',
            'id="onionSkinPrevious"',
            'id="onionSkinNext"',
            'id="onionSkinRange"',
            'id="onionSkinOpacity"',
            'id="onionSkinBadge"',
        ):
            self.assertIn(element_id, html)
        self.assertIn("function drawSelectedFrameWithOnions", javascript)
        self.assertIn("function drawTintedOnionFrame", javascript)
        self.assertIn("spriteStudioOnionSkin", javascript)
        self.assertIn("Hidden frames are included", javascript)


if __name__ == "__main__":
    unittest.main()
