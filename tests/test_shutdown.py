from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import app.main as main
from app import comfy_runtime


class ShutdownTest(unittest.TestCase):
    def setUp(self):
        main.CANCELLATION_EVENT.clear()
        main.SHUTDOWN_STARTED.clear()

    def test_shutdown_unloads_models_stops_backend_and_exits_server(self):
        server = Mock(should_exit=False)
        original_server = getattr(main.app.state, "uvicorn_server", None)
        main.app.state.uvicorn_server = server
        try:
            with (
                patch.object(main, "comfy_backend_port_open", return_value=True),
                patch.object(main, "free_memory") as unload,
                patch.object(main, "stop_comfy_backend") as stop,
            ):
                main._shutdown_services()
        finally:
            if original_server is None:
                delattr(main.app.state, "uvicorn_server")
            else:
                main.app.state.uvicorn_server = original_server

        unload.assert_called_once_with(timeout=20.0)
        stop.assert_called_once_with(for_good=True)
        self.assertTrue(main.CANCELLATION_EVENT.is_set())
        self.assertTrue(server.should_exit)

    def test_shutdown_still_stops_backend_when_cooperative_unload_fails(self):
        with (
            patch.object(main, "comfy_backend_port_open", return_value=True),
            patch.object(main, "free_memory", side_effect=RuntimeError("unload failed")),
            patch.object(main, "stop_comfy_backend") as stop,
        ):
            main._shutdown_services()

        stop.assert_called_once_with(for_good=True)

    def test_a_job_that_outlives_closing_cannot_start_comfyui_again(self):
        with (
            patch.object(comfy_runtime, "_closed", False),
            patch.object(comfy_runtime, "server_ready", return_value=True),
            patch.object(comfy_runtime.subprocess, "Popen") as start,
        ):
            comfy_runtime.stop()  # cancelling a render, or new settings: it may start again
            self.assertEqual(comfy_runtime.ensure_running(), comfy_runtime.BASE_URL)
            comfy_runtime.stop(for_good=True)
            comfy_runtime.stop()
            with self.assertRaisesRegex(comfy_runtime.ComfyRuntimeError, "closing"):
                comfy_runtime.ensure_running()
        start.assert_not_called()

    def test_closing_no_longer_counts_as_running(self):
        self.assertTrue(main.health()["ready"])
        main.SHUTDOWN_STARTED.set()
        self.addCleanup(main.SHUTDOWN_STARTED.clear)
        self.assertFalse(main.health()["ready"])


if __name__ == "__main__":
    unittest.main()
