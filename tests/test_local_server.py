import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from app import local_server

ROOT = Path(__file__).resolve().parents[1]


def free_ports(count):
    probes = [socket.socket() for _ in range(count)]
    try:
        for probe in probes:
            probe.bind(("127.0.0.1", 0))
        return tuple(probe.getsockname()[1] for probe in probes)
    finally:
        for probe in probes:
            probe.close()


class LocalServerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.lock = Path(folder.name) / "data" / "server.lock"
        self.ports = free_ports(3)
        for name, value in (("LOCK_PATH", self.lock), ("PORTS", self.ports), ("PREFERRED_PORT", self.ports[0])):
            patcher = patch.object(local_server, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def occupy(self, port, host="127.0.0.1", reply=None):
        """Another program on the port: silent, or answering every connection with some bytes."""
        listener = socket.socket()
        listener.bind((host, port))
        listener.listen()
        self.addCleanup(listener.close)

        def answer():
            while True:
                try:
                    connection, _ = listener.accept()
                    connection.recv(4096)
                    connection.sendall(reply)
                    connection.close()
                except OSError:
                    return
        if reply is not None:
            threading.Thread(target=answer, daemon=True).start()

    def serve(self, port, payload, status=200):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

            def log_message(self, *_args):
                pass
        server = HTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def claim(self, **kwargs):
        claim = local_server.claim(**kwargs)
        self.addCleanup(claim.close)
        return claim

    def test_the_usual_port_when_it_is_free_and_again_after_closing(self):
        for _ in range(2):
            claim = self.claim()
            self.assertEqual((claim.port, claim.note), (self.ports[0], ""))
            self.assertEqual(claim.url, f"http://127.0.0.1:{self.ports[0]}")
            claim.close()

    def test_another_program_on_the_usual_port_moves_it_to_the_next(self):
        self.occupy(self.ports[0], reply=b"\x00\x00\x12\x04 not http\r\n\r\n")
        self.occupy(self.ports[1], host="0.0.0.0", reply=b"HTTP/1.1 200 OK\r\n\r\n[1]")
        claim = self.claim()
        self.assertEqual(claim.port, self.ports[2])
        self.assertIn(str(self.ports[0]), claim.note)

    def test_only_sprite_studio_counts_as_running(self):
        silent, other, own = self.ports
        self.occupy(silent)
        self.serve(other, {"ready": True, "service": "something else"})
        closing = {"ready": False, "service": "sprite-studio"}
        state = {"ready": True, "service": "sprite-studio"}
        self.serve(own, state)
        self.assertFalse(local_server.answers(silent, timeout=0.2))
        self.assertFalse(local_server.answers(other))
        self.assertEqual(local_server.find_running(), local_server.address(own))
        state.update(closing)
        self.assertIsNone(local_server.find_running())

    def test_a_running_sprite_studio_is_reported_whatever_its_port(self):
        self.occupy(self.ports[0], reply=b"no")
        self.serve(self.ports[1], {"ready": True, "service": "sprite-studio"})
        for _ in range(2):  # the second try shows the first one let go of the lock
            with self.assertRaises(local_server.AlreadyRunning) as caught:
                local_server.claim(wait=0)
            self.assertEqual(caught.exception.url, local_server.address(self.ports[1]))

    def test_two_starts_never_run_side_by_side(self):
        first = self.claim()
        with self.assertRaises(local_server.AlreadyRunning) as caught:  # holds the port, not answering yet
            local_server.claim(wait=0.3)
        self.assertIsNone(caught.exception.url)
        threading.Timer(0.5, first.close).start()
        self.assertEqual(self.claim(wait=10).port, self.ports[0])  # the first one ended, so this one starts

    @unittest.skipUnless(sys.platform == "win32", "the Windows event loop")
    def test_dropped_connections_cannot_keep_a_closed_server_alive(self):
        """The usual Windows loop loses about one in a thousand of these, and then never finishes closing."""
        import asyncio
        self.assertIs(self.claim().server(None).config.get_loop_factory(), asyncio.SelectorEventLoop)

    def test_a_killed_process_leaves_nothing_behind(self):
        code = ("import sys, time; from pathlib import Path; from app import local_server as s; "
                "s.LOCK_PATH = Path(sys.argv[1]); s.PORTS = tuple(map(int, sys.argv[2:])); held = s.claim(); print('held', flush=True); time.sleep(60)")
        with subprocess.Popen([sys.executable, "-c", code, str(self.lock), *map(str, self.ports)], cwd=ROOT,
                              stdout=subprocess.PIPE, text=True) as process:
            try:
                self.assertEqual(process.stdout.readline().strip(), "held")
                with self.assertRaises(local_server.AlreadyRunning):
                    local_server.claim(wait=0)
            finally:
                process.kill()
        self.assertEqual(self.claim(wait=5).port, self.ports[0])

    def test_the_browser_version_moves_starts_once_and_ends_cleanly(self):
        """The real `python -m app.main --no-browser`, which MCP starts too, on test ports."""
        code = ("import runpy, sys; from pathlib import Path; from app import comfy_runtime, local_server as s; "
                "s.LOCK_PATH = Path(sys.argv[1]); comfy_runtime.PORT, *ports = map(int, sys.argv[2:]); "
                "s.PORTS, s.PREFERRED_PORT = tuple(ports), ports[0]; sys.argv = ['app.main', '--no-browser']; "
                "runpy.run_module('app.main', run_name='__main__')")
        command = [sys.executable, "-c", code, str(self.lock), *map(str, (*free_ports(1), *self.ports))]
        self.occupy(self.ports[0], reply=b"no")
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as first:
            try:
                deadline = time.monotonic() + 40
                while not local_server.answers(self.ports[1]) and time.monotonic() < deadline and first.poll() is None:
                    time.sleep(0.1)
                second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=40)
                self.assertEqual(second.returncode, 0, second.stderr)
                self.assertIn(f"already running at {local_server.address(self.ports[1])}", second.stdout)
                request = urllib.request.Request(local_server.address(self.ports[1]) + "/api/shutdown", method="POST")
                urllib.request.urlopen(request, timeout=10).close()
                printed = first.communicate(timeout=30)[0]
            finally:
                first.kill()
        self.assertEqual(first.returncode, 0, printed)
        self.assertIn(f"Another program uses port {self.ports[0]}, so this is on {self.ports[1]}.", printed)

    def test_all_ports_taken_is_a_clear_error_and_frees_the_lock(self):
        for port in self.ports:
            self.occupy(port, reply=b"no")
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "all used by other programs"):
                local_server.claim(wait=0)

    def test_a_drive_without_file_locks_still_starts(self):
        module = "msvcrt.locking" if sys.platform == "win32" else "fcntl.flock"
        with patch(module, side_effect=OSError(95, "not supported")):
            self.assertEqual(self.claim(wait=0).port, self.ports[0])

    def test_the_mcp_port_is_never_taken(self):
        real = subprocess.run([sys.executable, "-c", "from app import local_server as s; print(s.PREFERRED_PORT, *s.PORTS)"],
                              cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(real[0], real[1])
        self.assertNotIn("7866", real)


if __name__ == "__main__":
    unittest.main()
