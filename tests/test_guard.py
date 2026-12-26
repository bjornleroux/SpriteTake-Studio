import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request

import uvicorn
from fastapi.testclient import TestClient

from app.guard import refusal
from app.main import app


class GuardTest(unittest.TestCase):
    def test_who_may_change_things(self):
        host = {"host": "127.0.0.1:7865"}
        self.assertIsNone(refusal("POST", host))  # agents and scripts send no Origin
        self.assertIsNone(refusal("POST", host | {"origin": "http://127.0.0.1:7865", "sec-fetch-site": "same-origin"}))
        self.assertIsNone(refusal("GET", {"host": "localhost:7865", "sec-fetch-site": "cross-site"}))
        for bad in ({"origin": "https://evil.example"}, {"origin": "null"}, {"origin": "http://127.0.0.1:9999"},
                    {"sec-fetch-site": "cross-site"}, {"sec-fetch-site": "same-site"}):
            self.assertIn("website", refusal("POST", host | bad), bad)
        for name in ("evil.example", "127.0.0.1.evil.example", "", "192.168.1.5:7865", "[bad"):
            self.assertIsNotNone(refusal("GET", {"host": name}), name)

    def test_in_process_calls_still_work(self):
        self.assertEqual(TestClient(app).get("/api/health").status_code, 200)

    def test_on_a_real_socket(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            time.sleep(.02)
        try:
            def call(path, headers, method="POST"):
                request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers, method=method,
                                                 data=b"" if method == "POST" else None)
                try:
                    with urllib.request.urlopen(request, timeout=10) as response:
                        return response.status, json.load(response)
                except urllib.error.HTTPError as exc:
                    return exc.code, json.load(exc)
            self.assertEqual(call("/api/cancel", {})[0], 200)
            self.assertEqual(call("/api/cancel", {"Origin": f"http://127.0.0.1:{port}"})[0], 200)
            self.assertEqual(call("/api/cancel", {"Origin": "https://evil.example"})[0], 403)
            self.assertEqual(call("/api/health", {"Host": "evil.example"}, "GET")[0], 403)
        finally:
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    unittest.main()
