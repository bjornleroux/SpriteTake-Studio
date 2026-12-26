import hashlib
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from app import comfy_install, downloads
from app.packs import PackFile
from setup_fakes import SetupCase

CONTENT = bytes(range(256)) * 4096  # 1 MiB
SHA = hashlib.sha256(CONTENT).hexdigest()


class Site(BaseHTTPRequestHandler):
    ranges, resume, drop_after, status = [], True, None, None
    slow = threading.Event()

    def do_GET(self):
        cls = type(self)
        if cls.status:
            self.send_error(cls.status)
            return
        header = self.headers.get("Range")
        cls.ranges.append(header)
        start = int(header.split("=")[1].rstrip("-")) if header and cls.resume else 0
        body = CONTENT[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if cls.drop_after is not None:
            body, cls.drop_after = body[:cls.drop_after], None
        try:
            for n in range(0, len(body), 65536):
                self.wfile.write(body[n:n + 65536])
                if cls.slow.is_set():
                    time.sleep(.05)
        except OSError:
            pass

    def log_message(self, *args):
        pass


class DownloadTest(SetupCase):
    def setUp(self):
        super().setUp()
        self.connect()
        Site.ranges, Site.resume, Site.drop_after, Site.status = [], True, None, None
        Site.slow.clear()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/model.safetensors"
        for name, value in (("ALLOW_HTTP", True), ("CHUNK", 65536), ("RETRIES", 2), ("SPARE_BYTES", 0)):
            patcher = patch.object(downloads, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.settle)
        self.root = self.comfy / "models"
        self.target = self.root / "vae" / "model.safetensors"
        self.part = self.root / "vae" / "model.safetensors.part"

    def file(self, **changes):
        values = {"key": "a", "name": "model.safetensors", "folder": "vae", "url": self.url, "size": len(CONTENT), "sha256": SHA} | changes
        return PackFile.model_construct(**values, licence=None)  # the tests' server is plain http, which packs refuse

    def settle(self):
        downloads.cancel()
        self.wait()

    def wait(self):
        deadline = time.monotonic() + 20
        while downloads.busy() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(downloads.busy())
        return downloads.snapshot()

    def fetch(self, **changes):
        downloads.start([self.file(**changes)], self.root)
        return self.wait()["files"][0]

    def test_downloads_checks_and_names_the_file(self):
        self.assertEqual(self.fetch()["status"], "done")
        self.assertEqual(self.target.read_bytes(), CONTENT)
        self.assertEqual([p.name for p in self.target.parent.iterdir()], ["model.safetensors"])
        self.assertEqual(comfy_install.find("vae", "model.safetensors"), self.target)

    def test_a_file_that_is_already_there_is_left_alone(self):
        self.target.write_bytes(b"mine")
        comfy_install.forget_index()
        self.assertEqual(downloads.start([self.file()], self.root)["files"], [])
        self.assertEqual((self.target.read_bytes(), Site.ranges), (b"mine", []))

    def test_wrong_checksum_never_gets_the_real_name(self):
        result = self.fetch(sha256="0" * 64)
        self.assertEqual(result["status"], "failed")
        self.assertIn("checksum", result["error"])
        self.assertEqual(list(self.target.parent.iterdir()), [])

    def test_a_dropped_connection_continues_where_it_stopped(self):
        Site.drop_after = 300_000
        self.assertEqual(self.fetch()["status"], "done")
        self.assertEqual(self.target.read_bytes(), CONTENT)
        self.assertIsNone(Site.ranges[0])
        self.assertRegex(Site.ranges[1], r"^bytes=[1-9]\d*-$")

    def test_a_site_that_cannot_resume_starts_the_file_again(self):
        Site.drop_after, Site.resume = 300_000, False
        self.assertEqual(self.fetch()["status"], "done")
        self.assertEqual(self.target.read_bytes(), CONTENT)

    def test_cancel_keeps_the_part_and_the_next_download_continues_it(self):
        Site.slow.set()
        downloads.start([self.file()], self.root)
        while downloads.snapshot()["received_bytes"] < 200_000:
            time.sleep(.005)
        downloads.cancel()
        self.assertEqual(self.wait()["files"][0]["status"], "cancelled")
        self.assertTrue(self.part.is_file())
        self.assertFalse(self.target.exists())
        Site.slow.clear()
        self.assertEqual(self.fetch()["status"], "done")
        self.assertRegex(Site.ranges[-1], r"^bytes=[1-9]\d*-$")
        self.assertEqual(self.target.read_bytes(), CONTENT)

    def test_a_part_of_another_version_is_not_continued(self):
        self.part.write_bytes(b"old" * 1000)
        self.part.with_name(self.part.name + ".json").write_text(json.dumps({"url": "other", "sha256": None, "size": 1}))
        self.assertEqual(self.fetch()["status"], "done")
        self.assertEqual((Site.ranges, self.target.read_bytes()), ([None], CONTENT))

    def test_someone_elses_part_file_is_not_touched(self):
        self.part.write_bytes(b"theirs")
        result = self.fetch()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.part.read_bytes(), b"theirs")

    def test_reasons_a_download_cannot_start(self):
        with patch.object(downloads, "SPARE_BYTES", 10 ** 18), self.assertRaisesRegex(downloads.DownloadError, "Not enough space"):
            downloads.start([self.file()], self.root)
        with self.assertRaisesRegex(downloads.DownloadError, "no download link"):
            downloads.start([self.file(url=None)], self.root)
        with patch.object(downloads, "ALLOW_HTTP", False):
            result = self.fetch()
        self.assertIn("secure connection", result["error"])
        self.assertEqual(Site.ranges, [])

    def test_a_page_that_needs_a_sign_in_says_so_without_retrying(self):
        Site.status = 403
        result = self.fetch()
        self.assertEqual(result["status"], "failed")
        self.assertIn("sign in", result["error"])


if __name__ == "__main__":
    unittest.main()
