import io
import json
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main, updates

ROOT = Path(__file__).resolve().parents[1]


class UpdateTests(unittest.TestCase):
    def setUp(self):
        for change in (patch.object(updates, "_found", None), patch.object(updates, "VERSION", "0.9.1")):
            change.start()
            self.addCleanup(change.stop)

    def answer(self, body):
        """What /api/update says when GitHub answers this, and how it was asked."""
        effect = body if isinstance(body, Exception) else None
        with patch("urllib.request.urlopen", side_effect=effect, return_value=io.BytesIO(body if isinstance(body, bytes) else json.dumps(body, default=str).encode())) as asked:
            said = TestClient(main.app, base_url="http://127.0.0.1").get("/api/update")
        self.assertEqual(said.status_code, 200)
        self.asked = asked
        return said.json()

    def test_a_newer_release_is_offered_with_its_own_page(self):
        self.assertEqual(self.answer({"tag_name": "v0.10.0", "html_url": "https://elsewhere.example/"}), {
            "version": "0.9.1", "latest": "0.10.0", "newer": True,
            "url": "https://github.com/bjornleroux/SpriteTake-Studio/releases/tag/v0.10.0"})
        request = self.asked.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.github.com/repos/bjornleroux/SpriteTake-Studio/releases/latest")
        self.assertIsNone(request.data)
        self.assertEqual(set(request.headers), {"User-agent", "Accept"})  # nothing about the user

    def test_the_same_or_an_older_release_is_not_offered(self):
        for tag in ("v0.9.1", "0.9.1.0", "v0.9", "v0.8.12"):
            with self.subTest(tag), patch.object(updates, "_found", None):
                self.assertFalse(self.answer({"tag_name": tag})["newer"])

    def test_no_connection_or_a_strange_answer_stays_silent(self):
        for body in (urllib.error.URLError("offline"), TimeoutError(), b"<html>", b"[]", {}, {"tag_name": None}, {"tag_name": "v9/../../../evil"},
                     {"tag_name": "nightly"}):
            with self.subTest(body), patch.object(updates, "_found", None):
                self.assertEqual(self.answer(body), {"version": "0.9.1", "latest": None, "newer": False, "url": None})

    def test_github_is_asked_once_and_again_later(self):
        with patch.object(updates.time, "monotonic", return_value=1000.0) as now:
            self.answer({"tag_name": "v0.9.2"})
            self.assertTrue(self.answer({"tag_name": "v0.9.3"})["newer"])
            self.asked.assert_not_called()
            now.return_value += updates.KEEP_SECONDS
            self.assertEqual(self.answer({"tag_name": "v0.9.3"})["latest"], "0.9.3")

    def test_the_page_shows_and_hides_the_message(self):
        page, script = ((ROOT / "static" / name).read_text(encoding="utf-8") for name in ("desktop.html", "app.js"))
        self.assertIn('id="updateNote" class="update-note hidden"', page)
        self.assertIn("fetch('/api/update'", script)


class VersionTests(unittest.TestCase):
    def test_the_app_and_its_agent_server_share_one_version(self):
        self.assertEqual(main.app.version, updates.VERSION)
        server = (ROOT / "app" / "mcp_server.py").read_text(encoding="utf-8")  # its packages are not always installed
        self.assertIn("from .updates import VERSION", server)
        self.assertIn('MCPServer("SpriteTake Studio", version=VERSION', server)


if __name__ == "__main__":
    unittest.main()
