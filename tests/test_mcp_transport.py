"""Exercise actual MCP subprocess/HTTP handshakes without starting a GPU render."""
import asyncio
import os
import socket
import subprocess
import sys
import tempfile
import unittest
import shutil
import io
import json
from pathlib import Path

from mcp import Client, StdioServerParameters, stdio_client
import cv2
import httpx
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ENTRY = str(ROOT / "tools" / "sprite_studio_mcp.py")


class MCPTransportTest(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def free_port():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]

    async def ready(self, process, port):
        for _ in range(100):
            if process.poll() is not None:
                self.fail("Test server exited during startup.")
            try:
                reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 0.3)
                writer.close()
                await writer.wait_closed()
                return
            except (OSError, TimeoutError):
                await asyncio.sleep(0.1)
        self.fail("Test server did not become ready.")

    async def check_protocol(self, connection):
        async with Client(connection, read_timeout_seconds=15) as client:
            result = await client.list_tools()
            self.assertTrue({"animate_sprite", "import_sprite_video", "export_sprite_sheet",
                             "configure_sprite_workflow", "export_game_animation"} <= {t.name for t in result.tools})
            names = {tool.name for tool in result.tools}
            self.assertIn("animate_sprite", names)
            result = await client.call_tool("get_sprite_job", {"job_id": "bad"})
            self.assertTrue(result.is_error)

    async def test_stdio_subprocess_from_an_unrelated_working_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            params = StdioServerParameters(command=sys.executable, args=[ENTRY, "--no-autostart"], cwd=folder)
            await asyncio.wait_for(self.check_protocol(stdio_client(params)), timeout=30)

    async def test_streamable_http_subprocess(self):
        port = self.free_port()
        with tempfile.TemporaryFile() as log:
            process = subprocess.Popen([sys.executable, ENTRY, "--transport", "streamable-http", "--port", str(port), "--no-autostart"],
                                       cwd=ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                for _ in range(100):
                    if process.poll() is not None:
                        log.seek(0)
                        self.fail(log.read().decode(errors="replace"))
                    try:
                        reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 0.3)
                        writer.close()
                        await writer.wait_closed()
                        break
                    except (OSError, TimeoutError):
                        await asyncio.sleep(0.1)
                else:
                    self.fail("MCP HTTP server did not become ready.")
                await asyncio.wait_for(self.check_protocol(f"http://127.0.0.1:{port}/mcp"), timeout=30)
            finally:
                process.terminate()
                await asyncio.to_thread(process.wait, timeout=10)

    async def test_video_import_disconnect_poll_export_and_image_preview(self):
        """Real MCP → HTTP → decoding/cleanup/export, with no model inference."""
        port = self.free_port()
        job_id = task_id = None
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile() as log:
            clip = Path(folder) / "motion.mp4"
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 64))
            self.assertTrue(writer.isOpened())
            for index in range(12):
                frame = np.full((64, 64, 3), 128, dtype=np.uint8)
                cv2.rectangle(frame, (24, 10 + index % 3), (40, 58), (20, 80, 220), -1)
                writer.write(frame)
            writer.release()
            process = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                                       cwd=ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            params = StdioServerParameters(command=sys.executable,
                                           args=[ENTRY, "--no-autostart", "--backend-url", f"http://127.0.0.1:{port}"], cwd=folder)
            try:
                await self.ready(process, port)
                async with Client(stdio_client(params)) as client:
                    result = await client.call_tool("import_sprite_video", {"video_path": str(clip), "options": {"frame_count": 5},
                                                    "sheet": {"columns": 3, "sheet_width": 101, "sheet_height": 83}})
                    self.assertFalse(result.is_error, result)
                    task_id = result.structured_content["task_id"]
                # Reconnect a new MCP process while the backend retains the task.
                async with Client(stdio_client(params)) as client:
                    for _ in range(100):
                        result = await client.call_tool("get_sprite_task", {"task_id": task_id})
                        record = result.structured_content
                        if record["status"] not in {"queued", "running"}:
                            break
                        await asyncio.sleep(0.1)
                    self.assertEqual(record["status"], "completed", record)
                    job_id = record["job_id"]
                    source = json.loads((ROOT / "data/jobs" / job_id / "source.json").read_text(encoding="utf-8"))
                    self.assertEqual(source["file_name"], "motion.mp4")  # the name the animation is listed under
                    export = record["result"]["export"]
                    async with httpx.AsyncClient(trust_env=False) as http:
                        png = await http.get(export["sprite_sheet_url"])
                        with Image.open(io.BytesIO(png.content)) as image:
                            self.assertEqual(image.size, (101, 83))
                    result = await client.call_tool("export_sprite_sheet", {"job_id": job_id,
                        "sheet": {"columns": 5, "frame_width": 7, "frame_height": 11, "downscale_mode": "nearest"}})
                    self.assertFalse(result.is_error, result)
                    self.assertEqual(result.structured_content["export"]["sheet_width"], 35)
                    result = await client.call_tool("preview_sprite_sheet", {"job_id": job_id})
                    self.assertEqual(result.content[0].type, "image")
                    result = await client.call_tool("get_sprite_job", {"job_id": job_id})
                    self.assertEqual(result.structured_content["manifest"]["frame_rects"][4]["x"], 28)
            finally:
                process.terminate()
                await asyncio.to_thread(process.wait, timeout=10)
                for parent, value, length in ((ROOT / "data/jobs", job_id, 12), (ROOT / "data/automation", task_id, 16)):
                    if value and len(value) == length and all(c in "abcdef0123456789" for c in value):
                        target = (parent / value).resolve()
                        if target.is_relative_to(parent.resolve()) and target.is_dir():
                            shutil.rmtree(target)


if __name__ == "__main__":
    unittest.main()
