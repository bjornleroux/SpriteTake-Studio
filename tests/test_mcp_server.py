import asyncio
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
from PIL import Image
from mcp import Client
from pydantic import ValidationError

from app import local_server
from app.mcp_models import AnimationOptions, SheetOptions
from app.mcp_server import SpriteStudioClient, create_server, image_input


class MCPServerTest(unittest.IsolatedAsyncioTestCase):
    async def test_h3_last_image_selects_endpoint_mode_and_hold(self):
        client = SpriteStudioClient("http://127.0.0.1:7865", False)
        client.request = AsyncMock(return_value={"task_id": "a"*16})
        server = create_server(client)
        images = []
        for color in ("red", "blue"):
            buffer = io.BytesIO()
            Image.new("RGB", (24, 32), color).save(buffer, format="PNG")
            images.append(base64.b64encode(buffer.getvalue()).decode())
        params = {"action": "Crouch", "image_base64": images[0], "last_image_base64": images[1]}
        result = await server.call_tool("animate_sprite", params)
        self.assertFalse(result.is_error, result)
        args = client.request.call_args.kwargs
        self.assertNotEqual(args["files"]["reference"][1], args["files"]["last_frame"][1])
        options = json.loads(args["data"]["options"])
        self.assertEqual(options["conditioning_mode"], "first_last")
        self.assertEqual(options["ending_behavior"], "hold")
        self.assertEqual(options["video_frames"], 124)
        async with Client(server) as protocol:
            for conflicting in ({"video_model": "ltx23"}, {"ending_behavior": "loop"}, {"first_frame_prep": "qwen"},
                                {"conditioning_mode": "reference"}):
                client.request.reset_mock()
                result = await protocol.call_tool("animate_sprite", params | {"options": conflicting})
                self.assertTrue(result.is_error)
                client.request.assert_not_called()
            result = await protocol.call_tool("animate_sprite", {"action": "crouch", "image_base64": images[0],
                "options": {"conditioning_mode": "first_last"}})
            self.assertTrue(result.is_error)

    async def test_tools_discover_dimensions_and_send_structured_requests(self):
        client = SpriteStudioClient("http://127.0.0.1:7865", False)
        client.request = AsyncMock(return_value={"task_id": "a" * 16})
        server = create_server(client)
        tools = {tool.name: tool for tool in await server.list_tools()}
        self.assertTrue({"sprite_studio_status", "list_sprite_presets", "animate_sprite", "import_sprite_video",
                         "get_sprite_task", "get_sprite_job", "list_sprite_jobs", "export_sprite_sheet", "preview_sprite_sheet"} <= tools.keys())
        self.assertTrue({"sprite_game_capabilities", "configure_sprite_workflow", "export_game_animation",
                         "generate_guided_sprite", "generate_sprite_transition"} <= tools.keys())
        schema = tools["animate_sprite"].input_schema
        self.assertEqual(schema["$defs"]["SheetOptions"]["properties"]["frame_width"]["anyOf"][0]["minimum"], 1)
        buffer = io.BytesIO()
        Image.new("RGBA", (16, 16), (255, 0, 0, 255)).save(buffer, format="PNG")
        result = await server.call_tool("animate_sprite", {"action": "Walk in place", "image_base64": base64.b64encode(buffer.getvalue()).decode(),
                                      "sheet": {"frame_width": 32, "frame_height": 48}})
        self.assertFalse(result.is_error)
        self.assertEqual(result.structured_content["task_id"], "a" * 16)
        kwargs = client.request.call_args.kwargs
        self.assertIn('"video_frames":124', kwargs["data"]["options"])
        self.assertEqual(kwargs["files"]["reference"][0], "concept.png")
        result = await server.call_tool("export_sprite_sheet", {"job_id": "a" * 12, "sheet": {"sheet_width": 1025, "sheet_height": 769}})
        self.assertFalse(result.is_error)
        self.assertEqual(client.request.call_args.kwargs["json"]["sheet_width"], 1025)

    async def test_an_agent_can_say_which_preset_it_uses(self):
        self.assertEqual(AnimationOptions(preset_id="object_break").model_dump()["preset_id"], "object_break")
        self.assertEqual(AnimationOptions().preset_id, "")

    async def test_a_second_loop_render_keeps_what_the_clip_shows(self):
        client = SpriteStudioClient("http://127.0.0.1:7865", False)
        job = {"frames": [{"url": "/jobs/x/f.png"}] * 3, "workflow": {"profile_id": "ship", "controls": {}},
               "source": {"processing_settings": {"subject": "vehicle", "subject_name": "space ship"}}}
        client.request = AsyncMock(side_effect=lambda method, path, **kw: job if method == "GET" else {"task_id": "a" * 16})
        client.ensure_backend = AsyncMock()
        picture = io.BytesIO()
        Image.new("RGBA", (16, 16), (255, 0, 0, 255)).save(picture, format="PNG")
        served = httpx.MockTransport(lambda request: httpx.Response(200, content=picture.getvalue()))
        real = httpx.AsyncClient
        with patch("app.mcp_server.httpx.AsyncClient", lambda **kw: real(base_url=kw["base_url"], transport=served)):
            result = await create_server(client).call_tool("render_sprite_loop", {"job_id": "a" * 12, "frame": 1, "action": "It hovers"})
        self.assertFalse(result.is_error, result)
        options = json.loads(client.request.call_args.kwargs["data"]["options"])
        self.assertEqual((options["subject"], options["subject_name"], options["ending_behavior"]), ("vehicle", "space ship", "loop"))

    async def test_select_frames_enables_and_hides_timeline_positions(self):
        client = SpriteStudioClient("http://127.0.0.1:7865", False)
        curation = [{"item_id": f"i{n}", "source_id": f"s{n}", "enabled": True, "url": "x"} for n in range(5)]
        client.request = AsyncMock(side_effect=lambda method, path, **kw: {"curation": [dict(c) for c in curation]} if method == "GET" else kw["json"])
        server = create_server(client)
        result = await server.call_tool("select_sprite_frames", {"job_id": "a"*12, "drop": [1, 3]})
        self.assertFalse(result.is_error, result)
        sent = client.request.call_args.kwargs["json"]["frames"]
        self.assertEqual([f["enabled"] for f in sent], [True, False, True, False, True])
        self.assertNotIn("url", sent[0])
        await server.call_tool("select_sprite_frames", {"job_id": "a"*12, "keep": [0, 4]})
        self.assertEqual([f["enabled"] for f in client.request.call_args.kwargs["json"]["frames"]], [True, False, False, False, True])
        async with Client(server) as protocol:
            self.assertTrue((await protocol.call_tool("select_sprite_frames", {"job_id": "a"*12})).is_error)
            self.assertTrue((await protocol.call_tool("select_sprite_frames", {"job_id": "a"*12, "keep": [9]})).is_error)

    async def test_errors_surface_as_tool_errors_without_http_requests(self):
        client = SpriteStudioClient("http://127.0.0.1:7865", False)
        client.request = AsyncMock()
        server = create_server(client)
        async with Client(server) as protocol:
            for name, params in [("get_sprite_job", {"job_id": "../bad"}),
                                 ("animate_sprite", {"action": "jump", "image_base64": "not base64"}),
                                 ("export_sprite_sheet", {"job_id": "a" * 12, "sheet": {"frame_width": 0}})]:
                result = await protocol.call_tool(name, params)
                self.assertTrue(result.is_error)
        client.request.assert_not_called()

    async def test_base64_and_paths_validate_image_content(self):
        buffer = io.BytesIO()
        Image.new("RGBA", (8, 8)).save(buffer, format="PNG")
        encoded = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        self.assertEqual(image_input(None, encoded), ("concept.png", buffer.getvalue()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.png"
            path.write_bytes(buffer.getvalue())
            self.assertEqual(image_input(str(path), None)[1], buffer.getvalue())
        for path, content in [(None, None), ("x", encoded), (None, "abc!!")]:
            with self.assertRaises(ValueError):
                image_input(path, content)

    async def test_the_usual_address_follows_sprite_studio_to_another_port(self):
        with patch.object(local_server, "answers", side_effect=lambda port, *_: port == 7868):
            client = SpriteStudioClient("http://127.0.0.1:7865", False)
            await client.ensure_backend()
            self.assertEqual(client.base_url, "http://127.0.0.1:7868")
            self.assertEqual(client.absolute_urls("/jobs/x.png"), "http://127.0.0.1:7868/jobs/x.png")
            chosen = SpriteStudioClient("http://127.0.0.1:9000", False)  # an address someone chose stays as it is
            with self.assertRaisesRegex(RuntimeError, "Start SpriteTake Studio first"):
                await chosen.ensure_backend()
            self.assertEqual(chosen.base_url, "http://127.0.0.1:9000")

    async def test_autostart_waits_for_whichever_port_the_backend_gets(self):
        for exit_code, ports, error in ((None, {7867}, None), (0, {7867}, None), (1, set(), "startup failed")):
            process = Mock(poll=Mock(return_value=exit_code))  # exit code 0: it found one that is still starting
            with tempfile.TemporaryDirectory() as folder, patch("app.mcp_server.ROOT", Path(folder)), \
                    patch("app.mcp_server.subprocess.Popen", return_value=process) as popen, \
                    patch.object(local_server, "answers", side_effect=lambda port, *_: process.poll.call_count > 1 and port in ports):
                client = SpriteStudioClient("http://127.0.0.1:7865")
                if error:
                    with self.assertRaisesRegex(RuntimeError, error):
                        await client.ensure_backend()
                else:
                    await client.ensure_backend()
                    self.assertEqual(client.base_url, "http://127.0.0.1:7867")
                popen.assert_called_once()
                with self.assertRaisesRegex(RuntimeError, "Autostart picks its own port"):
                    await SpriteStudioClient("http://127.0.0.1:9000").ensure_backend()
                popen.assert_called_once()

    async def test_provider_and_layout_validation(self):
        self.assertEqual(AnimationOptions().video_frames, 124)
        self.assertEqual(AnimationOptions(video_frames=192).video_frames, 192)
        self.assertNotIn("video_model", AnimationOptions.model_fields)  # MiniMax H3 is the only engine
        for kwargs in ({"seed": str(2**64)}, {"video_frames": 50}, {"video_frames": 49}, {"video_model": "ltx23"},
                       {"video_model": "minimax_h3"}, {"quality_profile": "1024"}, {"unexpected": True}):
            with self.assertRaises(ValidationError):
                AnimationOptions(**kwargs)
        with self.assertRaises(ValueError):
            SheetOptions(sheet_width=1).check_layout(16)
        for url in ("https://example.com", "http://example.com", "http://localhost/foo", "http://user@localhost:7865"):
            with self.assertRaises(ValueError):
                SpriteStudioClient(url)


if __name__ == "__main__":
    unittest.main()
