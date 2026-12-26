import asyncio
import inspect
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from PIL import Image

import app.main as main
from app.automation import install_automation_routes
from app.pipeline import VideoInfo, load_curation, rebuild_exports
from app.game_models import CharacterProfile, Workflow
from app.game_routes import install_game_routes
from app import game_workflow as game
from app.mcp_server import SpriteStudioClient, create_server
from app import unfinished
from setup_fakes import RenderCase


class AutomationTest(unittest.IsolatedAsyncioTestCase):
    async def test_h3_two_images_reach_worker_and_survive_task_cleanup(self):
        captured = {}
        buffer = io.BytesIO()
        Image.new("RGBA", (32, 32), (0, 0, 255, 255)).save(buffer, format="PNG")
        last_png = buffer.getvalue()
        def render(*args, **kwargs):
            captured["first"] = args[0].read_bytes()
            captured["last"] = kwargs["last_frame_path"].read_bytes()
            captured["ending"] = args[13]
            result, metadata = self.render(*args)
            return result, metadata | {"last_frame_url": "last_frame.png", "prepared_last_frame_url": "prepared_last_frame.png"}
        with patch.object(main, "_generate_and_process", side_effect=render):
            response = await self.client.post("/api/automation/animate", files={"reference": ("first.png", self.png), "last_frame": ("last.png", last_png)},
                data={"action": "Crouch", "options": '{"conditioning_mode":"first_last","frame_count":3}'})
            self.assertEqual(response.status_code, 200, response.text)
            record = await self.wait_task(response.json()["task_id"])
        self.assertEqual(record["status"], "completed", record)
        self.assertEqual(captured, {"first": self.png, "last": last_png, "ending": "hold"})
        job = self.jobs / record["job_id"]
        self.assertEqual((job / "reference.png").read_bytes(), self.png)
        self.assertEqual((job / "last_frame.png").read_bytes(), last_png)
        self.assertEqual(record["result"]["generation"]["last_frame_url"], f"/jobs/{job.name}/last_frame.png")
        self.assertFalse((self.root / "automation" / record["task_id"] / "last.png").exists())

    async def test_an_agent_can_animate_something_that_is_not_a_character(self):
        real, seen = inspect.signature(main._generate_and_process), []
        def render(*args, **kwargs):
            seen.append(real.bind(*args, **kwargs).arguments)
            return self.render(*args)
        for options in ({"subject": "effect", "subject_name": "grenade", "ending_behavior": "vanish", "conditioning_mode": "first_frame"}, {}):
            with patch.object(main, "_generate_and_process", side_effect=render):
                response = await self.client.post("/api/automation/animate", files={"reference": ("grenade.png", self.png)},
                                                  data={"action": "It explodes", "options": json.dumps(options | {"frame_count": 3})})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual((await self.wait_task(response.json()["task_id"]))["status"], "completed")
        effect, character = seen
        self.assertEqual((effect["subject"], effect["subject_name"], effect["position_lock"], effect["background_hex"], effect["framing"]["centred"]),
                         ("effect", "grenade", False, "#ff00ff", True))
        self.assertIn("grenade", effect["effective_prompt"])
        self.assertEqual((character.get("subject", "character"), character["position_lock"], character.get("background_hex"), character.get("framing") or {}),
                         ("character", True, None, {}))
        with patch.object(main, "_generate_and_process") as untouched:
            for wrong in ({"subject": "ghost"}, {"subject": "effect", "background_mode": "video_matte"}, {"room": "huge"}):
                response = await self.client.post("/api/automation/animate", files={"reference": ("grenade.png", self.png)},
                                                  data={"action": "It explodes", "options": json.dumps(wrong)})
                if "background_mode" in wrong:  # refused by the render route: the task says why
                    failed = await self.wait_task(response.json()["task_id"])
                    self.assertEqual(failed["status"], "failed")
                    self.assertIn("solid outline", json.dumps(failed))
                else:
                    self.assertEqual(response.status_code, 422, wrong)
            untouched.assert_not_called()

    async def test_missing_empty_or_conflicting_last_frame_fails_before_render(self):
        options = '{"conditioning_mode":"first_last"}'
        with patch.object(main, "_generate_and_process") as render:
            for files, settings in [({"reference": ("first.png", self.png)}, options),
                    ({"reference": ("first.png", self.png), "last_frame": ("last.png", b"")}, options),
                    ({"reference": ("first.png", self.png), "last_frame": ("last.png", self.png)}, '{}'),
                    ({"reference": ("first.png", self.png), "last_frame": ("last.png", self.png)}, '{"conditioning_mode":"first_last","ending_behavior":"loop"}')]:
                response = await self.client.post("/api/automation/animate", files=files, data={"action": "Crouch", "options": settings})
                self.assertEqual(response.status_code, 422, response.text)
            render.assert_not_called()
        self.assertFalse(self.app.state.automation_tasks)

    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.jobs = self.root / "jobs"
        self.jobs.mkdir()
        self.app = FastAPI()
        paths = {"/api/generate", "/api/export", "/api/process", "/api/unfinished/{job_id}"}
        self.app.router.routes.extend(route for route in main.app.router.routes if getattr(route, "path", None) in paths)
        install_automation_routes(self.app, self.root, self.jobs, main.GENERATION_LOCK)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")
        ready = self.root / "ready-model"
        ready.touch()
        self.patches = [patch.object(main, "JOBS_DIR", self.jobs),
                        patch.object(main, "MODEL_PATHS", {key: ready for key in main.MODEL_PATHS}),
                        patch.object(main.packs, "active", lambda: main.packs.get(main.packs.H3))]
        for item in self.patches:
            item.start()
        buffer = io.BytesIO()
        Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(buffer, format="PNG")
        self.png = buffer.getvalue()

    async def asyncTearDown(self):
        tasks = list(self.app.state.automation_tasks.values())
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.client.aclose()
        for item in self.patches:
            item.stop()
        self.temp.cleanup()

    def render(self, reference_path, job_dir, prompt, seed, video_frames, count, *args):
        master = job_dir / "master_frames"
        master.mkdir()
        for i in range(count):
            Image.new("RGBA", (64, 64), (255, i, 0, 255)).save(master / f"frame_{i:03d}.png")
        export = rebuild_exports(job_dir, load_curation(job_dir), 4, 12)
        return (VideoInfo(64, 64, 24, 49, 49/24, list(range(count))), export), {"resolved_seed": str(seed)}

    async def wait_task(self, task_id):
        task = self.app.state.automation_tasks.get(task_id)
        if task:
            await asyncio.wait_for(task, timeout=10)
        return (await self.client.get(f"/api/automation/tasks/{task_id}")).json()

    async def test_real_generation_route_runs_in_background_and_exports_exact_sheet(self):
        gate = threading.Event()
        def render(*args, **kwargs):
            gate.wait(timeout=5)
            return self.render(*args)
        with patch.object(main, "_generate_and_process", side_effect=render):
            response = await self.client.post("/api/automation/animate", files={"reference": ("concept.png", self.png)},
                        data={"action": "Walk in place", "options": '{"frame_count":5}',
                              "sheet": '{"columns":3,"sheet_width":101,"sheet_height":83}'})
            self.assertEqual(response.status_code, 200, response.text)
            task_id = response.json()["task_id"]
            second = await self.client.post("/api/automation/animate", files={"reference": ("concept.png", self.png)}, data={"action": "Jump"})
            self.assertEqual(second.status_code, 409)
            gate.set()
            record = await self.wait_task(task_id)
        self.assertEqual(record["status"], "completed", record)
        export = record["result"]["export"]
        self.assertEqual((export["sheet_width"], export["sheet_height"]), (101, 83))
        self.assertEqual((export["frame_width"], export["frame_height"]), (33, 41))
        persisted = json.loads((self.root / "automation" / task_id / "task.json").read_text())
        self.assertEqual(persisted["status"], "completed")
        self.assertFalse((self.root / "automation" / task_id / "input.png").exists())

    async def test_validation_fails_before_starting_render(self):
        for data in ({"action": ""}, {"action": "jump", "options": '{"seed":"bad"}'},
                     {"action": "jump", "sheet": '{"sheet_width":1}'}, {"action": "jump", "options": '{"unknown":1}'}):
            response = await self.client.post("/api/automation/animate", files={"reference": ("concept.png", self.png)}, data=data)
            self.assertEqual(response.status_code, 422, response.text)
        self.assertFalse(self.app.state.automation_tasks)

    async def test_game_export_mcp_uses_same_backend_task_and_manifest_as_http(self):
        job = self.jobs / ("a" * 12)
        job.mkdir()
        self.render(None, job, "", 0, 49, 3)
        game.write_json(job / "source.json", {"source_fps": 24, "selected_indices": [0, 1, 2], "duration_seconds": 1})
        workflow = Workflow(profile_id="test")
        profile = CharacterProfile(character_id="test", profile_id="test", standing_height=64)
        game.save_workflow(job, workflow, profile)
        install_game_routes(self.app, self.root, self.jobs)
        bridge = SpriteStudioClient("http://127.0.0.1:7865", False)
        async def request(method, path, **kwargs):
            response = await self.client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()
        bridge.request = request
        server = create_server(bridge)
        tool = await server.call_tool("export_game_animation", {"job_id": job.name, "options": {"mode": "atlas"}})
        self.assertFalse(tool.is_error, tool)
        completed = await self.wait_task(tool.structured_content["task_id"])
        self.assertEqual(completed["status"], "completed", completed)
        result = completed["result"]
        manifest = game.read_json(Path(result["asset_path"]) / "animation.json")
        self.assertEqual(manifest["timing"]["duration_seconds"], 1)
        self.assertEqual(manifest["timing"]["frame_count"], 3)
        self.assertEqual(completed["settings"]["arguments"]["gutter"], 2)
        strict = await server.call_tool("export_game_animation", {"job_id": job.name, "options": {"strict": True}})
        failed = await self.wait_task(strict.structured_content["task_id"])
        self.assertEqual(failed["status"], "failed")
        self.assertIn("Strict delivery blocked", failed["error"])
        self.assertEqual(failed["job_id"], job.name)

    async def test_an_agent_can_finish_a_render_whose_last_step_failed(self):
        def render(reference, job_dir, *args, **kwargs):
            RenderCase.video(None, {}, job_dir / "source.mp4")
            unfinished.note(job_dir, settings={"frame_count": 4, "columns": 2, "cell_size": 64, "background_mode": "rembg"}, generation={})
            raise RuntimeError("No background model")
        with patch.object(main, "_generate_and_process", side_effect=render):
            response = await self.client.post("/api/automation/animate", files={"reference": ("concept.png", self.png)},
                data={"action": "Jump", "options": '{"frame_count": 4}', "sheet": '{"columns": 4, "frame_width": 40, "frame_height": 50}'})
            record = await self.wait_task(response.json()["task_id"])
        job_id = record["unfinished_job_id"]
        self.assertEqual(record["status"], "failed")
        backend = SpriteStudioClient("http://127.0.0.1:7865", False)
        async def request(method, path, **kwargs):
            response = await self.client.request(method, path, **kwargs)
            self.assertFalse(response.is_error, response.text)
            return response.json()
        backend.request = request
        server = create_server(backend)
        listed = await server.call_tool("list_sprite_jobs", {})
        self.assertEqual([item["job_id"] for item in listed.structured_content["unfinished"]], [job_id])
        started = await server.call_tool("finish_sprite_render", {"job_id": job_id, "background_mode": "chroma"})
        finished = await self.wait_task(started.structured_content["task_id"])
        self.assertEqual((finished["status"], finished["job_id"]), ("completed", job_id), finished)
        made = finished["result"]["export"]
        self.assertEqual((made["frame_count"], finished["result"]["generation"]["action"]), (4, "Jump"))
        self.assertEqual((made["sheet_width"], made["sheet_height"]), (160, 50))  # the sheet asked for with the render

    async def test_failed_generation_and_restart_have_machine_readable_states(self):
        with patch.object(main, "_generate_and_process", side_effect=RuntimeError("GPU unavailable")):
            response = await self.client.post("/api/automation/animate", files={"reference": ("concept.png", self.png)}, data={"action": "Jump"})
            record = await self.wait_task(response.json()["task_id"])
        self.assertEqual(record["status"], "failed")
        self.assertIn("GPU unavailable", record["error"])
        task_id = "a" * 16
        folder = self.root / "automation" / task_id
        folder.mkdir()
        (folder / "task.json").write_text(json.dumps({"task_id": task_id, "status": "running", "kind": "animate"}))
        response = await self.client.get(f"/api/automation/tasks/{task_id}")
        self.assertEqual(response.json()["status"], "interrupted")
        self.assertIn("finish_sprite_render", response.json()["error"])  # its video may be there: do not render again
        done = self.jobs / ("c" * 12)
        done.mkdir()
        (done / "manifest.json").write_text("{}")
        (folder / "task.json").write_text(json.dumps({"task_id": task_id, "status": "running", "kind": "animate", "job_id": done.name}))
        self.assertIn("get_sprite_job", (await self.client.get(f"/api/automation/tasks/{task_id}")).json()["error"])
        self.assertEqual((await self.client.get("/api/automation/tasks/bad")).status_code, 400)


if __name__ == "__main__":
    unittest.main()
