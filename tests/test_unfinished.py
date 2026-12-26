"""A finished video is never lost to a step that comes after it, and its frames can be made later."""
import asyncio
import io
import json
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app import comfy_client, main, unfinished
from app.game_routes import install_game_routes
from setup_fakes import RenderCase
from test_refine import TransitionTests


class KeptVideoTest(RenderCase):
    def setUp(self):
        super().setUp()
        self.jobs = main.JOBS_DIR
        self.client = TestClient(main.app)

    def failing(self, error=RuntimeError("The background model could not be downloaded")):
        """The background step fails for AI removal, as it does without a network; every other mode works."""
        real = main.process_video

        def process(video, job, **settings):
            if settings["background_mode"] == "rembg":
                (job / "master_frames").mkdir(exist_ok=True)  # what a half-done try leaves behind
                for n in range(9):
                    Image.new("RGBA", (8, 8)).save(job / "master_frames" / f"frame_{n:03d}.png")
                raise error
            return real(video, job, **settings)
        return patch.object(main, "process_video", side_effect=process)

    def lose(self, **data):
        with self.failing():
            response = self.generate(**{"conditioning_mode": "first_frame", "ending_behavior": "hold", "background_mode": "rembg", "seed": "77", **data})
        self.assertEqual(response.status_code, 400, response.text)
        return response.json()

    def waiting(self):
        return self.client.get("/api/unfinished").json()["renders"]

    def test_the_video_stays_and_gives_the_animation_without_a_new_render(self):
        answer = self.lose()
        job_id = answer["unfinished_job_id"]
        self.assertTrue(answer["detail"].startswith("The background model could not be downloaded. The finished video is kept"), answer)
        self.assertGreater((self.jobs / job_id / "source.mp4").stat().st_size, 1000)
        offer, = self.waiting()
        self.assertEqual((offer["job_id"], offer["title"], offer["background_mode"], offer["frame_count"]), (job_id, "walk forward", "rembg", 4))
        self.assertEqual(offer["error"], "The background model could not be downloaded")
        self.assertEqual(self.client.get(offer["video_url"].replace("/jobs/", "/api/jobs/").removesuffix("/source.mp4")).status_code, 404)
        self.assertEqual(self.client.get("/api/jobs").json()["total"], 0)  # it is not an animation yet

        response = self.client.post(f"/api/unfinished/{job_id}", json={"background_mode": "chroma"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.queued), 1)
        made = response.json()
        self.assertEqual((len(made["frames"]), made["export"]["frame_count"]), (4, 4))  # none of the nine left behind
        self.assertEqual(self.waiting(), [])
        self.assertFalse((self.jobs / job_id / "unfinished.json").exists())
        opened = self.client.get(f"/api/jobs/{job_id}").json()
        self.assertEqual(opened["source"]["processing_settings"]["background_mode"], "chroma")

        # Nothing about it differs from an animation whose steps all went well.
        straight = self.generate(conditioning_mode="first_frame", ending_behavior="hold", seed="77").json()
        differs = {key for key in straight["generation"].keys() | made["generation"].keys()
                   if straight["generation"].get(key) != made["generation"].get(key)}
        self.assertEqual(differs, {"prepared_reference_url"})  # the folder's name is in it

    def test_a_render_that_gave_no_video_leaves_nothing(self):
        with patch.object(main, "wait_for_prompt", side_effect=RuntimeError("Out of memory")):
            answer = self.generate(conditioning_mode="first_frame", ending_behavior="hold").json()
        self.assertEqual(answer, {"detail": "Out of memory"})
        self.assertEqual((list(self.jobs.iterdir()), self.waiting()), ([], []))

    def test_a_cancel_after_the_video_keeps_it(self):
        def cancelled(*args, **settings):
            main.CANCELLATION_EVENT.set()
            raise RuntimeError("Connection refused")
        self.addCleanup(main.CANCELLATION_EVENT.clear)
        with patch.object(main, "process_video", side_effect=cancelled):
            answer = self.generate(conditioning_mode="first_frame", ending_behavior="hold").json()
        self.assertTrue(answer["detail"].startswith("Generation cancelled."), answer)
        self.assertEqual(main.activity_snapshot()["stage"], "cancelled")
        self.assertEqual(self.waiting()[0]["job_id"], answer["unfinished_job_id"])
        self.assertEqual(self.client.post(f"/api/unfinished/{answer['unfinished_job_id']}").status_code, 200)

    def test_the_app_closing_halfway_loses_nothing(self):
        seen = {}

        def closing(video, job, **settings):
            seen.update(busy=self.waiting(), refused=self.client.delete(f"/api/unfinished/{job.name}").status_code,
                        folder=job, record=json.loads((job / "unfinished.json").read_text(encoding="utf-8")))
            raise asyncio.CancelledError  # not an error the route could answer: the program ends here
        with patch.object(main, "process_video", side_effect=closing), self.assertRaises(BaseException):
            self.generate(conditioning_mode="first_frame", ending_behavior="hold")
        self.assertEqual((seen["busy"], seen["refused"]), ([], 404))  # not offered, nor deleted, while it is being worked on
        self.assertEqual(seen["record"]["generation"]["action"], "walk forward")
        unfinished._busy.clear()  # a new start of the program
        offer, = self.waiting()
        self.assertEqual((offer["job_id"], offer["error"]), (seen["folder"].name, None))
        self.assertEqual(self.client.post(f"/api/unfinished/{offer['job_id']}", json={"frame_count": 6}).json()["export"]["frame_count"], 6)

    def test_the_app_closing_on_an_agent_still_finishes_the_animation(self):
        """Closing cancels the request of an agent, but not the thread that is making the frames."""
        making, real, image = threading.Event(), main.process_video, io.BytesIO()
        Image.new("RGB", (600, 600), (90, 20, 20)).save(image, "PNG")

        def slow(*args, **settings):
            making.set()
            time.sleep(.5)
            return real(*args, **settings)

        async def session():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
                asyncio.create_task(client.post("/api/generate", files={"reference": ("a.png", image.getvalue(), "image/png")},
                    data={"action": "walk forward", "frame_count": "4", "conditioning_mode": "first_frame", "ending_behavior": "hold", "seed": "77"}))
                while not making.is_set():
                    await asyncio.sleep(.02)
        with patch.object(main, "process_video", side_effect=slow):
            asyncio.run(session())
            for thread in threading.enumerate():
                if "AnyIO" in thread.name:
                    thread.join(20)
        folder, = self.jobs.iterdir()
        made = self.client.get(f"/api/jobs/{folder.name}").json()["generation"]
        self.assertEqual((made["action"], made["resolved_seed"], made["render_width"]), ("walk forward", "77", 640))
        self.assertEqual((self.waiting(), unfinished._busy, (folder / "unfinished.json").exists()), ([], set(), False))

    def test_a_second_failure_keeps_it_too(self):
        job_id = self.lose()["unfinished_job_id"]
        with self.failing(OSError("No space left on device")):
            again = self.client.post(f"/api/unfinished/{job_id}")
        self.assertEqual((again.status_code, again.json()["unfinished_job_id"]), (400, job_id))
        self.assertEqual(self.waiting()[0]["error"], "No space left on device")
        self.assertFalse(main.GENERATION_LOCK.locked())

    def test_a_failure_of_the_very_last_step_keeps_it_offered(self):
        """The manifest is there by then, so the job would otherwise pass for a finished animation."""
        for step in ("_write_generation_metadata", "_cut_frames"):
            real = getattr(main, step)

            def late(*args, **kwargs):
                real(*args, **kwargs)
                raise PermissionError("Access is denied")
            with self.subTest(step), patch.object(main, step, side_effect=late):
                answer = self.generate(conditioning_mode="first_frame", ending_behavior="hold").json()
                self.assertEqual(answer["reason"], "Access is denied")
                again = self.client.post(f"/api/unfinished/{answer['unfinished_job_id']}").json()
                self.assertEqual(again["unfinished_job_id"], answer["unfinished_job_id"])
            self.assertEqual([item["job_id"] for item in self.waiting()], [answer["unfinished_job_id"]])
            made = self.client.post(f"/api/unfinished/{answer['unfinished_job_id']}")
            self.assertEqual((made.status_code, made.json()["generation"]["action"]), (200, "walk forward"))
            self.assertEqual((self.waiting(), unfinished._busy), ([], set()))

    def test_a_full_disk_cannot_hide_the_reason_or_the_video(self):
        real = unfinished._write

        def full(job_dir, record):
            if "error" in record:
                raise OSError("No space left on device")
            real(job_dir, record)
        with patch.object(unfinished, "_write", side_effect=full):
            answer = self.lose()
        self.assertEqual(answer["reason"], "The background model could not be downloaded")
        self.assertEqual((self.waiting()[0]["job_id"], self.waiting()[0]["error"]), (answer["unfinished_job_id"], answer["reason"]))

    def test_says_where_the_video_is_when_it_cannot_be_offered(self):
        def stuck(*args, **settings):
            (args[1] / "manifest.json").mkdir()  # cannot be removed as a file, as one that another program holds
            (args[1] / "manifest.json" / "x").touch()
            raise RuntimeError("Broken")
        with patch.object(main, "process_video", side_effect=stuck), patch.object(unfinished, "_can_finish", return_value=False), \
                patch.object(time, "sleep"):
            answer = self.generate(conditioning_mode="first_frame", ending_behavior="hold").json()
        self.assertNotIn("unfinished_job_id", answer)
        folder, = self.jobs.iterdir()
        self.assertIn(str(folder), answer["detail"])
        self.assertTrue((folder / "source.mp4").is_file())

    def test_a_video_being_deleted_cannot_be_finished_meanwhile(self):
        job_id = self.lose()["unfinished_job_id"]
        seen = []
        held, trying = open(self.jobs / job_id / "source.mp4", "rb"), threading.Event()

        def wait(_seconds):  # the player still has the video open, and someone else presses Make the frames
            trying.set()
            seen.append(self.client.post(f"/api/unfinished/{job_id}").status_code)
            held.close()
        real = Path.rename

        def rename(path, target):
            if not held.closed:
                raise PermissionError
            return real(path, target)
        with patch.object(unfinished.time, "sleep", side_effect=wait), patch.object(Path, "rename", rename):
            self.assertEqual(self.client.delete(f"/api/unfinished/{job_id}").json(), {"deleted": True})
        self.assertEqual((seen, list(self.jobs.iterdir()), unfinished._busy), ([404], [], set()))

    def test_refuses_what_makes_no_sense(self):
        job_id = self.lose()["unfinished_job_id"]
        self.assertEqual(self.client.post(f"/api/unfinished/{job_id}", json={"background_mode": "magic"}).status_code, 422)
        self.assertEqual(self.client.post(f"/api/unfinished/{job_id}", json={"frame_count": 1}).status_code, 422)
        with main.GENERATION_LOCK:
            self.assertEqual(self.client.post(f"/api/unfinished/{job_id}").status_code, 409)
        done = self.generate(conditioning_mode="first_frame", ending_behavior="hold").json()["job_id"]
        for name in (done, "0" * 12, "..", "%2e%2e"):  # a finished animation can be neither redone nor deleted here
            self.assertIn(self.client.post(f"/api/unfinished/{name}").status_code, (404, 405), name)
            self.assertIn(self.client.delete(f"/api/unfinished/{name}").status_code, (404, 405), name)
        self.assertTrue((self.jobs / done / "manifest.json").is_file())
        self.assertEqual(len(self.waiting()), 1)

    def test_deletes_only_when_asked_and_all_of_it_or_nothing(self):
        job_id = self.lose()["unfinished_job_id"]
        with patch.object(Path, "rename", side_effect=PermissionError), patch.object(time, "sleep"):
            self.assertEqual(self.client.delete(f"/api/unfinished/{job_id}").status_code, 409)
        self.assertEqual(len(self.waiting()), 1)
        self.assertEqual(self.client.delete(f"/api/unfinished/{job_id}").json(), {"deleted": True})
        self.assertEqual((list(self.jobs.iterdir()), self.waiting()), ([], []))

    def test_a_guided_render_is_kept_as_well(self):
        import copy
        from app import packs, settings
        from setup_fakes import WAN_I2V, WAN_INPUTS, WAN_RENDER
        graph = copy.deepcopy(WAN_I2V) | {"13": {"class_type": "LoadVideo", "inputs": {"file": "a.mp4"}}}
        packs.add_workflow("Mover", "guided", graph, WAN_INPUTS | {"motion_video": [("13", "file")]}, WAN_RENDER)
        settings.save(pack="mover")
        clip = self.video({}, self.folder / "clip.mp4").read_bytes()
        image = io.BytesIO()
        Image.new("RGB", (600, 600), (90, 20, 20)).save(image, "PNG")
        with self.failing():
            response = self.client.post("/api/generate-guided", data={"action": "walk", "frame_count": "4", "background_mode": "rembg"},
                                        files={"reference": ("a.png", image.getvalue(), "image/png"), "driving_video": ("c.mp4", clip, "video/mp4")})
        made = self.client.post(f"/api/unfinished/{response.json()['unfinished_job_id']}", json={"background_mode": "none"}).json()["generation"]
        self.assertEqual((made["generation_mode"], made["video_model"], made["driving_reference_treatment"]), ("guided", "mover", "looped_to_length"))


class CopyTest(unittest.TestCase):
    HISTORY = {"outputs": {"9": {"videos": [{"filename": "hero_0001.mp4", "subfolder": "SpriteStudio", "type": "output"}]}}}

    def test_a_half_copied_video_is_not_taken_for_a_finished_one(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "source.mp4"
            with patch.object(comfy_client.urllib.request, "urlopen", side_effect=urllib.error.URLError("refused")), \
                    self.assertRaisesRegex(comfy_client.ComfyJobError, "could not be copied.*still in .*SpriteStudio as hero_0001.mp4"):
                comfy_client.download_generated_video(self.HISTORY, target)
            with patch.object(comfy_client.urllib.request, "urlopen", return_value=io.BytesIO(b"film")), \
                    patch.object(Path, "write_bytes", side_effect=OSError("No space left on device")), \
                    self.assertRaisesRegex(comfy_client.ComfyJobError, "No space left"):
                comfy_client.download_generated_video(self.HISTORY, target)
            self.assertEqual(list(Path(folder).iterdir()), [])
            with patch.object(comfy_client.urllib.request, "urlopen", return_value=io.BytesIO(b"film")):
                comfy_client.download_generated_video(self.HISTORY, target)
            self.assertEqual([path.name for path in Path(folder).iterdir()], ["source.mp4"])

    def test_waits_for_a_program_that_is_looking_into_the_new_file(self):
        with tempfile.TemporaryDirectory() as folder:
            target, held = Path(folder) / "source.mp4", []

            def look(path, data, write=Path.write_bytes):
                write(path, data)
                held.append(open(path, "rb"))
            with patch.object(comfy_client.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(b"film")), \
                    patch.object(Path, "write_bytes", look):
                with patch.object(time, "sleep", side_effect=lambda _: held[-1].close()):
                    comfy_client.download_generated_video(self.HISTORY, target)
                self.assertEqual(target.read_bytes(), b"film")
                target.unlink()
                with patch.object(time, "sleep"), patch.object(comfy_client.os, "replace", side_effect=PermissionError("in use")), \
                        self.assertRaisesRegex(comfy_client.ComfyJobError, "still in .*SpriteStudio as hero_0001.mp4"):
                    comfy_client.download_generated_video(self.HISTORY, target)
                held[-1].close()


class KeptTransitionTest(unittest.TestCase):
    setUp, tearDown, stand_clip = TransitionTests.setUp, TransitionTests.tearDown, TransitionTests.stand_clip

    def transition(self, worker):
        first, frames = self.stand_clip("aaaaaaaaaaaa", [55, 56, 55])
        app = FastAPI()
        install_game_routes(app, self.root, self.jobs)
        ends = [{"job_id": first.name, "source_id": frames[n]["source_id"]} for n in (0, -1)]
        with patch.object(main, "_generate_inbetween", side_effect=worker), patch.object(main, "_require_h3_endpoints"), \
                patch.object(main, "JOBS_DIR", self.jobs):
            try:
                response = TestClient(app).post("/api/game/transitions", json={"first": ends[0], "last": ends[1], "prompt": "She sits down", "guide": "none"})
            except BaseException:  # the program ended halfway; this is its next start
                self.assertEqual(self.waiting(), [])
                unfinished._busy.clear()
                return None, self.waiting()
            self.assertEqual(response.status_code, 422, response.text)
            return response.json(), self.waiting()

    def waiting(self):
        return TestClient(main.app).get("/api/unfinished").json()["renders"]

    @staticmethod
    def arrived(error):
        def worker(target, *args, **kwargs):
            (target / "generated_videos").mkdir()
            RenderCase.video(None, {}, target / "generated_videos" / "h3_1.mp4")
            (target / "generated_frames").mkdir()
            Image.new("RGBA", (8, 8)).save(target / "generated_frames" / "generated_1.png")
            raise error
        return worker

    def finish(self, job_id):
        with patch.object(main, "JOBS_DIR", self.jobs):
            return TestClient(main.app).post(f"/api/unfinished/{job_id}")

    def test_the_app_closing_before_the_clips_are_joined_loses_nothing(self):
        _, (offer,) = self.transition(self.arrived(asyncio.CancelledError()))
        self.assertEqual((offer["title"], offer["error"], offer["video_url"]), ("She sits down", None, f"/jobs/{offer['job_id']}/source.mp4"))
        self.assertEqual(self.finish(offer["job_id"]).status_code, 200)

    def test_a_full_disk_does_not_lose_a_transition(self):
        real = unfinished._write

        def full(job_dir, record):
            if "error" in record:
                raise OSError("No space left on device")
            real(job_dir, record)
        with patch.object(unfinished, "_write", side_effect=full), patch("shutil.copy2", side_effect=OSError("No space left on device")):
            answer, (offer,) = self.transition(self.arrived(OSError("No space left on device")))
        self.assertEqual((answer["reason"], answer["unfinished_job_id"]), ("No space left on device", offer["job_id"]))
        self.assertEqual(self.finish(offer["job_id"]).status_code, 200)

    def test_a_transition_that_cannot_join_the_clips_opens_as_its_own_animation(self):
        answer, renders = self.transition(self.arrived(RuntimeError("The backdrop changed colour.")))
        self.assertEqual([(item["job_id"], item["title"]) for item in renders], [(answer["unfinished_job_id"], "She sits down")])
        made = self.finish(answer["unfinished_job_id"])
        self.assertEqual(made.status_code, 200, made.text)
        self.assertEqual(({frame["kind"] for frame in made.json()["frames"]}, made.json()["calibrated_workflow"]), ({"original"}, False))
        self.assertEqual(made.json()["source"]["width"], 640)

    def test_a_transition_without_a_video_leaves_nothing(self):
        def worker(*args, **kwargs):
            raise RuntimeError("Out of memory")
        answer, renders = self.transition(worker)
        self.assertEqual((answer, renders), ({"detail": "Out of memory"}, []))
        self.assertEqual([path.name for path in self.jobs.iterdir()], ["aaaaaaaaaaaa"])


if __name__ == "__main__":
    unittest.main()
