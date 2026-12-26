"""What is made from a finished clip later (new frames, a recut, a transition), a followed clip and an import, for sprites that are not characters."""
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app import main, packs, quality, subjects
from app.game_routes import install_game_routes
from setup_fakes import SetupCase
from test_subjects import clip, pieces, png, ship

GREEN, SMOKE = (60, 140, 50), (128, 128, 128)


class Afterwards(SetupCase):
    """MiniMax H3 with only ComfyUI pretended: what is made from a finished job later follows its kind and its backdrop."""

    def setUp(self):
        super().setUp()
        self.connect()
        self.jobs, data, model = self.folder / "jobs", self.folder / "data", self.folder / "model"
        self.jobs.mkdir()
        data.mkdir()
        model.write_bytes(b"x")
        self.uploads, self.render = {}, None
        for name, value in (("JOBS_DIR", self.jobs), ("DATA_DIR", data), ("MODEL_PATHS", {key: model for key in main.MODEL_PATHS}),
                            ("ensure_comfy_running", lambda: None), ("free_memory", lambda *a, **k: None), ("upload_image", self.upload),
                            ("queue_prompt", lambda graph: "id"), ("wait_for_prompt", lambda prompt_id: {}), ("download_generated_video", self.video)):
            patcher = patch.object(main, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client, app = TestClient(main.app), FastAPI()
        install_game_routes(app, data, self.jobs)
        self.game = TestClient(app)
        answer = self.game.post("/api/game/profiles", json={"character_id": "thing", "profile_id": "thing", "standing_height": 170, "physical_height_metres": 1.7,
                                                            "reference_transform": {"scale": 1, "translation": {"x": 184, "y": 184}}})
        self.assertEqual(answer.status_code, 200, answer.text)

    def upload(self, path):
        if Path(path).suffix == ".png":
            self.uploads[Path(path).name] = np.asarray(Image.open(path).convert("RGB"))
        return Path(path).name

    def video(self, history, destination):
        writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), 24, (768, 768))
        for frame in self.render():
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        return destination

    def bursting(self):
        """The green thing, one frame filled by the flash, then grey smoke, on the colour the picture was sent on."""
        back = self.uploads["prepared_reference.png"][2, 2]
        for n in range(8):
            frame = np.full((768, 768, 3), back, np.uint8)
            if n < 2:
                cv2.rectangle(frame, (330, 300), (430, 470), GREEN, -1)
            elif n == 2:
                frame[:] = (255, 250, 235)
            else:
                cv2.circle(frame, (384, 384), 60 + 10 * n, tuple(int(c) for c in np.array(SMOKE) * .85 + back * .15), -1)
            yield frame

    def make(self, calibrated=True, **fields):
        self.render = self.bursting
        if calibrated:
            fields["workflow"] = json.dumps({"profile_id": "thing", "controls": {"motion_mode": "idle"}})
        answer = self.client.post("/api/generate", files={"reference": ("a.png", png((*GREEN, 255)), "image/png")},
                                  data={"action": "It bursts.", "frame_count": "8", "cell_size": "64"} | fields)
        self.assertEqual(answer.status_code, 200, answer.text)
        return answer.json(), self.jobs / answer.json()["job_id"]

    @staticmethod
    def visible(picture: Path) -> float:
        return float((np.asarray(Image.open(picture))[..., 3] > 40).mean())

    def endpoints(self, count):
        return lambda: [self.uploads["first.png"]] * count + [self.uploads["last.png"]] * count

    def test_new_frames_and_a_recut_keep_the_smoke_and_the_flash(self):
        for kind, ending in (("effect", "hold"), ("creature", "vanish")):
            made, job = self.make(subject=kind, subject_name="thing", ending_behavior=ending)
            self.assertEqual(made["generation"]["background_hex"], "#ff00ff", kind)
            masters = sorted((job / "master_frames").glob("*.png"))
            before = [self.visible(master) for master in masters]
            self.assertGreater(before[2], .9, kind)  # the flash
            items = [frame["item_id"] for frame in made["curation"]]
            self.render = self.endpoints(12)
            between = self.client.post(f"/api/jobs/{job.name}/inbetween", json={"first_item_id": items[4], "last_item_id": items[5], "frame_count": 1})
            self.assertEqual(between.status_code, 200, between.text)
            self.assertIn("#ff00ff", between.json()["effective_prompt"])
            self.assertIn("thing", between.json()["effective_prompt"])
            added = job / between.json()["generated_source"]["url"].split(f"{job.name}/")[1]
            self.assertAlmostEqual(self.visible(added), before[4], delta=.05)
            recut = self.game.post(f"/api/game/jobs/{job.name}/rekey", json={})
            self.assertEqual(recut.status_code, 200, recut.text)
            self.assertAlmostEqual(self.visible(added), before[4], delta=.05)
            for master, was in zip(masters, before):
                self.assertAlmostEqual(self.visible(master), was, delta=.03, msg=f"{kind} {master.name}")
            self.assertEqual(subjects.of(job), (kind, "thing"))

    def test_a_character_keeps_its_grey(self):
        made, job = self.make(ending_behavior="hold")
        self.assertIsNone(made["generation"]["background_hex"])
        self.assertEqual((subjects.key_of(job), subjects.screen_of(job, job / "reference.png")), (None, None))

    def test_a_body_that_comes_apart_is_not_asked_to_stand_whole_between_two_clouds(self):
        for calibrated in (True, False):
            made, job = self.make(calibrated, subject="creature", subject_name="ghost", ending_behavior="vanish")
            items = [frame["item_id"] for frame in made["curation"]]
            self.render = self.endpoints(12)
            between = self.client.post(f"/api/jobs/{job.name}/inbetween", json={"first_item_id": items[2], "last_item_id": items[3], "frame_count": 3})
            self.assertEqual(between.status_code, 200, between.text)  # the flash fills the frame: no lost backdrop
            self.assertIn("ghost", between.json()["effective_prompt"])
            self.assertNotRegex(between.json()["effective_prompt"], "full body|whole body|full ghost|anatomy|pose")
            if calibrated:  # but a backdrop that turned black is lost
                self.render = lambda: [cv2.circle(np.zeros((768, 768, 3), np.uint8), (384, 384), 120, SMOKE, -1)] * 24
                lost = self.client.post(f"/api/jobs/{job.name}/inbetween", json={"first_item_id": items[4], "last_item_id": items[5], "frame_count": 3})
                self.assertEqual(lost.status_code, 400, lost.text)
                self.assertIn("lost the #ff00ff backdrop", lost.text)

    def test_a_recut_uses_the_colour_a_later_frame_was_rendered_on(self):
        made, job = self.make(subject="object", subject_name="thing", ending_behavior="hold")
        generation = json.loads((job / "generation.json").read_text(encoding="utf-8"))
        (job / "generation.json").write_text(json.dumps(generation | {"background_hex": "#00ff00"}), encoding="utf-8")  # as if on a green screen
        items = [frame["item_id"] for frame in made["curation"]]
        self.render = self.endpoints(12)
        between = self.client.post(f"/api/jobs/{job.name}/inbetween", json={"first_item_id": items[0], "last_item_id": items[1], "frame_count": 1})
        self.assertEqual(between.status_code, 200, between.text)
        added = job / between.json()["generated_source"]["url"].split(f"{job.name}/")[1]
        before = self.visible(added)
        self.assertLess(before, .2)
        for _ in range(2):  # a second recut does not take over the clip's threshold either
            self.assertEqual(self.game.post(f"/api/game/jobs/{job.name}/rekey", json={}).status_code, 200)
            self.assertAlmostEqual(self.visible(added), before, delta=.01)

    def test_a_transition_to_a_clip_that_has_the_colour_itself_takes_another(self):
        magenta = png((255, 40, 250, 255))
        made, job = self.make(subject="effect", subject_name="flame", ending_behavior="hold")
        self.assertEqual(subjects.screen_of(job, job / "reference.png", job / "reference.png"), "#ff00ff")
        (job / "pink.png").write_bytes(magenta)
        self.assertEqual(subjects.screen_of(job, job / "master_frames/frame_004.png", job / "pink.png"), "#00ff00")
        answer = self.client.post("/api/backdrop", files={"picture": ("a.png", png((60, 160, 50, 255)), "image/png"), "last": ("b.png", magenta, "image/png")})
        self.assertEqual(answer.json()["background_hex"], "#0000ff")  # green in one, magenta in the other

    def test_a_transition_takes_the_first_clips_backdrop(self):
        for kind, ending, choices in (("effect", "hold", ((None, "#ff00ff"), ("#808080", "#808080"))), ("vehicle", "vanish", ((None, "#ff00ff"),)),
                                      ("vehicle", "hold", ((None, "#808080"),))):
            made, job = self.make(subject=kind, subject_name="thing", ending_behavior=ending)
            sources = [frame["source_id"] for frame in made["curation"]]
            for asked, colour in choices:
                first, last = (4, 5) if colour != "#808080" else (0, 1)  # the smoke; the thing itself, which shows on grey too
                self.render, before = self.endpoints(62), set(self.jobs.iterdir())
                answer = self.game.post("/api/game/transitions", json={
                    "first": {"job_id": job.name, "source_id": sources[first]}, "last": {"job_id": job.name, "source_id": sources[last]},
                    "prompt": "The smoke swells.", "frame_count": 2, "guide": "none", "background_hex": asked})
                self.assertEqual(answer.status_code, 200, answer.text)
                made_from, = set(self.jobs.iterdir()) - before
                self.assertEqual("#%02x%02x%02x" % tuple(self.uploads["first.png"][2, 2]), colour, (kind, asked))
                self.assertEqual(subjects.of(made_from), (kind, "thing"))
                self.assertEqual(subjects.cut_of(made_from), subjects.cut_of(job))
                self.assertEqual(subjects.key_of(made_from), colour if subjects.cut_of(job)[1] else None)  # for frames added to it later
                self.assertGreater(min(map(self.visible, (made_from / "generated_frames").glob("*.png"))), .02, (kind, asked))

    def test_two_ordinary_pictures_are_cut_out_for_a_coloured_backdrop(self):
        self.render = lambda: [self.uploads["prepared_reference.png"]] * 24
        picture = Image.new("RGB", (400, 400), "white")
        ImageDraw.Draw(picture).ellipse((120, 120, 280, 280), fill=(150, 60, 40))
        out = io.BytesIO()
        picture.save(out, "JPEG")
        for kind, corner in (("effect", (255, 0, 255)), ("object", (255, 255, 255))):  # grey keeps the pictures as they are
            answer = self.client.post("/api/generate", data={"action": "It grows.", "subject": kind, "conditioning_mode": "first_last", "ending_behavior": "hold",
                                                             "frame_count": "4", "cell_size": "64"},
                                      files={"reference": ("a.jpg", out.getvalue(), "image/jpeg"), "last_frame": ("b.jpg", out.getvalue(), "image/jpeg")})
            self.assertEqual(answer.status_code, 200, answer.text)
            self.assertTrue(np.allclose(self.uploads["prepared_reference.png"][2, 2], corner, atol=4), kind)
        blank = self.folder / "blank.png"
        Image.new("RGBA", (64, 64)).save(blank)
        quality.prepare_h3_endpoint_pair(blank, blank, self.folder / "c.png", self.folder / "d.png", (255, 0, 255), 64)
        self.assertEqual(Image.open(self.folder / "c.png").getcolors(), [(4096, (255, 0, 255))])  # an empty frame stays empty

    def test_following_a_clip_and_importing_one(self):
        driving = clip(self.folder / "drive.mp4", ship, SMOKE).read_bytes()
        self.render = lambda: [self.uploads["prepared_reference.png"]] * 24
        for kind, share, colour in (("effect", .34, "#ff00ff"), ("vehicle", .6, "#808080")):
            answer = self.client.post("/api/generate-guided", data={"action": "It moves.", "subject": kind, "subject_name": "thing", "frame_count": "4", "cell_size": "64"},
                                      files={"reference": ("a.png", png((*GREEN, 255), hole=False), "image/png"), "driving_video": ("d.mp4", driving, "video/mp4")})
            self.assertEqual(answer.status_code, 200, answer.text)
            made, sent = answer.json(), self.uploads["prepared_reference.png"].astype(int)
            rows = np.nonzero(np.abs(sent - sent[2, 2]).max(axis=2) > 40)[0]
            self.assertAlmostEqual((rows.max() - rows.min()) / 768, share, delta=.03, msg=kind)
            self.assertEqual("#%02x%02x%02x" % tuple(sent[2, 2]), colour)
            self.assertIn(colour, made["generation"]["effective_prompt"])
            self.assertEqual((subjects.of(self.jobs / made["job_id"]), made["generation"]["position_lock"]), ((kind, "thing"), False))
        for kind, count in (("vehicle", 2), ("character", 1)):
            answer = self.client.post("/api/process", data={"subject": kind, "frame_count": "4", "cell_size": "64"}, files={"video": ("d.mp4", driving, "video/mp4")})
            self.assertEqual(answer.status_code, 200, answer.text)
            job = self.jobs / answer.json()["job_id"]
            self.assertEqual({pieces(master) for master in (job / "master_frames").glob("*.png")}, {count})
        for fields in ({"motion_source": "kimodo"}, {"background_mode": "video_matte"}):
            answer = self.client.post("/api/generate-guided", data={"action": "It moves.", "subject": "effect"} | fields,
                                      files={"reference": ("a.png", png((*GREEN, 255)), "image/png"), "driving_video": ("d.mp4", driving, "video/mp4")})
            self.assertEqual(answer.status_code, 422, answer.text)

    def test_only_a_workflow_that_names_the_grey_keeps_it(self):
        self.assertEqual({pack.id for pack in packs.all_packs()[0] if pack.names_grey("guided")}, {"wan_animate2"})


if __name__ == "__main__":
    unittest.main()
