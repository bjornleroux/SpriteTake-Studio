"""Jobs rendered with LTX 2.3 before it was removed still open, re-order and export."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

import app.main as main
from app import packs

# What an LTX guided render wrote to generation.json (trimmed copy of a real stored job).
LTX_GENERATION = {
    "generation_mode": "guided", "video_model": "ltx23", "model_version": "2.3", "conditioning_mode": "pose_control",
    "sampler_settings": {"sampler": "euler", "steps": 8}, "quality_profile": "768", "render_megapixels": 0.6,
    "anchor_mode": "guided_first_frame", "control_type": "sdpose_wholebody", "control_strength": 0.75,
    "driving_video_url": "driving_video.mp4", "driving_reference_treatment": "sdpose_24fps_frame_limit",
    "prepared_reference_url": "prepared_reference.png", "seamless_loop": True, "resolved_seed": "7",
}


class StoredJobTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.jobs = Path(self.temp.name)
        patcher = patch.object(main, "JOBS_DIR", self.jobs)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp.cleanup)
        self.client = TestClient(main.app)
        clip = self.jobs / "clip.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 24, (96, 96))
        for n in range(24):
            frame = np.full((96, 96, 3), 128, dtype=np.uint8)
            frame[20:80, 30 + n % 6:60 + n % 6] = (40, 30, 200)
            writer.write(frame)
        writer.release()
        response = self.client.post("/api/process", files={"video": ("clip.avi", clip.read_bytes(), "video/x-msvideo")},
                                    data={"frame_count": "6", "columns": "3", "cell_size": "64", "background_mode": "none"})
        self.assertEqual(response.status_code, 200, response.text)
        self.job_id = response.json()["job_id"]

    def stored(self, generation: dict) -> dict:
        (self.jobs / self.job_id / "generation.json").write_text(json.dumps(generation), encoding="utf-8")
        response = self.client.get(f"/api/jobs/{self.job_id}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_an_ltx_job_opens_with_its_metadata_and_still_exports(self):
        job = self.stored(LTX_GENERATION)
        generation = job["generation"]
        self.assertEqual((generation["video_model"], generation["video_model_label"]), ("ltx23", "LTX 2.3"))
        self.assertEqual((generation["control_type"], generation["quality_profile"]), ("sdpose_wholebody", "768"))
        self.assertEqual(generation["driving_video_url"], f"/jobs/{self.job_id}/driving_video.mp4")
        self.assertEqual(len(job["frames"]), 6)
        # Re-order the timeline and export a new sheet from the stored frames.
        curation = job["curation"]
        curation[0]["enabled"] = False
        saved = self.client.put(f"/api/jobs/{self.job_id}/curation", json={"frames": curation})
        self.assertEqual(saved.status_code, 200, saved.text)
        exported = self.client.post("/api/export", json={"job_id": self.job_id, "columns": 5, "fps": 10, "cell_size": 48})
        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertEqual((exported.json()["export"]["frame_count"], exported.json()["export"]["columns"]), (5, 5))
        self.assertEqual(self.client.get(f"/api/jobs/{self.job_id}").json()["generation"]["video_model"], "ltx23")

    def test_jobs_that_recorded_no_model_are_labelled_from_what_they_stored(self):
        legacy = self.stored({"generation_mode": "prompt", "resolved_seed": "7"})["generation"]
        self.assertEqual((legacy["video_model"], legacy["video_model_label"], legacy["model_version"]),
                         ("ltx23", "LTX 2.3", "2.3"))
        transition = self.stored({"generation_mode": "cross_clip_transition", "provider": "minimax_h3"})["generation"]
        self.assertEqual((transition["video_model"], transition["video_model_label"]), ("minimax_h3", "MiniMax H3"))
        self.assertNotIn("model_version", transition)
        current = self.stored({"generation_mode": "prompt", "video_model": "minimax_h3"})["generation"]
        self.assertEqual(current["video_model_label"], "MiniMax H3")

    def test_new_renders_have_one_engine(self):
        self.assertEqual(set(main.PROVIDER_REGISTRY), {"minimax_h3"})
        with patch.object(packs, "active", return_value=packs.get(packs.H3)):  # whichever model this computer uses
            self.assertEqual(set(self.client.get("/api/status").json()["video_models"]), {"minimax_h3"})
        for model in (main.InbetweenRequest, main.PromptPreviewRequest):
            self.assertNotIn("video_model", model.model_fields)


if __name__ == "__main__":
    unittest.main()
