import unittest
from unittest.mock import patch

from app import comfy_client
from app.comfy_client import ComfyJobError, make_room, queue_prompt, wait_for_prompt
from app.minimax_workflow import build_h3_first_frame_workflow, build_h3_reference_workflow


def reference(seed=1, prompt="walks", image="a.png"):
    return build_h3_reference_workflow(image, prompt, seed)


class ModelMemoryTests(unittest.TestCase):
    def setUp(self):
        self.history = {"completed": True}
        self.freed = []
        for name, value in (("_loaded", None), ("ensure_running", lambda: None), ("localise", lambda workflow: workflow),
                            ("_request_json", self.request)):
            change = patch.object(comfy_client, name, value)
            change.start()
            self.addCleanup(change.stop)
        opened = patch.object(comfy_client.urllib.request, "urlopen", side_effect=self.open)
        opened.start()
        self.addCleanup(opened.stop)

    def request(self, path, payload=None, timeout=60.0):
        return {"prompt_id": "p"} if path == "/prompt" else {"p": {"status": self.history}}

    def open(self, request, timeout=None):
        self.freed.append(request.full_url.rsplit("/", 1)[-1])
        return unittest.mock.MagicMock()

    def render(self, workflow):
        unloaded = make_room(workflow)
        wait_for_prompt(queue_prompt(workflow))
        return unloaded

    def test_the_same_model_stays_for_another_seed_prompt_or_picture(self):
        self.assertTrue(self.render(reference()))
        for workflow in (reference(seed=2), reference(prompt="waves"), reference(image="b.png")):
            self.assertFalse(self.render(workflow))
        self.assertEqual(self.freed, ["free"])

    def test_another_model_unloads_the_last_one(self):
        self.render(reference())
        self.assertTrue(self.render(build_h3_first_frame_workflow("a.png", "walks", 1)))
        self.assertTrue(self.render(reference()))

    def test_a_failed_render_makes_the_next_one_start_clean(self):
        self.render(reference())
        self.history = {"status_str": "error", "messages": ["out of memory"]}
        with self.assertRaises(ComfyJobError):
            self.render(reference())
        self.history = {"completed": True}
        self.assertTrue(self.render(reference()))

    def test_a_refused_workflow_makes_the_next_one_start_clean(self):
        self.render(reference())
        with patch.object(comfy_client, "_request_json", return_value={"error": "no"}), self.assertRaises(ComfyJobError):
            queue_prompt(reference())
        self.assertTrue(make_room(reference()))

    def test_a_workflow_without_model_files_unloads(self):
        plain = {"1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}}}
        self.render(plain)
        self.assertTrue(make_room(plain))

    def test_every_render_makes_room_before_it_is_queued(self):
        from pathlib import Path
        lines = (Path(comfy_client.__file__).with_name("main.py")).read_text(encoding="utf-8").splitlines()
        queued = [n for n, line in enumerate(lines) if "= queue_prompt(" in line and "qwen" not in line]
        self.assertEqual(len(queued), 5)
        for n in queued:
            self.assertIn("make_room(", lines[n - 1])


if __name__ == "__main__":
    unittest.main()
