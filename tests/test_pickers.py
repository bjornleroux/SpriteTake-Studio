"""What the pickers on the screens get from the server: folder windows, saved animations, and the models to choose from."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import file_dialog, job_list, main, packs
from app.video_models import compile_prompt
from setup_fakes import SetupCase


class FolderWindowTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()

    def test_opens_at_the_nearest_folder_that_exists(self):
        self.assertEqual(file_dialog.nearest_folder(str(self.folder / "gone" / "further")), str(self.folder))
        self.assertEqual(file_dialog.nearest_folder(f'"{self.folder}"'), str(self.folder))
        for start in (None, "", "not/a/full/path", r"\\server\share", "//server/share", "\0"):
            self.assertEqual(file_dialog.nearest_folder(start), "", start)

    def test_uses_the_apps_own_window_when_there_is_one(self):
        asked = []
        picked = file_dialog.choose("folder", "Pick", str(self.folder), lambda *ask: asked.append(ask) or str(self.folder))
        self.assertEqual((picked, asked), (str(self.folder), [("folder", "Pick", str(self.folder))]))
        self.assertIsNone(file_dialog.choose("file", "Pick", None, lambda *ask: None))

    def test_the_helper_process_answers_with_the_path_or_nothing(self):
        for answer, expected in (("Q:/Gämes/ünity", str(Path("Q:/Gämes/ünity"))), ("", None)):
            fake = f"import json, sys; sys.stdout.buffer.write(json.dumps({answer!r} or None).encode('ascii'))"
            with patch.object(file_dialog, "_TK", fake), patch.object(file_dialog, "_system", file_dialog._tk):
                self.assertEqual(file_dialog.choose("folder", "Pick"), expected)
        with patch.object(file_dialog, "_TK", "raise SystemExit(1)"), patch.object(file_dialog, "_system", file_dialog._tk), \
                self.assertRaises(file_dialog.Unavailable):
            file_dialog.choose("folder", "Pick")

    def test_a_window_that_cannot_open_is_not_taken_for_cancel(self):
        def ask(platform, code, out="", errors="", display=":0", tool="zenity"):
            found = lambda name: f"/usr/bin/{name}" if name == tool else None
            with patch.object(file_dialog.sys, "platform", platform), patch.object(file_dialog.os, "name", "posix"), \
                    patch.dict(file_dialog.os.environ, {"DISPLAY": display, "WAYLAND_DISPLAY": ""}), \
                    patch.object(file_dialog.shutil, "which", found), patch.object(file_dialog, "_run", return_value=(code, out, errors)) as ran:
                return file_dialog._system("folder", 'Pick "one"', "/start"), ran.call_args[0][0]
        self.assertEqual(ask("darwin", 0, "/Users/me/ComfyUI/")[0], "/Users/me/ComfyUI/")
        self.assertIsNone(ask("darwin", 1, errors="execution error: User canceled. (-128)")[0])
        self.assertEqual(ask("darwin", 0, "/x")[1][-3:], ["folder", 'Pick "one"', "/start"])  # given as arguments, never as code
        self.assertIsNone(ask("linux", 1)[0])
        self.assertEqual(ask("linux", 0, "/srv", tool="kdialog")[0], "/srv")
        for broken in (("darwin", 1, "", "no user interaction allowed (-1713)"), ("linux", 5), ("linux", 1, "", "", ""),
                       ("linux", 1, "", "Gtk-WARNING **: cannot open display: :9"), ("linux", 1, "", "Failed to open display")):
            with self.assertRaises(file_dialog.Unavailable, msg=broken):
                ask(*broken)

    def test_only_one_window_at_a_time_and_closing_ends_it(self):
        waiting = "import sys, time; print('up', file=sys.stderr); time.sleep(60)"
        errors = []

        def ask():
            try:
                file_dialog.choose("folder", "Pick")
            except file_dialog.Unavailable as exc:
                errors.append(exc)
        with patch.object(file_dialog, "_TK", waiting), patch.object(file_dialog, "_system", file_dialog._tk):
            first = threading.Thread(target=ask)
            first.start()
            for _ in range(200):
                if file_dialog._helper is not None:
                    break
                threading.Event().wait(.02)
            with self.assertRaises(file_dialog.Busy):
                file_dialog.choose("folder", "Pick")
            file_dialog.close()
            first.join(10)
        self.assertFalse(first.is_alive())
        self.assertEqual(len(errors), 1)
        file_dialog.close()  # nothing open: nothing happens

    def test_route(self):
        client = TestClient(main.app)
        ask = {"kind": "folder", "title": "Pick", "start": str(self.folder)}
        for effect, status, body in ((["Q:/x"], 200, {"path": "Q:/x"}), ([None], 200, {"path": None}), (file_dialog.Busy, 409, None), (file_dialog.Unavailable, 501, None)):
            with patch.object(file_dialog, "choose", side_effect=effect):
                response = client.post("/api/choose-path", json=ask)
            self.assertEqual(response.status_code, status)
            if body:
                self.assertEqual(response.json(), body)
        self.assertEqual(client.post("/api/choose-path", json=ask | {"kind": "command"}).status_code, 422)
        other_site = TestClient(main.app, base_url="http://127.0.0.1:7865", client=("127.0.0.1", 50000))
        with patch.object(file_dialog, "choose") as chosen:
            self.assertEqual(other_site.post("/api/choose-path", json=ask, headers={"origin": "https://evil.example"}).status_code, 403)
        chosen.assert_not_called()


class SavedAnimationsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.jobs = Path(temporary.name).resolve()

    def job(self, number, manifest=True, **files):
        folder = self.jobs / f"{number:012x}"
        folder.mkdir()
        if manifest:
            files["manifest.json"] = {"frame_count": 12, "fps": 8, "frame_urls": ["frames/0001.png"]}
        for name, content in files.items():
            path = folder / name
            path.write_text(json.dumps(content), encoding="utf-8")
        return folder

    def test_names_come_from_the_export_the_action_or_the_file(self):
        exported = self.job(1, **{"game_export.json": {"export_id": "e1"}, "generation.json": {"action": "Climbs  a\nladder"}})
        (exported / "game_exports" / "e1").mkdir(parents=True)
        (exported / "game_exports" / "e1" / "animation.json").write_text(json.dumps({"clip_name": "Ladder \"Up\"", "frames": "x" * 9000}), encoding="utf-8")
        self.assertEqual(job_list.names(exported), ['Ladder "Up"', "Climbs a ladder"])
        self.assertEqual(job_list.names(self.job(2, **{"source.json": {"file_name": "walk.mp4"}})), ["walk.mp4"])
        self.assertEqual(job_list.names(self.job(3)), ["Imported animation"])
        old = "How the reference pictures are used. A static shot for the whole video. The character begins in the position shown. He waves."
        self.assertEqual(job_list.names(self.job(4, **{"generation.json": {"effective_prompt": old}})), ["He waves."])
        transition = {"effective_prompt": "How the guide is used. From 0.00 to 1.62 seconds", "source_endpoints": {"prompt": "She stops running"}}
        self.assertEqual(job_list.names(self.job(5, **{"generation.json": transition})), ["She stops running"])
        for number, mode in enumerate(("reference", "first_frame", "first_last"), 6):  # what jobs kept before they kept the action itself
            prompt = compile_prompt("Waves at the crowd", "hold", True, mode)
            self.assertEqual(job_list.names(self.job(number, **{"generation.json": {"effective_prompt": prompt}})), ["Waves at the crowd"], mode)
        no_stop = "How the pictures are used. the character repeats the motion continuously: Jump From 3 steps up From 3.7s to 5.2s, he lands."
        self.assertEqual(job_list.names(self.job(9, **{"generation.json": {"effective_prompt": no_stop}})), ["Jump From 3 steps up"])
        self.assertEqual(job_list.names(self.job(10, **{"generation.json": {"action": "How the knight bows: slowly"}})), ["How the knight bows: slowly"])
        self.assertEqual(job_list.names(self.job(11, **{"generation.json": {}})), ["Generated animation"])

    def test_an_id_finds_its_own_animation_first(self):
        older = self.job(1, **{"generation.json": {"action": "Climbs"}})
        self.job(2, **{"generation.json": {"action": f"Review_{older.name}"}})
        found = job_list.listing(self.jobs, older.name, limit=1)
        self.assertEqual((found["jobs"][0]["job_id"], found["total"]), (older.name, 2))

    def test_a_long_action_is_shortened_but_can_be_searched_whole(self):
        self.job(1, **{"generation.json": {"action": "The small knight stands and breathes slowly, " * 4 + "then raises a halberd and salutes."}})
        found = job_list.listing(self.jobs, "halberd")
        self.assertEqual(found["total"], 1)
        self.assertLessEqual(len(found["jobs"][0]["title"]), 110)

    def test_lists_searches_and_pages(self):
        for number in range(1, 6):
            self.job(number, **{"generation.json": {"action": "runs left" if number % 2 else "jumps"}})
        self.job(9, manifest=False)  # still rendering
        (self.jobs / "not-a-job").mkdir()
        (self.jobs / "not-a-job" / "manifest.json").write_text("{}")
        (self.job(10) / "manifest.json").write_text("broken", encoding="utf-8")
        with patch.object(main, "JOBS_DIR", self.jobs):
            client = TestClient(main.app)
            found = client.get("/api/jobs", params={"search": "LEFT runs"}).json()
            self.assertEqual((found["total"], {j["title"] for j in found["jobs"]}), (3, {"runs left"}))
            self.assertEqual(client.get("/api/jobs", params={"search": "000000000002"}).json()["jobs"][0]["title"], "jumps")
            pages = [client.get("/api/jobs", params={"offset": n, "limit": 2}).json()["jobs"] for n in (0, 2, 4)]
            self.assertEqual(len({j["job_id"] for page in pages for j in page}), 5)
            self.assertEqual(client.get("/api/jobs", params={"limit": 5000}).status_code, 422)
        entry = pages[0][-1]
        self.assertEqual((entry["thumbnail"], entry["frames"], entry["calibrated"]), (f"/jobs/{entry['job_id']}/frames/0001.png", 12, False))


class ModelChoiceTest(SetupCase):
    def test_status_lists_every_video_model_and_what_it_still_needs(self):
        self.connect()
        self.install_pack("wan22_14b")
        with patch.object(main, "kimodo_available", return_value="off"):
            listed = {m["id"]: m for m in TestClient(main.app).get("/api/status").json()["available_models"]}
        self.assertEqual(set(listed), {p.id for p in packs.all_packs()[0]} - {"qwen_image_edit"})
        self.assertEqual((listed["wan22_14b"]["ready_modes"], listed["wan22_14b"]["missing_bytes"]), (["first_frame", "first_last"], {"first_frame": 0, "first_last": 0}))
        self.assertEqual(listed["scail2"]["ready_modes"], [])
        self.assertGreater(listed["scail2"]["missing_bytes"]["guided"], 1e10)

    def test_another_version_of_a_file_is_used_instead(self):
        self.connect()
        pack = packs.get("scail2")
        for file in pack.files:
            self.put(file.folder, file.alternatives[0] if file.alternatives else file.name)
        self.assertEqual(pack.missing("guided"), [])
        other = pack.file("model").alternatives[0]
        shown = next(f for f in packs.describe(pack)["files"] if f["key"] == "model")
        self.assertEqual((shown["found_as"], shown["different_size"]), (other, False))
        graph = pack.graph("guided", {}, "x")
        self.assertEqual(graph["model"]["inputs"]["unet_name"], other)
        recorded = main._pack_metadata(pack, "guided")["component_filenames"]  # the record names what was really loaded
        self.assertEqual(set(recorded.values()), {v for node in graph.values() for v in node["inputs"].values() if str(v).endswith(".safetensors")})
        self.put("diffusion_models", pack.file("model").name)  # the listed file wins once it is there
        self.assertEqual(pack.graph("guided", {}, "x")["model"]["inputs"]["unet_name"], pack.file("model").name)

    def test_ready_made_graphs_load_exactly_the_files_their_pack_lists(self):
        for pack in packs.all_packs()[0]:
            if pack.engine != "workflow":
                continue
            self.assertTrue(pack.summary and pack.maker, pack.id)
            self.assertTrue(all(file.size for file in pack.files), pack.id)  # the Models screen adds them up
            self.assertTrue(all(licence.summary and licence.url for licence in pack.licences.values()), pack.id)
            for name, mode in pack.modes.items():
                graph = pack.graph(name, {}, "prefix")
                loaded = {v for node in graph.values() for v in node["inputs"].values() if isinstance(v, str) and v.endswith(".safetensors")}
                self.assertEqual(loaded, {pack.file(key).name for key in mode.files}, f"{pack.id} {name}")
                for value in (v for node in graph.values() for v in node["inputs"].values() if isinstance(v, list)):
                    self.assertIn(value[0], graph, f"{pack.id} {name}")
                for role, targets in mode.inputs.items():
                    for node, field in targets:
                        self.assertIn(field, graph[node]["inputs"], f"{pack.id} {name} {role}")


if __name__ == "__main__":
    sys.exit(unittest.main())
