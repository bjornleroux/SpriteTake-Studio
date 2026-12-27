import copy
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from fastapi.testclient import TestClient

from app import comfy_install, comfy_runtime, downloads, main, packs, settings
from setup_fakes import WAN_I2V, WAN_INPUTS, WAN_RENDER, RenderCase, SetupCase


class InstallTest(SetupCase):
    def test_finds_the_install_from_nearby_folders(self):
        for folder in (self.comfy, self.comfy.parent, self.comfy / "models", f'"{self.comfy}"'):
            self.assertEqual(comfy_install.resolve(folder).root, self.comfy)
        self.assertEqual(comfy_install.resolve(self.comfy).version, "0.49.3")

    def test_says_what_is_wrong(self):
        (self.folder / "shared" / "models").mkdir(parents=True)
        for folder, reason in (("", "Choose the folder"), (self.folder / "gone", "There is no folder"),
                               (self.folder / "shared", "holds models, but not the program"), (r"\\server\share", "this computer")):
            with self.assertRaisesRegex(comfy_install.InstallError, reason):
                comfy_install.resolve(folder)
        next(self.comfy.glob(".venv/*/python*")).unlink()
        with self.assertRaisesRegex(comfy_install.InstallError, "not the Python"):
            comfy_install.resolve(self.comfy)

    def test_nothing_is_assumed_before_setup(self):
        self.assertIsNone(comfy_install.current())
        self.assertEqual(comfy_install.model_roots(), [])
        self.assertFalse(main.MODEL_PATHS["h3_ref_lora"].is_file())
        with patch.object(comfy_runtime, "server_ready", return_value=False), patch.object(comfy_runtime, "port_open", return_value=False), \
                self.assertRaisesRegex(comfy_runtime.ComfyRuntimeError, "not set up"):
            comfy_runtime.ensure_running()

    def test_finds_models_in_subfolders_extra_folders_and_comfyuis_own_yaml(self):
        extra, listed = self.folder / "extra", self.folder / "listed"
        self.connect(model_roots=[str(extra)])
        self.put("loras", "h3/nested.safetensors")
        old_name = self.put("unet", "old.safetensors", root=extra)
        by_yaml = self.put("weights", "yaml.safetensors", root=listed)
        (self.comfy / "extra_model_paths.yaml").write_text(yaml.safe_dump({"mine": {"base_path": str(listed), "vae": "weights/"}}))
        comfy_install.forget_index()
        self.assertEqual(comfy_install.find("diffusion_models", "old.safetensors"), old_name)
        self.assertEqual(comfy_install.find("vae", "yaml.safetensors"), by_yaml)
        graph = comfy_install.localise({"1": {"class_type": "L", "inputs": {"lora_name": "nested.safetensors", "x": "absent.safetensors"}}})
        self.assertEqual(graph["1"]["inputs"], {"lora_name": str(Path("h3") / "nested.safetensors"), "x": "absent.safetensors"})

    def test_launch_leaves_the_users_folders_alone(self):
        self.connect(model_roots=[str(self.folder / "extra")])
        with patch.object(comfy_runtime, "WORK_DIR", self.folder / "work"):
            command = comfy_runtime.launch_command(comfy_install.current())
        for option in ("input", "output", "temp"):
            self.assertTrue(command[command.index(f"--{option}-directory") + 1].startswith(str(self.folder / "work")))
        config = yaml.safe_load(comfy_install.PATHS_FILE.read_text(encoding="utf-8"))
        self.assertEqual(config["sprite_studio_models_0"]["base_path"], str(self.folder / "extra"))
        self.assertEqual(config["sprite_studio_models_0"]["diffusion_models"].split(), ["diffusion_models/", "unet/"])

    def test_a_busy_comfyui_is_waited_for_not_taken_for_a_stranger(self):
        self.connect()
        ours = Mock(poll=Mock(return_value=None))
        with patch.object(comfy_runtime, "port_open", return_value=True), patch.object(comfy_runtime.time, "sleep"), \
                patch.object(comfy_runtime.subprocess, "Popen") as started:
            with patch.object(comfy_runtime, "_process", ours), patch.object(comfy_runtime, "server_ready", side_effect=[False, False, False, True]):
                self.assertEqual(comfy_runtime.ensure_running(), comfy_runtime.BASE_URL)
            with patch.object(comfy_runtime, "_process", None), patch.object(comfy_runtime, "server_ready", return_value=False), \
                    self.assertRaisesRegex(comfy_runtime.ComfyRuntimeError, "occupied"):
                comfy_runtime.ensure_running()
        started.assert_not_called()

    def test_speed_settings_need_an_nvidia_card_and_an_installed_package(self):
        self.connect()
        install = comfy_install.current()
        with patch.object(comfy_runtime, "WORK_DIR", self.folder / "work"):
            for card, package, expected in ((None, True, []), ("RTX", False, ["--fast", "fp16_accumulation"]),
                                            ("RTX", True, ["--fast", "fp16_accumulation", "--use-sage-attention"])):
                with patch.object(comfy_install, "gpu", return_value=card), patch.object(comfy_install, "has_package", return_value=package), \
                        patch.object(comfy_install, "gpu_gb", return_value=None), patch.object(comfy_runtime.sys, "platform", "win32"):
                    command = comfy_runtime.launch_command(install)
                self.assertEqual(command[command.index("--disable-auto-launch") + 1:], expected)

    def test_a_large_card_is_never_filled_completely(self):
        self.connect()
        install, options = comfy_install.current(), self.comfy / "comfy" / "cli_args.py"
        for text, card, expected in (('parser.add_argument("--vram-headroom", type=float)', 32, True), ('parser.add_argument("--vram-headroom", type=float)', 24, True),
                                     ('parser.add_argument("--vram-headroom", type=float)', 16, False), ('parser.add_argument("--vram-headroom", type=float)', None, False),
                                     ('parser.add_argument("--reserve-vram", type=float)', 32, False), (None, 32, False)):  # an older ComfyUI
            options.unlink(missing_ok=True)
            if text:
                options.write_text(text, encoding="utf-8")
            with patch.object(comfy_runtime, "WORK_DIR", self.folder / "work"), patch.object(comfy_install, "gpu", return_value="RTX"), \
                    patch.object(comfy_install, "gpu_gb", return_value=card), patch.object(comfy_runtime.sys, "platform", "win32"):
                command = comfy_runtime.launch_command(install)
            self.assertEqual(command[-2:] == ["--vram-headroom", str(comfy_runtime.KEEP_FREE_GB)], expected, (text, card))


class PackTest(SetupCase):
    def test_built_in_packs_pin_every_file(self):
        found, problems = packs.all_packs()
        self.assertEqual(([p.id for p in found], problems), (["fasth3", "ltx23", "ltx25", "minimax_h3", "qwen_image_edit", "scail2", "wan22_14b", "wan22_5b", "wan_animate2"], []))
        for pack in found:
            for file in [f for v in (None, *pack.versions) for f in pack.with_version(v and v.id).files]:
                self.assertRegex(file.url, r"^https://huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/(.+/)?" + file.name.replace(".", r"\.") + "$")
                self.assertTrue(file.size and file.sha256 and file.licence in pack.licences, file.name)

    def test_pack_names_match_the_graphs(self):
        from app import minimax_workflow as graphs
        from app.quality import QWEN_MODELS
        names = {p.id: {f.key: f.name for f in p.files} for p in packs.all_packs()[0]}
        self.assertEqual(names["minimax_h3"], {
            "h3_ref_transformer": graphs.H3_REF_TRANSFORMER, "h3_i2v_transformer": graphs.H3_I2V_TRANSFORMER,
            "h3_text_encoder": graphs.H3_TEXT_ENCODER, "h3_video_vae": graphs.H3_VIDEO_VAE, "h3_audio_vae": graphs.H3_AUDIO_VAE,
            "h3_ref_lora": graphs.H3_REF_LORA, "h3_i2v_lora": graphs.H3_I2V_LORA, "h3_fun_controlnet": graphs.H3_FUN_CONTROLNET})
        self.assertEqual(names["qwen_image_edit"], {f"qwen_{k}": v for k, v in QWEN_MODELS.items()})

    def test_unsafe_packs_are_refused(self):
        good = {"key": "a", "name": "a.safetensors", "folder": "vae"}
        for change in ({"name": "../a.safetensors"}, {"name": "a.ckpt"}, {"name": "a.pth"}, {"name": "C:a.safetensors"}, {"name": ".a.safetensors"},
                       {"folder": "custom_nodes"}, {"folder": "../vae"}, {"url": "http://x/a.safetensors"}, {"url": "file:///a"}, {"sha256": "x"}):
            with self.assertRaises(ValueError, msg=change):
                packs.PackFile(**good | change)
        folder = packs.USER_DIR / "sneaky"
        folder.mkdir(parents=True)
        (folder / "pack.json").write_text((packs.BUILTIN_DIR / "minimax_h3" / "pack.json").read_text(encoding="utf-8").replace('"minimax_h3",\n  "name"', '"sneaky",\n  "name"'))
        found, problems = packs.all_packs()
        self.assertEqual((len(found), problems[0]["pack"]), (9, "sneaky"))

    def test_reads_a_workflow_exported_from_comfyui(self):
        self.connect()
        self.put("vae", "wan_vae.safetensors")
        with patch.object(packs, "template_links", return_value={"umt5.safetensors": {"url": "https://x/umt5.safetensors", "directory": "text_encoders"}}):
            offer = packs.inspect_workflow(WAN_I2V)
        self.assertEqual([c["node"] for c in offer["inputs"]["prompt"]], ["6"])  # the negative prompt is not offered
        self.assertEqual((offer["inputs"]["image"][0]["node"], offer["inputs"]["seed"][0]["field"]), ("4", "seed"))
        self.assertEqual(offer["render"], {"size": 640, "fps": 16.0, "lengths": [81]})
        files = {f["name"]: f for f in offer["files"]}
        self.assertEqual((files["wan_vae.safetensors"]["present"], files["umt5.safetensors"]["url"], files["wan_i2v.safetensors"]["folder"]),
                         (True, "https://x/umt5.safetensors", "diffusion_models"))

    def test_says_why_a_workflow_cannot_be_used(self):
        def without(*kinds):
            return {k: v for k, v in WAN_I2V.items() if v["class_type"] not in kinds}
        for graph, reason in (({"nodes": [], "links": []}, "Export \\(API\\)"), ([], "not a ComfyUI workflow"), ({"1": 5}, "not a ComfyUI workflow"),
                              (without("SaveVideo"), "does not save a video"), (without("LoadImage"), "no Load Image"), (without("CLIPTextEncode"), "no text prompt")):
            with self.assertRaisesRegex(packs.PackError, reason):
                packs.inspect_workflow(graph)

    def test_a_first_last_workflow_also_makes_loops(self):
        graph = copy.deepcopy(WAN_I2V) | {"12": {"class_type": "LoadImage", "inputs": {"image": "b.png"}}}
        pack = packs.add_workflow("Ends", "first_last", graph, WAN_INPUTS | {"last_image": [("12", "image")]}, WAN_RENDER)
        self.assertEqual([pack.offers(*c) for c in (("first_frame", "loop"), ("first_frame", "hold"), ("first_last", "hold"), ("reference", "loop"))],
                         ["first_last", None, "first_last", None])
        self.assertEqual([pack.length(n) for n in (81, 124, 192, 60)], [81, 81, 121, 81])

    def test_removing_the_pack_in_use_goes_back_to_h3(self):
        pack = packs.add_workflow("My Wan", "first_frame", WAN_I2V, WAN_INPUTS, WAN_RENDER)
        self.assertEqual((pack.id, packs.add_workflow("My Wan", "first_frame", WAN_I2V, WAN_INPUTS, WAN_RENDER).id), ("my-wan", "my-wan-2"))
        settings.save(pack="my-wan")
        self.assertEqual(packs.active().id, "my-wan")
        packs.remove("my-wan")
        self.assertEqual((packs.active().id, settings.load()["pack"]), ("minimax_h3", "minimax_h3"))
        with self.assertRaisesRegex(packs.PackError, "Built-in"):
            packs.remove("minimax_h3")


class VersionTest(SetupCase):
    """The same model in smaller files, for cards with less memory."""

    def setUp(self):
        super().setUp()
        self.connect()
        packs.add_workflow("My Wan", "first_frame", WAN_I2V, WAN_INPUTS, WAN_RENDER)
        path = packs.USER_DIR / "my-wan" / "pack.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.key = next(f["key"] for f in data["files"] if f["folder"] == "diffusion_models")
        self.small = {"name": "wan_small.safetensors", "url": "https://x/wan_small.safetensors", "size": 5, "sha256": "0" * 64}
        self.data = data | {"memory_gb": 24, "versions": [{"id": "small", "label": "4-bit", "memory_gb": 8, "files": {self.key: self.small}}]}
        self.write(self.data)
        self.client = TestClient(main.app)

    def write(self, data):
        path = packs.USER_DIR / "my-wan" / "pack.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        packs._cache.pop(path, None)

    def shown(self, answer):
        return next(p for p in answer["packs"] if p["id"] == "my-wan")

    def test_the_picked_version_is_what_is_downloaded_and_loaded(self):
        for kind, name in (("diffusion_models", "wan_i2v"), ("text_encoders", "umt5"), ("vae", "wan_vae")):
            self.put(kind, f"{name}.safetensors")
        before = self.shown(self.client.get("/api/setup").json())
        self.assertEqual((before["version"], before["memory_gb"]), ("", 24))
        self.assertEqual([(v["id"], v["memory_gb"], v["ready"], v["missing_bytes"]) for v in before["versions"]], [("", 24, True, 0), ("small", 8, False, 5)])
        after = self.shown(self.client.post("/api/setup/version", json={"pack": "my-wan", "version": "small"}).json())
        self.assertEqual((after["version"], after["memory_gb"], after["modes"]["first_frame"]["missing"]), ("small", 8, [self.key]))
        self.assertEqual([v["ready"] for v in after["versions"]], [True, False])  # the standard files still count as here
        pack = packs.get("my-wan")
        self.assertEqual([f.name for f in pack.missing("first_frame")], ["wan_small.safetensors"])  # what Download fetches
        self.assertEqual(pack.graph("first_frame", {}, "x")["1"]["inputs"]["unet_name"], "wan_small.safetensors")
        self.put("diffusion_models", "wan_small.safetensors")
        self.assertEqual(main._pack_metadata(pack, "first_frame")["component_filenames"][self.key], "wan_small.safetensors")
        self.client.post("/api/setup/version", json={"pack": "my-wan", "version": ""})
        self.assertEqual((settings.load()["versions"], packs.get("my-wan").graph("first_frame", {}, "x")["1"]["inputs"]["unet_name"]), ({}, "wan_i2v.safetensors"))

    def test_h3s_own_graphs_and_checks_use_the_picked_version(self):
        from app import minimax_workflow as graphs
        pack = packs.get(packs.H3)
        self.assertTrue(pack.versions)
        for version in pack.versions:
            settings.save(versions={packs.H3: version.id})
            names = {v for build in (lambda: graphs.build_h3_reference_workflow("a.png", "p", 1), lambda: graphs.build_h3_first_frame_workflow("a.png", "p", 1))
                     for node in build().values() for v in node["inputs"].values() if isinstance(v, str)}
            for key, file in version.files.items():
                self.assertIn(file.name, names)
                self.assertNotIn(pack.file(key).name, names)
                self.assertEqual(main.MODEL_PATHS[key].name, file.name)

    def test_only_versions_that_exist_can_be_picked_and_not_during_a_download(self):
        self.assertEqual(self.client.post("/api/setup/version", json={"pack": "my-wan", "version": "huge"}).status_code, 422)
        self.assertEqual(self.client.post("/api/setup/version", json={"pack": "gone", "version": ""}).status_code, 404)
        with patch.object(downloads, "busy", return_value=True):
            self.assertEqual(self.client.post("/api/setup/version", json={"pack": "my-wan", "version": "small"}).status_code, 409)
        settings.save(versions={"my-wan": "dropped"})  # by an update of SpriteTake Studio
        self.assertEqual(packs.get("my-wan").file(self.key).name, "wan_i2v.safetensors")

    def test_a_versions_files_are_checked_like_any_other(self):
        for change in ({"name": "../a.safetensors"}, {"name": "a.ckpt"}, {"url": "http://x/a.safetensors"}, {"licence": "none"}):
            self.write(self.data | {"versions": [self.data["versions"][0] | {"files": {self.key: self.small | change}}]})
            self.assertEqual([p["pack"] for p in packs.all_packs()[1]], ["my-wan"], change)
        self.write(self.data | {"versions": [self.data["versions"][0] | {"files": {"nothing": self.small}}]})
        self.assertIn("not listed", packs.all_packs()[1][0]["problem"])

    def test_the_cards_memory_is_read_for_the_suggestion(self):
        for card, expected in (("NVIDIA GeForce RTX 4060, 8 GB", 8), (None, None), ("Apple Silicon (shared memory)", None)):
            comfy_install.gpu_gb.cache_clear()
            with patch.object(comfy_install, "gpu", return_value=card):
                self.assertEqual(comfy_install.gpu_gb(), expected)
        comfy_install.gpu_gb.cache_clear()


class RouteTest(SetupCase):
    def setUp(self):
        super().setUp()
        self.client = TestClient(main.app)
        patcher = patch.object(comfy_runtime, "stop")
        patcher.start()
        self.addCleanup(patcher.stop)

    def post(self, path, status=200, **body):
        response = self.client.post(f"/api/setup{path}", json=body)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def test_from_nothing_to_ready(self):
        self.assertFalse(self.client.get("/api/setup").json()["comfy"]["ready"])
        status = self.client.get("/api/status").json()
        self.assertEqual((status["comfy_ready"], status["generation_modes"]), (False, {"prompt": False, "guided": False, "import": True}))
        view = self.post("/comfy", folder=str(self.comfy))
        self.assertEqual((view["comfy"]["ready"], view["download_root"]), (True, str(self.comfy / "models")))
        modes = next(p for p in view["packs"] if p["id"] == "minimax_h3")["modes"]
        self.assertEqual((modes["reference"]["ready"], modes["reference"]["missing_bytes"] > 40e9), (False, True))
        self.install_pack(mode="reference")
        status = self.client.get("/api/status").json()
        self.assertEqual(status["generation_modes"], {"prompt": True, "guided": True, "import": True})
        self.assertFalse(status["video_models"]["minimax_h3"]["conditioning_modes"]["first_frame"]["ready"])
        self.assertEqual(status["features"]["inbetween"], False)

    def test_connecting_a_managed_install_uses_its_shared_model_folders(self):
        shared = self.folder / "shared"
        (shared / "vae").mkdir(parents=True)
        with patch.object(comfy_install, "desktop_model_roots", return_value=[str(shared)]):
            view = self.post("/comfy", folder=str(self.comfy))
        self.assertEqual((view["download_root"], [r["folder"] for r in view["model_roots"]]), (str(shared), [str(self.comfy / "models"), str(shared)]))

    def test_model_folders(self):
        self.connect()
        extra = self.folder / "extra"
        extra.mkdir()
        self.assertIn("not a models folder", self.post("/model-folders", 422, folder=str(extra))["detail"])
        (extra / "vae").mkdir()
        self.assertEqual(len(self.post("/model-folders", folder=str(extra))["model_roots"]), 2)
        self.assertEqual(len(self.post("/model-folders", folder=str(extra))["model_roots"]), 2)
        self.assertEqual(len(self.post("/model-folders/remove", folder=str(extra))["model_roots"]), 1)
        self.assertTrue((extra / "vae").is_dir())
        self.post("/model-folders", 422, folder="relative")

    def test_download_needs_a_known_folder_and_accepted_licences(self):
        self.connect()
        request = {"pack": "minimax_h3", "modes": ["reference"], "folder": str(self.comfy / "models")}
        with patch.object(downloads, "start") as start:
            self.assertIn("licences", self.post("/download", 422, **request)["detail"])
            self.post("/download", 422, **request | {"folder": str(self.folder), "accept_licences": True})
            self.post("/download", 422, **request | {"modes": ["nope"], "accept_licences": True})
            start.assert_not_called()
            self.put("vae", "minimax_h3_video_vae_fp16.safetensors")
            self.post("/download", **request, accept_licences=True)
        files, root = start.call_args.args
        self.assertEqual((sorted(f.key for f in files), root),
                         (["h3_audio_vae", "h3_ref_lora", "h3_ref_transformer", "h3_text_encoder"], self.comfy / "models"))
        self.assertEqual(settings.load()["licences"]["minimax_h3"]["licences"], ["MiniMax H3 Community License"])

    def test_setup_waits_for_a_running_render(self):
        self.connect()
        with main.GENERATION_LOCK:
            self.post("/comfy", 409, folder=str(self.comfy))
            self.post("/pack", 409, pack="minimax_h3")
        self.post("/pack", 404, pack="nope")
        self.post("/pack", 422, pack="qwen_image_edit")

    def test_add_choose_and_remove_a_workflow(self):
        self.connect()
        offer = self.post("/workflow/inspect", graph=WAN_I2V)
        self.assertEqual(offer["inputs"]["frames"][0]["node"], "7")
        body = {"name": "My Wan", "mode": "first_frame", "graph": WAN_I2V, "inputs": WAN_INPUTS, **WAN_RENDER}
        self.assertIn("no field", self.post("/workflow", 422, **body | {"inputs": WAN_INPUTS | {"seed": [["8", "nope"]]}})["detail"])
        self.assertIn("which node", self.post("/workflow", 422, **body | {"inputs": {"image": [["4", "image"]]}})["detail"])
        self.assertEqual(self.post("/workflow", **body)["added"], "my-wan")
        self.assertEqual(self.post("/pack", pack="my-wan")["active_pack"], "my-wan")
        status = self.client.get("/api/status").json()
        model = status["video_models"]["my-wan"]
        self.assertEqual((model["length_options"], model["fps"], model["prompt_ready"]), ([81, 121], 16.0, False))
        self.assertTrue(model["conditioning_modes"]["reference"]["unsupported"])
        for kind, name in (("diffusion_models", "wan_i2v"), ("text_encoders", "umt5"), ("vae", "wan_vae")):
            self.put(kind, f"{name}.safetensors")
        self.assertTrue(self.client.get("/api/status").json()["video_models"]["my-wan"]["prompt_ready"])
        self.assertEqual(self.client.delete("/api/setup/pack/my-wan").json()["active_pack"], "minimax_h3")

    def test_job_ids_cannot_leave_the_jobs_folder(self):
        for path in ("/api/jobs/..", "/api/jobs/%2e%2e", "/api/jobs/..%5C..%5Capp", "/api/jobs/zzzzzzzzzzzz"):
            self.assertEqual(self.client.get(path).status_code, 404, path)


class WorkflowRenderTest(RenderCase):
    """/api/generate with the user's own workflow: everything but ComfyUI itself is real."""

    def test_renders_and_records_what_was_used(self):
        response = self.generate(conditioning_mode="first_frame", ending_behavior="hold")
        self.assertEqual(response.status_code, 200, response.text)
        graph, job = self.queued[0], response.json()
        self.assertEqual((graph["4"]["inputs"]["image"], graph["7"]["inputs"]["length"], graph["7"]["inputs"]["width"]), ("up_prepared_reference.png", 121, 640))
        self.assertIn("walk forward", graph["6"]["inputs"]["text"])
        self.assertEqual(graph["5"]["inputs"]["text"], "blurry, static")
        self.assertLess(graph["8"]["inputs"]["seed"], 2 ** 31)
        self.assertIn(job["job_id"], graph["11"]["inputs"]["filename_prefix"])
        made = job["generation"]
        self.assertEqual((made["video_model"], made["video_model_label"], made["source_fps"], made["source_frame_count"]), ("my-wan", "My Wan", 16.0, 24))
        packs.remove("my-wan")
        self.assertEqual(TestClient(main.app).get(f"/api/jobs/{job['job_id']}").json()["generation"]["video_model_label"], "My Wan")

    def test_says_what_the_model_cannot_do_and_what_is_missing(self):
        self.assertIn("It offers: first frame", self.generate(conditioning_mode="reference").json()["detail"])
        (self.comfy / "models" / "vae" / "wan_vae.safetensors").unlink()
        comfy_install.forget_index()
        self.assertIn("wan_vae.safetensors", self.generate(conditioning_mode="first_frame", ending_behavior="hold").json()["detail"])
        settings.save(comfy_root=None)
        self.assertIn("not set up", self.generate(conditioning_mode="first_frame", ending_behavior="hold").json()["detail"])
        self.assertEqual(self.queued, [])

    def test_a_motion_clip_is_fitted_to_the_workflow(self):
        graph = copy.deepcopy(WAN_I2V) | {"13": {"class_type": "LoadVideo", "inputs": {"file": "a.mp4"}}}
        packs.add_workflow("Mover", "guided", graph, WAN_INPUTS | {"motion_video": [("13", "file")]}, WAN_RENDER)
        settings.save(pack="mover")
        clip = self.video({}, self.folder / "clip.mp4").read_bytes()
        import io
        from PIL import Image
        buffer = io.BytesIO()
        Image.new("RGB", (600, 600), (90, 20, 20)).save(buffer, "PNG")
        response = TestClient(main.app).post("/api/generate-guided", data={"action": "walk", "frame_count": "4", "seamless_loop": "true"},
                                             files={"reference": ("a.png", buffer.getvalue(), "image/png"), "driving_video": ("c.mp4", clip, "video/mp4")})
        self.assertEqual(response.status_code, 200, response.text)
        made = response.json()["generation"]
        self.assertEqual((self.queued[0]["13"]["inputs"]["file"], self.queued[0]["7"]["inputs"]["length"]), ("up_prepared_driving.mp4", 81))
        self.assertEqual((made["video_model"], made["driving_reference_treatment"]), ("mover", "looped_to_length"))


if __name__ == "__main__":
    unittest.main()
