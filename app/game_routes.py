"""HTTP adapters for the shared calibrated workflow services."""
import re
import shutil
import uuid
from importlib.util import find_spec
from pathlib import Path
from typing import Literal
from fastapi import HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import Field, model_validator
from PIL import Image, ImageDraw
import numpy as np
from .game_models import Contract, CharacterProfile, Workflow, GameExport, Review, Point, Guide, GraphSettings, Continuity
from . import game_workflow as game, subjects, unfinished


class ConvertRequest(Contract):
    workflow: Workflow = Field(default_factory=Workflow)
    background_mode: str = "chroma"
    threshold: float = Field(default=24, ge=0, le=255)
    feather: float = Field(default=18, ge=1, le=128)


class RekeyRequest(Contract):
    threshold: float = Field(default=24, ge=0, le=255)
    feather: float = Field(default=18, ge=1, le=128)
    mode: Literal["chroma", "video_matte", "character_only"] = "chroma"


class JoinRequest(Contract):
    other_job_id: str = Field(pattern=r"^[a-f0-9]{12}$")
    first_item_id: str
    last_item_id: str
    exact_anchor: bool = False


class Endpoint(Contract):
    job_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{12}$")
    source_id: str | None = None
    profile_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    profile_revision: int | None = Field(default=None, ge=1)
    hub_name: str | None = None

    @model_validator(mode="after")
    def endpoint_reference(self):
        direct = bool(self.job_id and self.source_id)
        hub = bool(self.profile_id and self.hub_name)
        if direct == hub or (direct and (self.profile_id or self.hub_name)) or (hub and (self.job_id or self.source_id)):
            raise ValueError("Choose either job_id/source_id or profile_id/hub_name for an endpoint.")
        return self


class TransitionRequest(Contract):
    first: Endpoint
    last: Endpoint
    prompt: str = Field(default="Move naturally between the declared hubs", max_length=1200)
    seed: str = "-1"
    frame_count: int = Field(default=3, ge=1, le=360)
    duration_seconds: float = Field(default=.3, gt=0)
    exact_anchor: bool = True
    video_frames: Literal[124, 192] = 124
    endpoint_padding: int = Field(default=16, ge=16, le=128)
    background_hex: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    background_threshold: float = Field(default=28, ge=0, le=255)
    background_feather: float = Field(default=20, ge=1, le=128)
    # "loops": build a motion guide from the two linked clips (outgoing clip from its
    # hand-over frame, cut to the incoming clip at the best-matching pose). H3 uses it
    # as a motion reference with both endpoint artworks as identity references
    # (guide length = video_frames). For cyclic changes.
    # "auto" (default): "anchored" when both endpoints are looping clips, otherwise
    # "none". The resolved guide is recorded in generation.json.
    guide: Literal["auto", "none", "loops", "anchored"] = "auto"
    # "anchored": pin the outgoing clip's frames leading into its hand-over at the
    # start of the render and the incoming clip's frames from its hand-over at the end
    # (stock MiniMaxH3AddGuide); H3 generates only the bridge, video_frames minus both.
    # Unset: the calmer loop (less silhouette change per frame) gets 56, the other 39.
    anchor_head: Literal[5, 22, 39, 56] | None = None
    anchor_tail: Literal[5, 22, 39, 56] | None = None
    anchor_model: Literal["i2v", "reference"] = "i2v"
    # "h3": H3's own prompt layout (alignment line, timed shot, positive wording, backdrop
    # plate as a location reference). "plain": one descriptive paragraph.
    prompt_format: Literal["h3", "plain"] = "h3"
    # True for anything that is more than a change of gait: a hop, jump, landing, mantle,
    # drop, stumble... The prompt describes the action, H3 renders it freely between the
    # endpoint artworks on a tall canvas, and every frame is kept at the render's own pace
    # (pick frames afterwards with the timeline tools).
    action: bool = False
    # Optional validation label for the clip: default inferred from the endpoints.
    motion_mode: Literal["idle", "in_place_gait", "foot_pivot_turn", "jump", "travelling_interaction", "fall"] | None = None
    # H3 render canvas at the character's own scale. "auto": "tall" (768x1344) for actions,
    # else "square" (768x768). "wide" is 1344x768 (long jumps, travel across the frame).
    # Tall and wide render freely between the endpoint artworks (guide "none").
    canvas: Literal["auto", "square", "tall", "wide"] = "auto"

    def canvas_name(self) -> str:
        if self.canvas != "auto":
            return self.canvas
        return "tall" if self.action else "square"

    @model_validator(mode="after")
    def provider_samples(self):
        if self.guide == "anchored" and self.anchor_head and self.anchor_tail and self.anchor_head+self.anchor_tail >= self.video_frames-4:
            raise ValueError("The pinned clips leave no frames for the transition; shorten anchor_head/anchor_tail or use 192 frames.")
        if self.canvas_name() != "square" and self.guide in ("anchored", "loops"):
            raise ValueError("Tall and wide canvases render freely between the endpoint artworks; use guide \"none\" or \"auto\".")
        return self


class GraphExportRequest(Contract):
    package_roots: list[str] = Field(default_factory=list)
    destinations: list[str] = Field(default_factory=list)  # default: the profile's delivery roots
    revision: int | None = Field(default=None, ge=1)
    template_id: str | None = None  # adds the controller template's coverage to the manifest


class ApplyTemplateRequest(Contract):
    template_id: str
    revision: int | None = Field(default=None, ge=1)
    save: bool = False  # False: return the proposed profile only


class BundleRequest(Contract):
    template_id: str
    destination: str | None = None  # default: SpriteTake Studio data/bundles
    bindings: dict[str, str] = Field(default_factory=dict)  # clip name -> job ID; overrides the graph
    allow_draft: bool = False


class CleanupRequest(Contract):
    item_id: str
    polygons: list[list[Point]]
    action: str = "erase"


def configure(job, data, workflow_text, action=None, ending="hold", render_size=None, background_hex=None, kind="character", name=""):
    if not workflow_text:
        return None
    settings = Workflow.model_validate_json(workflow_text)
    if render_size is not None:
        width, height = render_size if isinstance(render_size, tuple) else (render_size, render_size)
        if (settings.controls.render_width not in (None, width) or settings.controls.render_height not in (None, height)):
            raise ValueError(f"This provider pathway renders {width}×{height}. Requested dimensions are unsupported; choose a supported provider/framing or an explicit scale change.")
    profile = game.get_profile(data, settings.profile_id, settings.profile_revision)
    game.save_workflow(job, settings, profile)
    return game.structured_prompt(action, settings, profile.visual_style, ending, background_hex, kind, name) if action is not None else settings


def install_game_routes(app, data_dir, jobs_dir):
    def job(job_id):
        if not re.fullmatch(r"[a-f0-9]{12}", job_id):
            raise HTTPException(400, "Invalid job ID.")
        path = jobs_dir / job_id
        if not path.is_dir():
            raise HTTPException(404, "Job not found.")
        return path

    @app.get("/api/game/capabilities")
    def capabilities():
        return {"schema_version": 1, "profiles": True, "calibration": "manual measured reference and output",
                "masters": "native square or rectangular; transparent expansion", "timing": ["preserve_source", "retime", "uniform"],
                "interpolation": ["hold", "model-generated first/last in-betweens through MiniMax H3"],
                "packing": ["uniform", "MaxRects atlas; no rotation; multiple pages"], "camera_transforms": ["translation"],
                "unsupported_camera_transforms": ["zoom", "rotation"], "motion_policies": ["preserve", "authored_root", "physics_controlled"],
                "annotations": "manual; alpha-bounds proposals require confirmation", "strict_delivery": "pass or reasoned override for every applicable check",
                "coordinates": game.COORDINATES, "providers": {
                    "minimax_h3": {"dimensions": [[768, 768]], "guided": "broad generative motion reference; not frame-accurate skeletal control", "conditioning": ["reference", "first_frame", "first_last"], "inbetween": "distinct first/last; sampled from 124 or 192 source frames; output timing separate", "lengths": [124, 192], "fps": 24}},
                "continuity": {"metric": "upper-body centre relative to pivot", "axes": ["both", "horizontal"],
                               "reference": "linked clips' exported largest step or a recorded manual step", "default_factor": 1.5,
                               "image_difference": "reported separately; never stands in for position"},
                "pose_graph": {"interrupt_policies": ["committed", "wait_for_window", "cancel_anywhere"],
                               "coverage": "required edges, unleavable/unreachable hubs, left/right gait exit variants",
                               "external_packages": "read-only: any folder of <clip>/animation.json declaring entry_hub/exit_hub"},
                "root_travel": "per-step travel from annotated planted feet; interpolated across flight; speed contract per transition",
                "limits": {"combined_logical_pixels": 64_000_000, "page_pixels": 64_000_000, "frame_dimension": 16383}}

    @app.get("/api/game/profiles")
    def list_profiles():
        return {"profiles": game.profiles(data_dir)}

    @app.post("/api/game/profiles")
    def create_profile(profile: CharacterProfile):
        return game.save_profile(data_dir, profile)

    @app.get("/api/game/profile-templates")
    def list_templates():
        return {"templates": game.profile_templates()}

    @app.get("/api/game/profiles/{profile_id}")
    def read_profile(profile_id: str, revision: int | None = None):
        try:
            return game.get_profile(data_dir, profile_id, revision).model_dump()
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    def controller_template(template_id):
        from .controller_template import load_template
        if template_id is None:
            return None
        try:
            return load_template(template_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/game/controller-templates")
    def list_controller_templates():
        from .controller_template import load_templates, template_hash
        return {"templates": [{"template_id": t.template_id, "description": t.description, "hash": template_hash(t),
                               "states": [s.name for s in t.states],
                               "gait_changes": [x.name for x in t.transitions if x.kind == "gait_change"]}
                              for t in load_templates()]}

    @app.get("/api/game/controller-templates/{template_id}")
    def read_controller_template(template_id: str):
        from .controller_template import build_plan, template_hash
        template = controller_template(template_id)
        return {"template": template.model_dump(by_alias=True), "hash": template_hash(template), "build_plan": build_plan(template)}

    @app.post("/api/game/profiles/{profile_id}/apply-template")
    def apply_controller_template(profile_id: str, request: ApplyTemplateRequest):
        from .controller_template import apply_to_profile, build_plan
        template = controller_template(request.template_id)
        try:
            profile = game.get_profile(data_dir, profile_id, request.revision)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        proposed, changes = apply_to_profile(profile, template)
        saved = game.save_profile(data_dir, proposed) if request.save and not changes["unchanged"] else None
        return changes | {"profile": saved or proposed.model_dump(), "saved": saved is not None,
                          "build_plan": build_plan(template, proposed)}

    @app.post("/api/game/profiles/{profile_id}/bundle")
    async def export_bundle(profile_id: str, request: BundleRequest):
        from .character_bundle import BundleGateError, bindings_from_graph, write_bundle
        from .pose_graph import character_graph
        template = controller_template(request.template_id)
        try:
            profile = game.get_profile(data_dir, profile_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        bindings = bindings_from_graph(character_graph(profile, jobs_dir, None, template), template) | request.bindings
        destination = Path(request.destination) if request.destination else data_dir / "bundles"
        try:
            return await run_in_threadpool(write_bundle, data_dir, jobs_dir, profile, template, destination, bindings,
                                           allow_draft=request.allow_draft)
        except BundleGateError as exc:
            raise HTTPException(409, {"message": str(exc), "blocking": exc.blocking}) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/game/profiles/{profile_id}/graph")
    def read_graph(profile_id: str, package_root: list[str] = Query(default=[]), revision: int | None = None,
                   template: str | None = None):
        from .pose_graph import character_graph
        try:
            profile = game.get_profile(data_dir, profile_id, revision)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return character_graph(profile, jobs_dir, package_root, controller_template(template))

    @app.get("/api/game/profiles/{profile_id}/graph/transitions")
    def graph_transitions(profile_id: str, clip: str, frame: int = Query(ge=0), package_root: list[str] = Query(default=[])):
        from .pose_graph import legal_transitions
        graph = read_graph(profile_id, package_root)
        if not any(c["clip"] == clip for c in graph["clips"]):
            raise HTTPException(404, "Clip is not in this character's graph.")
        return {"clip": clip, "frame": frame, "transitions": legal_transitions(graph, clip, frame)}

    @app.post("/api/game/profiles/{profile_id}/graph/export")
    def export_graph(profile_id: str, request: GraphExportRequest):
        from .pose_graph import character_graph
        try:
            profile = game.get_profile(data_dir, profile_id, request.revision)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        graph = character_graph(profile, jobs_dir, request.package_roots, controller_template(request.template_id))
        written = []
        local = data_dir / "graphs" / profile.profile_id / f"graph_r{profile.revision}.json"
        game.write_json(local, graph)
        written.append(str(local))
        for root in list(dict.fromkeys(request.destinations or profile.delivery_roots)):
            target = Path(root).expanduser().resolve() / "clips" / f"graph_{profile.character_id}.json"
            game.write_json(target, graph)  # atomic replace; the graph is derived, so it is safe to refresh
            written.append(str(target))
        return {"paths": written, "coverage": graph["coverage"], "clip_count": len(graph["clips"])}

    @app.get("/api/game/jobs/{job_id}")
    def read_workflow(job_id: str):
        path = job(job_id)
        try:
            settings, profile = game.load_workflow(path)
            items, source = game.selected_sources(path)
            return {"job_id": job_id, "workflow": settings.model_dump(), "profile": profile.model_dump(),
                    "source": source, "frames": [i | {"url": f"/jobs/{job_id}/"+i["url"]} for i in items],
                    "latest_export": game.read_json(path / "game_export.json")}
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.put("/api/game/jobs/{job_id}")
    def edit_workflow(job_id: str, settings: Workflow):
        path = job(job_id)
        try:
            current, snapshot = game.load_workflow(path)
            profile = snapshot if settings.profile_id == snapshot.profile_id and settings.profile_revision in (None, snapshot.revision) else game.get_profile(data_dir, settings.profile_id, settings.profile_revision)
            game.save_workflow(path, settings, profile)
            return read_workflow(job_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/game/jobs/{job_id}/convert")
    async def convert(job_id: str, request: ConvertRequest):
        original = job(job_id)
        profile = game.get_profile(data_dir, request.workflow.profile_id, request.workflow.profile_revision)
        new_id = uuid.uuid4().hex[:12]
        target = jobs_dir / new_id
        target.mkdir()
        try:
            # Reuse retained native samples, preserving curation identities and
            # timestamps. Never reinterpret fitted legacy masters as native detail.
            for name in ("source.json", "generation.json", "curation.json"):
                if (original / name).is_file():
                    shutil.copy2(original / name, target / name)
            for path in original.iterdir():
                if path.is_file() and (path.stem == "source" or path.stem.startswith("reference") or path.stem == "prepared_reference"):
                    shutil.copy2(path, target / path.name)
            game.save_workflow(target, request.workflow, profile)
            from .pipeline import ensure_master_frames, remove_background
            originals = ensure_master_frames(original)
            directory = target / "master_frames"
            directory.mkdir()
            native = original / "source_frames"
            if not native.is_dir():
                raise ValueError("Native source frames are unavailable; fitted legacy masters cannot restore detail. Re-import the original video.")
            shutil.copytree(native, target / "source_frames")
            for source in originals:
                raw = native / Path(source["url"]).name
                if not raw.is_file():
                    raise ValueError("A native frame is missing. Re-import the retained source video.")
                with Image.open(raw) as opened:
                    pixels = np.asarray(opened.convert("RGB"))
                rgba = remove_background(pixels, request.background_mode, subjects.key_of(original), request.threshold, request.feather, *subjects.cut_of(original))
                game.native_master(target, Image.fromarray(rgba, "RGBA")).save(directory / raw.name)
            if (original / "generated_frames").is_dir():
                shutil.copytree(original / "generated_frames", target / "generated_frames")
                settings = request.workflow.model_copy(deep=True)
                settings.deviations.append("Copied legacy generated frames may have been fitted; inspect calibration or regenerate them.")
                game.save_workflow(target, settings, profile)
            source = game.read_json(target / "source.json", {})
            with Image.open(next(directory.glob("*.png"))) as opened:
                source.update(master_width=opened.width, master_height=opened.height, position_lock=False)
            game.write_json(target / "source.json", source)
            game.write_json(target / "conversion.json", {"source_job_id": job_id, "native_samples_preserved": True})
            from .pipeline import rebuild_exports, load_curation
            await run_in_threadpool(rebuild_exports, target, load_curation(target), 4, 24, None, "nearest")
            return read_workflow(new_id)
        except Exception as exc:
            shutil.rmtree(target)
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/game/jobs/{job_id}/export")
    async def export_game(job_id: str, options: GameExport):
        try:
            return await run_in_threadpool(game.build_export, job(job_id), options)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/game/jobs/{job_id}/reviews")
    def reviews(job_id: str, values: dict[str, Review]):
        try:
            game.record_reviews(job(job_id), values)
            return {"recorded": list(values), "fingerprint": game.review_fingerprint(job(job_id))}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/game/jobs/{job_id}/guides")
    def guides(job_id: str):
        try:
            return game.guide_assets(job(job_id))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/game/jobs/{job_id}/rekey")
    async def rekey(job_id: str, request: RekeyRequest | None = None):
        """Re-key a job's frames in place from its retained raw renders with the current keyer."""
        from . import refine
        request = request or RekeyRequest()
        from . import main
        if main.GENERATION_LOCK.locked():
            raise HTTPException(409, "Another generation is running.")
        try:
            return await run_in_threadpool(refine.rekey_job, job(job_id), request.threshold, request.feather, request.mode)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    if find_spec("app.packed_clip"):  # an optional export, for a game with its own importer
        from .packed_clip import add_route
        add_route(app, job, data_dir)

    @app.post("/api/game/jobs/{job_id}/loop-cut")
    async def loop_cut(job_id: str, min_seconds: float = Query(default=.3, gt=0), max_seconds: float = Query(default=1.6, gt=0)):
        """Cut one seamless cycle from a looping render (see refine.cut_loop)."""
        from . import refine
        try:
            return await run_in_threadpool(refine.cut_loop, job(job_id), min_seconds, max_seconds)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/game/jobs/{job_id}/auto-contacts")
    async def auto_contacts(job_id: str, confidence: float = Query(default=.6, ge=0, le=1)):
        from . import refine
        try:
            return await run_in_threadpool(refine.annotate_job, job(job_id), confidence)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/game/jobs/{job_id}/proposals")
    def proposals(job_id: str):
        return game.landmark_proposals(job(job_id))

    @app.post("/api/game/jobs/{job_id}/cleanup")
    def cleanup(job_id: str, request: CleanupRequest):
        from .pipeline import ensure_frame_sources, load_curation, save_curation
        path = job(job_id)
        game.load_workflow(path)
        curation = load_curation(path)
        item = next((i for i in curation if i["item_id"] == request.item_id), None)
        if item is None or request.action not in {"erase", "restore"}:
            raise HTTPException(422, "Choose an existing frame and erase/restore action.")
        if any(len(p) < 3 for p in request.polygons):
            raise HTTPException(422, "Each cleanup polygon requires at least three points.")
        sources = {s["source_id"]: s for s in ensure_frame_sources(path)}
        source = sources[item["source_id"]]
        with Image.open(path / source["url"]) as opened:
            image = opened.convert("RGBA")
        mask = Image.new("L", image.size)
        draw = ImageDraw.Draw(mask)
        for polygon in request.polygons:
            draw.polygon([(p.x, p.y) for p in polygon], fill=255)
        if request.action == "erase":
            image.paste((0, 0, 0, 0), (0, 0, image.width, image.height), mask)
        else:
            history = game.read_json(path / "generated_frames" / f"{item['source_id']}.json", {})
            parent = sources.get(history.get("parent_source_id"))
            if parent is None:
                raise HTTPException(422, "No previous cleanup source exists to restore.")
            with Image.open(path / parent["url"]) as original:
                image.paste(original.convert("RGBA"), (0, 0), mask)
        new_id = "generated_"+uuid.uuid4().hex[:16]
        directory = path / "generated_frames"
        directory.mkdir(exist_ok=True)
        image = game.canonical_rgba(image)
        image.save(directory / f"{new_id}.png")
        game.write_json(directory / f"{new_id}.json", {"parent_source_id": item["source_id"], "cleanup": request.model_dump()})
        item["source_id"] = new_id
        # Retain the original occurrence as disabled, satisfying immutable-source
        # curation while keeping events attached to the edited occurrence ID.
        original_ids = {s["source_id"] for s in sources.values() if s.get("kind") == "original"}
        if source["source_id"] in original_ids and not any(i["source_id"] == source["source_id"] for i in curation):
            curation.append({"item_id": "item_"+uuid.uuid4().hex[:16], "source_id": source["source_id"], "enabled": False})
        save_curation(path, curation)
        return {"source_id": new_id, "item_id": request.item_id, "url": f"/jobs/{job_id}/generated_frames/{new_id}.png", "reviews_invalidated": True}

    @app.post("/api/game/jobs/{job_id}/join")
    def compare_join(job_id: str, request: JoinRequest):
        first, second = job(job_id), job(request.other_job_id)
        first_settings, first_profile = game.load_workflow(first)
        second_settings, second_profile = game.load_workflow(second)
        aa, _ = game.selected_sources(first)
        bb, _ = game.selected_sources(second)
        a = next((i for i in aa if i["item_id"] == request.first_item_id), None)
        b = next((i for i in bb if i["item_id"] == request.last_item_id), None)
        if a is None or b is None:
            raise HTTPException(400, "Join endpoint is not enabled in its timeline.")
        fa, ta, pa, *_ = game.logical_frames(first, first_settings, [a])
        fb, tb, pb, *_ = game.logical_frames(second, second_settings, [b])
        # Anchor align into a common canvas, retaining all artwork.
        x0 = math_floor(min(-pa[0]["x"], -pb[0]["x"]))
        y0 = math_floor(min(-pa[0]["y"], -pb[0]["y"]))
        w = math_ceil(max(fa[0].width-pa[0]["x"], fb[0].width-pb[0]["x"])-x0)
        h = math_ceil(max(fa[0].height-pa[0]["y"], fb[0].height-pb[0]["y"])-y0)
        if w*h > 64_000_000:
            raise HTTPException(422, "Join preview exceeds memory limit.")
        canvases = []
        for frame, pivot in [(fa[0], pa[0]), (fb[0], pb[0])]:
            canvas = Image.new("RGBA", (w, h))
            canvas.paste(frame, (round(-pivot["x"]-x0), round(-pivot["y"]-y0)))
            canvases.append(canvas)
        diff = float(np.mean(np.abs(np.asarray(canvases[0]).astype(float)-np.asarray(canvases[1]).astype(float))))
        diff_masked = game.frame_distance(canvases[0], canvases[1])
        landmark_differences = {}
        for name in {p.name for p in first_settings.landmarks if p.item_id == a["item_id"] and p.confirmed}:
            ap = next((p for p in first_settings.landmarks if p.item_id == a["item_id"] and p.name == name and p.confirmed), None)
            bp = next((p for p in second_settings.landmarks if p.item_id == b["item_id"] and p.name == name and p.confirmed), None)
            if ap and bp and ap.coordinate_space == bp.coordinate_space == "render":
                av = np.array([ap.position.x*ta[0]["raster_scale"][0]+ta[0]["translation"][0]-pa[0]["x"], ap.position.y*ta[0]["raster_scale"][1]+ta[0]["translation"][1]-pa[0]["y"]])
                bv = np.array([bp.position.x*tb[0]["raster_scale"][0]+tb[0]["translation"][0]-pb[0]["x"], bp.position.y*tb[0]["raster_scale"][1]+tb[0]["translation"][1]-pb[0]["y"]])
                landmark_differences[name] = float(np.linalg.norm(av-bv))
        def aligned(frame, pivot):
            canvas = Image.new("RGBA", (w, h))
            canvas.paste(frame, (round(-pivot["x"]-x0), round(-pivot["y"]-y0)))
            return canvas
        def neighbour_step(directory, settings_, items_, occurrence, offset, endpoint):
            index = next(n for n, i in enumerate(items_) if i["item_id"] == occurrence["item_id"])+offset
            if not 0 <= index < len(items_):
                return None
            try:
                frames_, _, pivots_, *_ = game.logical_frames(directory, settings_, [items_[index]])
            except ValueError:
                return None  # e.g. neighbour lacks the root landmark its motion policy requires
            return game.frame_distance(aligned(frames_[0], pivots_[0]), aligned(*endpoint))
        step_a = neighbour_step(first, first_settings, aa, a, -1, (fa[0], pa[0]))
        step_b = neighbour_step(second, second_settings, bb, b, 1, (fb[0], pb[0]))
        steps = [v for v in (step_a, step_b) if v is not None]
        adjacent = {"join_distance": diff_masked, "step_before_join": step_a, "step_after_join": step_b}
        if not steps:
            adjacent |= {"status": "unchecked", "reason": "Neither clip has a neighbouring frame to compare."}
        elif max(steps) > 0 and diff_masked > 2.5*max(steps):
            adjacent |= {"status": "failed", "reason": "The join step is much larger than the adjacent motion on either side."}
        else:
            adjacent |= {"status": "unchecked", "reason": "No jump detected by distance; review the preview for pose continuity."}
        positional = join_positions(first, first_settings, aa, a, second, second_settings, bb, b, first_profile)
        if positional["status"] == "failed":
            adjacent |= {"status": "failed", "reason": positional["reason"]}
        name = f"join_{uuid.uuid4().hex[:12]}.webp"
        canvases[0].save(first / name, save_all=True, append_images=[canvases[1]], duration=250, loop=0, lossless=True)
        first_height = first_settings.calibration.standing_height_source_pixels
        second_height = second_settings.calibration.standing_height_source_pixels
        facing_pair = [first_settings.controls.end_facing or first_settings.controls.facing, second_settings.controls.facing]
        compatible = first_profile.character_id == second_profile.character_id and facing_pair[0] == facing_pair[1]
        pose_status = ("passed" if max(landmark_differences.values()) <= first_profile.pose_tolerance else "failed") if landmark_differences else "unchecked"
        return {"preview_url": f"/jobs/{job_id}/{name}", "scale_difference": abs(first_height*ta[0]["raster_scale"][1]-second_height*tb[0]["raster_scale"][1]) if first_height and second_height else None,
                "scale_unavailable_reason": None if first_height and second_height else "Both clips need measured standing calibration provenance.",
                "pose_differences_pixels": landmark_differences, "pose_tolerance_pixels": first_profile.pose_tolerance,
                "pose_status": pose_status,
                "endpoint_status": "failed" if not compatible else (("passed" if diff == 0 else "failed") if request.exact_anchor else pose_status),
                "profile_compatible": first_profile.character_id == second_profile.character_id,
                "anchor_difference": {"x": pb[0]["x"]-pa[0]["x"], "y": pb[0]["y"]-pa[0]["y"]},
                "mean_rgba_difference": diff, "duplicate_endpoint": diff == 0,
                "facing": facing_pair,
                "exact_anchor_requested": request.exact_anchor, "adjacent_motion_status": adjacent["status"], "adjacent_motion": adjacent,
                "positional_continuity": positional}

    @app.post("/api/game/transitions")
    async def transition(request: TransitionRequest):
        made = await create_transition(request)
        return made if isinstance(made, JSONResponse) else read_workflow(made)

    async def create_transition(request: TransitionRequest) -> str | JSONResponse:
        from . import main
        from .pipeline import ensure_frame_sources, reset_curation, rebuild_exports
        hub_profiles = []
        def resolve(endpoint):
            if endpoint.hub_name:
                try:
                    hub_profile = game.get_profile(data_dir, endpoint.profile_id, endpoint.profile_revision)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                hub_profiles.append(hub_profile)
                hub = next((h for h in hub_profile.hubs if h.name == endpoint.hub_name), None)
                if hub is None:
                    raise HTTPException(422, "Named hub is missing from the requested profile revision.")
                if not hub.job_id:
                    raise HTTPException(422, f"Hub {hub.name} has no stored artwork yet; save its job_id/source_id in the profile first.")
                return Endpoint(job_id=hub.job_id, source_id=hub.source_id)
            return endpoint
        first_endpoint, last_endpoint = resolve(request.first), resolve(request.last)
        first, last = job(first_endpoint.job_id), job(last_endpoint.job_id)
        settings, profile = game.load_workflow(first)
        last_settings, last_profile = game.load_workflow(last)
        if hub_profiles:
            # Named hubs come from a specific profile revision (latest unless pinned);
            # the new clip must validate against that revision, not an endpoint job's older snapshot.
            profile = hub_profiles[0]
        first_target = game.target_standing_height(settings, profile)[0]
        last_target = game.target_standing_height(last_settings, last_profile)[0]
        if profile.character_id != last_profile.character_id or abs(first_target-last_target) > first_target*profile.scale_tolerance:
            raise HTTPException(422, "Transition endpoints require compatible character calibration. Explicitly calibrate both clips first.")
        if main.GENERATION_LOCK.locked():
            raise HTTPException(409, "Another generation is running.")
        originals, images, pivots = [], [], []
        for directory, endpoint in [(first, first_endpoint), (last, last_endpoint)]:
            frame = next((s for s in ensure_frame_sources(directory) if s["source_id"] == endpoint.source_id), None)
            if frame is None:
                raise HTTPException(422, "Endpoint source does not exist.")
            originals.append(directory / frame["url"])
            source_settings, _ = game.load_workflow(directory)
            all_items, _ = game.selected_sources(directory)
            item = next((i for i in all_items if i["source_id"] == endpoint.source_id), None)
            if item is None:
                raise HTTPException(422, "Transition endpoints must be enabled occurrences.")
            logical, _, anchors, *_ = game.logical_frames(directory, source_settings, [item])
            box = logical[0].getchannel("A").getbbox()
            if not box:
                raise HTTPException(422, "A transition cannot start or end on an empty frame.")
            images.append(logical[0].crop(box))
            pivots.append({"x": anchors[0]["x"]-box[0], "y": anchors[0]["y"]-box[1]})
        # Prepare calibrated endpoint artwork in one anchor-aligned coordinate
        # space, removing only padding, never fitting either pose independently.
        padding = request.endpoint_padding
        left = min(-p["x"] for p in pivots)-padding
        top = min(-p["y"] for p in pivots)-padding
        width = math_ceil(max(image.width-p["x"] for image,p in zip(images,pivots))-left)+padding
        height = math_ceil(max(image.height-p["y"] for image,p in zip(images,pivots))-top)+padding
        try:
            main._require_h3_endpoints()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        # Centre the anchor horizontally, as in the loops' own renders, so a stride
        # reaching far behind or ahead keeps the room it had there (a tight left edge
        # clipped trailing feet). In the square, spare height goes below the ground; in
        # taller canvases the ground sits low and the room goes above the subject.
        canvas_w, canvas_h = main.H3_CANVASES[request.canvas_name()]
        behind = max(p["x"] for p in pivots)
        ahead = max(image.width-p["x"] for image, p in zip(images, pivots))
        if max(behind, ahead) <= canvas_w/2:
            left, width = -canvas_w/2, canvas_w
        if canvas_h > 768:
            below = max(image.height-p["y"] for image, p in zip(images, pivots))
            top = -(canvas_h-math_ceil(below)-padding)
        height = max(height, canvas_h) if canvas_h == 768 else canvas_h
        if -top < max(p["y"] for p in pivots):
            raise HTTPException(422, "The endpoints do not fit the canvas height at their calibrated scale.")
        if width > canvas_w or height > canvas_h:
            raise HTTPException(422, f"H3 transition endpoints must fit {canvas_w}×{canvas_h} without scaling. Choose a larger canvas or an explicit recorded scale reduction.")
        target = jobs_dir / uuid.uuid4().hex[:12]
        (target / "master_frames").mkdir(parents=True)
        main.CANCELLATION_EVENT.clear()
        try:
            (target / "source_frames").mkdir()
            for n, (image, pivot) in enumerate(zip(images, pivots)):
                canvas = Image.new("RGBA", (width, height))
                canvas.paste(image, (round(-pivot["x"]-left), round(-pivot["y"]-top)))
                canvas.save(target / "master_frames" / f"frame_{n:03d}.png")
                canvas.save(target / "source_frames" / f"frame_{n:03d}.png")
            settings = settings.model_copy(deep=True)
            settings.events, settings.landmarks, settings.supports, settings.phases, settings.reviews = [], [], [], [], {}
            settings.motion.camera_offsets, settings.motion.static_features = {}, {}
            settings.motion.reference_travel = {}
            settings.motion.policy = "preserve"
            settings.motion.unsupported_transform = None
            settings.controls.camera_mode = "fixed"
            settings.controls.observed_facing = None
            settings.controls.observed_entry_hub = settings.controls.observed_exit_hub = None
            settings.guide = Guide()
            # Source loop occurrence IDs are invalid in this new timeline.
            settings.graph = GraphSettings()
            settings.continuity = Continuity(linked_job_ids=list(dict.fromkeys([first.name, last.name])),
                entry_speed_job_id=first.name if settings.controls.motion_mode == "in_place_gait" else None,
                exit_speed_job_id=last.name if last_settings.controls.motion_mode == "in_place_gait" else None)
            settings.calibration.standing_source_id = None
            settings.calibration.standing_height_source_pixels = None
            settings.calibration.standing_measurements = []
            settings.calibration.scale, settings.calibration.corrective_scale = 1, 1
            settings.calibration.anchor = Point(x=-left, y=-top)
            settings.master_width = settings.master_height = None
            settings.logical_width = settings.logical_height = None
            settings.calibration.provenance = f"Inherited from {first.name} profile revision {profile.revision}; no standing measurement in this transition."
            settings.timing.policy = "retime"
            settings.timing.duration_seconds = request.duration_seconds
            settings.timing.durations = {}
            settings.timing.frame_count = None
            settings.timing.fps = 24
            settings.timing.playback = "once"
            settings.timing.trim_start, settings.timing.trim_end = 0, None
            settings.controls.entry_hub = request.first.hub_name or first_settings_name(game.load_workflow(first)[0], "exit")
            settings.controls.exit_hub = request.last.hub_name or first_settings_name(last_settings, "entry")
            first_controls = game.load_workflow(first)[0].controls
            settings.controls.facing = first_controls.end_facing or first_controls.facing
            settings.controls.end_facing = last_settings.controls.facing
            settings.controls.motion_mode = request.motion_mode or ("foot_pivot_turn" if settings.controls.facing != settings.controls.end_facing else
                "in_place_gait" if first_controls.motion_mode == last_settings.controls.motion_mode == "in_place_gait" else "idle")
            game.save_workflow(target, settings, profile)
            curation = reset_curation(target)
            kind, name = subjects.of(first)  # both clips show the same thing
            shown = {"subject": kind, "subject_name": name, "vanishes": subjects.cut_of(first)[1] and kind != "effect"}
            request.background_hex = request.background_hex or subjects.screen_of(first, target / "master_frames/frame_000.png", target / "master_frames/frame_001.png")
            shown["background_hex"] = request.background_hex
            game.write_json(target / "source.json", {"processing_settings": shown, "width": width, "height": height, "master_width": width, "master_height": height,
                "source_fps": 2/request.duration_seconds, "duration_seconds": request.duration_seconds, "selected_indices": [0, 1], "selected_timestamps": [0, request.duration_seconds/2]})
            requested_seed, seed = main._resolve_seed(request.seed)
            guide, guide_info, guide_note = request.guide, None, None
            colour = tuple(int((request.background_hex or "#808080").lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
            if guide == "auto" and request.canvas_name() != "square":
                guide, guide_note = "none", f"auto: the {request.canvas_name()} canvas renders freely between the endpoint artworks"
            if guide in ("auto", "anchored"):
                from .guides import anchor_clips
                try:
                    guide_info = await run_in_threadpool(anchor_clips, first, first_endpoint.source_id, request.first.hub_name,
                        last, last_endpoint.source_id, request.last.hub_name, request.anchor_head, request.anchor_tail,
                        (-left, -top), (768, 768), target, colour, guide == "auto")
                except ValueError as exc:
                    if guide == "anchored":
                        raise HTTPException(422, str(exc)) from exc
                    guide, guide_note = "none", f"auto: {exc}"
                else:
                    guide = "anchored"
                    guide_info["bridge_frames"] = request.video_frames-guide_info["head_frames"]-guide_info["tail_frames"]
                    if guide_info["bridge_frames"] < 4:
                        raise HTTPException(422, "The pinned clips leave no frames for the transition; shorten anchor_head/anchor_tail or use 192 frames.")
                    guide_info["model"] = request.anchor_model
            h3_mode = ({"i2v": "anchored_i2v", "reference": "anchored_reference"}[request.anchor_model] if guide == "anchored"
                       else "loops_reference" if guide == "loops" else "first_last")
            if request.prompt_format == "h3":
                prompt = game.h3_transition_prompt(request.prompt, settings, profile.visual_style, request.background_hex,
                    request.video_frames, h3_mode, *((guide_info["head_frames"], guide_info["tail_frames"]) if guide == "anchored" else ()),
                    action_clip=request.action, kind=kind, name=name)
            else:
                prompt = game.structured_prompt(request.prompt, settings, profile.visual_style, "hold", request.background_hex, kind, name)
                if guide != "none":
                    prompt += " " + main.transition_suffix(guide == "anchored", kind, name)
            # If its frames cannot join the two clips, the video can still be opened as an animation of its own.
            unfinished.start(target)
            unfinished.note(target, settings={"frame_count": max(2, min(request.frame_count+2, request.video_frames)),
                "columns": 4, "cell_size": 256, "output_fps": 24, "background_mode": "chroma",
                "threshold": request.background_threshold, "feather": request.background_feather, "preserve_source": True, **shown},
                generation={"action": request.prompt, "effective_prompt": prompt, "resolved_seed": str(seed),
                            "video_model": "minimax_h3", "unfinished_transition": request.model_dump()})
            main.begin_activity(target.name)
            if guide == "anchored":
                saved, generated = await run_in_threadpool(main._generate_h3_anchored_inbetween, target,
                    target / "master_frames/frame_000.png", target / "master_frames/frame_001.png", guide_info, request.video_frames,
                    curation[0]["item_id"], prompt, seed, request.frame_count, "chroma",
                    request.background_threshold, request.background_feather, request.background_hex, request.anchor_model)
            elif guide == "loops":
                from .guides import transition_guide
                guide_path = target / "guide_loops.mp4"
                guide_info = await run_in_threadpool(transition_guide, first, first_endpoint.source_id, request.first.hub_name,
                    last, last_endpoint.source_id, request.last.hub_name, (-left, -top), (768, 768), guide_path,
                    request.video_frames, colour)
                saved, generated = await run_in_threadpool(main._generate_h3_guided_inbetween, target,
                    target / "master_frames/frame_000.png", target / "master_frames/frame_001.png", guide_path, request.video_frames,
                    curation[0]["item_id"], prompt, seed, request.frame_count, "chroma",
                    request.background_threshold, request.background_feather, request.background_hex)
            else:
                saved, generated = await run_in_threadpool(main._generate_inbetween, target, target / "master_frames/frame_000.png",
                    target / "master_frames/frame_001.png", curation[0]["item_id"], prompt, seed, request.frame_count, "chroma",
                    request.background_threshold, request.background_feather, request.exact_anchor,
                    video_frames=request.video_frames, background_hex=request.background_hex)
            if not request.exact_anchor:
                from .pipeline import save_curation
                originals_ids = {i["item_id"] for i in curation}
                saved = save_curation(target, [i | {"enabled": False} if i["item_id"] in originals_ids else i for i in saved])
            generation = {"kind": "cross_clip_transition", "source_endpoints": request.model_dump(),
                "resolved_seed": str(seed), "effective_prompt": prompt, "exact_anchor": request.exact_anchor,
                "adjacent_motion": "unchecked", "provider": "minimax_h3",
                "native_source_frames": guide_info.get("video_frames", request.video_frames) if guide_info else request.video_frames,
                "guide": guide_info, "guide_mode": guide, "guide_note": guide_note,
                "native_source_fps": 24, "background_hex": request.background_hex,
                "profile_revision": profile.revision,
                "output_duration_seconds": request.duration_seconds}

            def conclude():  # in one thread, which ends what it began even when the app closes meanwhile
                rebuild_exports(target, saved, 4, 24, None, "nearest")
                game.write_json(target / "generation.json", generation)
                unfinished.done(target)
            await run_in_threadpool(conclude)
            main.complete_activity("Cross-clip transition is ready for join inspection.")
            return target.name
        except Exception as exc:
            return main.render_failed(target, exc, "Transition cancelled.", 422)


JOIN_CONTEXT = 3


def join_positions(first, first_settings, aa, a, second, second_settings, bb, b, profile):
    """Upper-body positions for frames either side of the join, not only the endpoints.

    An exact join surrounded by a jump is still a jump."""
    from . import continuity as cont
    ia = next(n for n, i in enumerate(aa) if i["item_id"] == a["item_id"])
    ib = next(n for n, i in enumerate(bb) if i["item_id"] == b["item_id"])
    sequence = [(first, first_settings, item, "first", n) for n, item in enumerate(aa) if ia-JOIN_CONTEXT < n <= ia]
    sequence += [(second, second_settings, item, "second", n) for n, item in enumerate(bb) if ib <= n < ib+JOIN_CONTEXT]
    frames, pivots, labels = [], [], []
    for directory, settings, item, clip, index in sequence:
        try:
            logical, _, anchors, *_ = game.logical_frames(directory, settings, [item])
        except ValueError as exc:
            return {"status": "unchecked", "reason": f"Cannot place {clip} clip frame {index}: {exc}"}
        frames.append(logical[0])
        pivots.append(anchors[0])
        labels.append({"clip": clip, "timeline_index": index, "item_id": item["item_id"]})
    body = subjects.is_body(subjects.of(first)[0])
    positions = cont.local_positions(frames, pivots, region="upper" if body else "whole")
    steps = cont.positional_steps(positions)["steps"]
    for step in steps:
        step["from_frame"], step["to_frame"] = labels[step["from"]], labels[step["to"]]
        step["across_join"] = labels[step["from"]]["clip"] != labels[step["to"]]["clip"]
    reference, provenance = None, None
    for directory, settings in ((first, first_settings), (second, second_settings)):
        if settings.timing.playback == "loop":
            manifest, _ = game.linked_manifest(directory, directory.name)
            value = (manifest or {}).get("continuity", {}).get("largest_step_px")
            if value is not None and (reference is None or value > reference):
                reference, provenance = value, f"largest step of loop {directory.name}'s latest export"
    measured = [s["upper_body_px"] for s in steps if s["upper_body_px"] is not None]
    factor = profile.continuity_factor
    if reference is None and len(measured) >= 3:
        reference, provenance = float(np.median(measured)), "median step within the join window (no exported loop on either side)"
        factor = 2.5
    result = {"window_frames": labels, "steps": steps, "reference_step_px": reference, "reference_provenance": provenance,
              "factor": factor, "metric": f"{'upper-body' if body else 'artwork'} centre relative to pivot, export pixels"}
    if reference is None or not measured:
        return result | {"status": "unchecked", "reason": "Too few measurable frames around the join."}
    offenders = [s for s in steps if s["upper_body_px"] is not None and s["upper_body_px"] > factor*reference]
    if offenders:
        worst = max(offenders, key=lambda s: s["upper_body_px"])
        return result | {"status": "failed", "offending_steps": offenders,
                         "reason": f"{'Upper body' if body else 'The artwork'} jumps {worst['upper_body_px']:.1f} px between {worst['from_frame']['clip']} frame "
                                   f"{worst['from_frame']['timeline_index']} and {worst['to_frame']['clip']} frame {worst['to_frame']['timeline_index']} "
                                   f"(limit {factor*reference:.1f} px)."}
    return result | {"status": "passed", "reason": "Every step around the join is within the positional limit."}


def first_settings_name(settings, side):
    return settings.controls.exit_hub if side == "exit" else settings.controls.entry_hub


def math_floor(value):
    import math
    return math.floor(value)


def math_ceil(value):
    import math
    return math.ceil(value)
