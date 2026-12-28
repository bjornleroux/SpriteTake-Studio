"""MCP adapter for the shared local SpriteTake Studio backend.

Run with python tools/sprite_studio_mcp.py. Standard output is protocol-only.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import io
import os
import re
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver import Image as MCPImage
from mcp.types import ToolAnnotations
from PIL import Image

from . import local_server
from .mcp_models import AnimationOptions, ImportOptions, SheetOptions
from .game_models import CharacterProfile, Workflow, GameExport, Review
from .updates import VERSION

ROOT = Path(__file__).resolve().parents[1]
IMAGE_LIMIT = 32 * 1024 * 1024
VIDEO_LIMIT = 256 * 1024 * 1024


def identifier(value: str, length: int) -> str:
    if not re.fullmatch(rf"[a-f0-9]{{{length}}}", value):
        raise ValueError(f"Expected a {length}-character hexadecimal ID.")
    return value


def image_input(image_path: str | None, image_base64: str | None) -> tuple[str, bytes]:
    if bool(image_path) == bool(image_base64):
        raise ValueError("Provide exactly one of image_path or image_base64.")
    if image_path:
        path = Path(image_path).expanduser().resolve(strict=True)
        if not path.is_file() or path.stat().st_size > IMAGE_LIMIT:
            raise ValueError("Concept image must be a file of at most 32 MiB.")
        content = path.read_bytes()
    else:
        encoded = image_base64
        if encoded.startswith("data:"):
            header, separator, encoded = encoded.partition(",")
            if not separator or ";base64" not in header:
                raise ValueError("Use a base64 image data URL.")
        if len(encoded) > ((IMAGE_LIMIT + 2) // 3) * 4:
            raise ValueError("Concept image exceeds 32 MiB.")
        try:
            content = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Invalid image base64.") from exc
    if not content or len(content) > IMAGE_LIMIT:
        raise ValueError("Concept image must contain between 1 byte and 32 MiB.")
    with Image.open(io.BytesIO(content)) as image:
        suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}.get(image.format)
        if not suffix:
            raise ValueError("Concept image must be PNG, JPEG or WebP.")
        if image.width * image.height > 64_000_000:
            raise ValueError("Concept image exceeds 64 million pixels.")
        image.verify()
    return "concept" + suffix, content


class SpriteStudioClient:
    def __init__(self, base_url: str, autostart: bool = True):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.username or parsed.password or parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise ValueError("Backend must be a local http://127.0.0.1:PORT or http://localhost:PORT URL.")
        self.base_url = base_url.rstrip("/")
        # The usual address means "wherever SpriteTake Studio is": it moves when another program has that port.
        self.follow = parsed.port == local_server.PREFERRED_PORT
        self.autostart = autostart
        self.start_lock = asyncio.Lock()

    async def ensure_backend(self):
        async with self.start_lock:
            if await self.connected():
                return
            if not self.autostart:
                raise RuntimeError("Start SpriteTake Studio first, or enable MCP backend autostart.")
            if not self.follow:
                raise RuntimeError(f"SpriteTake Studio is not running at {self.base_url}. Autostart picks its own port: "
                                   "start your custom-port backend separately, or leave out --backend-url.")
            log_path = ROOT / "data" / "mcp-backend.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("ab") as log:
                process = subprocess.Popen([sys.executable, "-m", "app.main", "--no-browser"],
                                           cwd=ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                await asyncio.sleep(0.25)
                if await self.connected():
                    return
                if process.poll():  # 0 means it found SpriteTake Studio already running
                    raise RuntimeError(f"Backend startup failed. See {log_path}.")
            raise RuntimeError(f"Backend startup timed out. See {log_path}.")

    async def connected(self) -> bool:
        """Is SpriteTake Studio at the last known address, or, for the usual one, at another of its ports?"""
        if await asyncio.to_thread(local_server.answers, urlparse(self.base_url).port or 80):
            return True
        url = await asyncio.to_thread(local_server.find_running) if self.follow else None
        self.base_url = url or self.base_url
        return url is not None

    def absolute_urls(self, value):
        if isinstance(value, dict):
            return {key: self.absolute_urls(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.absolute_urls(item) for item in value]
        if isinstance(value, str) and value.startswith("/jobs/"):
            return self.base_url + value
        return value

    async def request(self, method: str, path: str, **kwargs) -> dict:
        await self.ensure_backend()
        async with httpx.AsyncClient(base_url=self.base_url, timeout=120, trust_env=False) as client:
            response = await client.request(method, path, **kwargs)
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(f"SpriteTake Studio ({response.status_code}): {detail}")
        return self.absolute_urls(response.json())


def create_server(client: SpriteStudioClient) -> MCPServer:
    server = MCPServer("SpriteTake Studio", version=VERSION,
                     instructions="Animate a concept image with animate_sprite, poll get_sprite_task until completed, then use get_sprite_job or export_sprite_sheet. Check sprite_studio_status for model availability. Dimensions are export pixels, independent of model rendering resolution. Tasks continue in SpriteTake Studio after this MCP disconnects.")
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
    mutate = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)

    @server.tool(annotations=read_only)
    async def sprite_studio_status() -> dict[str, Any]:
        """Check available local animation models, model files and supported render lengths."""
        status = await client.request("GET", "/api/status")
        status["export_limits"] = {"max_pixels": 64_000_000, "max_frame_dimension": 16383, "max_columns": 256,
                                   "formats": ["PNG sheet", "transparent PNG frames", "animated WebP", "JSON manifest"]}
        return status

    @server.tool(annotations=read_only)
    async def list_sprite_presets() -> dict[str, Any]:
        """List built-in and custom motion prompts for each kind of subject (character, creature, vehicle, object, effect) with their recommended ending, room, H3 length, sprite frame count and FPS. In "template", put your own word for the subject in place of {subject}. Pass the id of the one you use as options.preset_id."""
        return await client.request("GET", "/api/prompt-presets")

    @server.tool(annotations=mutate)
    async def animate_sprite(action: str, image_path: str | None = None, image_base64: str | None = None,
                             options: AnimationOptions | None = None, sheet: SheetOptions | None = None,
                             last_image_path: str | None = None, last_image_base64: str | None = None) -> dict[str, Any]:
        """Start local animation of any sprite: a person, an animal, a space ship, a coin, an explosion. Say which with options.subject and options.subject_name; for anything that bursts or vanishes use conditioning_mode "first_frame", so that it starts from exactly this picture, and "reference" for a flame or glow that loops. Returns task_id. Supply image_path OR image_base64 for the first/identity image. Distinct endpoints: add last_image_path OR last_image_base64; selects first_last and hold ending unless contradictory settings were explicitly supplied. Both images must share source scale/coordinates; calibrated workflows use their measured transform. Renders with the video model chosen in SpriteTake Studio (sprite_studio_status: active_model); MiniMax H3 renders 768-square, 124 or 192 source frames. Poll get_sprite_task for job/assets. Default export: 16 frames, 4 columns; sheet dimensions are independent."""
        options, sheet = options or AnimationOptions(), sheet or SheetOptions()
        sheet.check_layout(options.frame_count)
        name, content = image_input(image_path, image_base64)
        files = {"reference": (name, content)}
        if last_image_path is not None or last_image_base64 is not None:
            if options.conditioning_mode == "reference" and "conditioning_mode" in options.model_fields_set:
                raise ValueError("A last image is an endpoint, not an identity reference; choose first_last conditioning.")
            settings = options.model_dump(exclude_unset=True)
            settings["conditioning_mode"] = "first_last"
            options = AnimationOptions.model_validate(settings)
            files["last_frame"] = image_input(last_image_path, last_image_base64)
        elif options.conditioning_mode == "first_last":
            raise ValueError("first_last requires last_image_path or last_image_base64.")
        return await client.request("POST", "/api/automation/animate",
                                    data={"action": action, "options": options.model_dump_json(), "sheet": sheet.model_dump_json()},
                                    files=files)

    @server.tool(annotations=mutate)
    async def render_sprite_loop(job_id: str, frame: int, action: str, seed: str = "-1", video_frames: int = 124) -> dict[str, Any]:
        """Render a seamless loop pinned to a pose already in the motion: H3 starts AND ends on frame `frame` (zero-based, as listed by get_sprite_workflow) of an existing calibrated clip, so the render comes back to it and the seam is closed by construction. Use a mid-stride frame of a first walk/run render (a render started from a standing pose would only walk between two stands). Same subject, name and profile settings as that clip. Then call cut_sprite_loop on the new job and export_game_animation. Returns task_id; poll get_sprite_task."""
        job = await client.request("GET", f"/api/game/jobs/{identifier(job_id, 12)}")
        frames = job["frames"]
        if not 0 <= frame < len(frames):
            raise ValueError(f"frame must be between 0 and {len(frames)-1}.")
        await client.ensure_backend()
        async with httpx.AsyncClient(base_url=client.base_url, timeout=60, trust_env=False) as http:
            response = await http.get(urlparse(frames[frame]["url"]).path)
            response.raise_for_status()
        previous = job["workflow"]
        workflow = Workflow.model_validate({"profile_id": previous["profile_id"], "controls": previous["controls"],
                                            "timing": {"playback": "loop"}})
        made = (job.get("source") or {}).get("processing_settings") or {}
        options = AnimationOptions(subject=made.get("subject") or "character", subject_name=made.get("subject_name") or "",
                                   conditioning_mode="first_frame", ending_behavior="loop",
                                   video_frames=video_frames, seed=seed, workflow=workflow)
        encoded = base64.b64encode(response.content).decode()
        return await animate_sprite(action=action, image_base64=encoded, options=options)

    if find_spec("app.packed_clip"):  # an optional export, for a game with its own importer
        from .packed_clip import add_tool
        add_tool(server, client, mutate)

    @server.tool(annotations=mutate)
    async def cut_sprite_loop(job_id: str, min_seconds: float = .3, max_seconds: float = 1.6) -> dict[str, Any]:
        """Cut one seamless cycle out of a looping render automatically and play only that: finds the repeat length (rejecting the half-cycle look-alike with the legs swapped) and the start whose wrap matches best, skipping an opening reframe. Window defaults suit walks and runs; use about 2-6 s for an idle. Hidden frames stay in the job. Then export_game_animation."""
        return await client.request("POST", f"/api/game/jobs/{identifier(job_id, 12)}/loop-cut",
                                    params={"min_seconds": min_seconds, "max_seconds": max_seconds})

    @server.tool(annotations=mutate)
    async def import_sprite_video(video_path: str, options: ImportOptions | None = None,
                                  sheet: SheetOptions | None = None) -> dict[str, Any]:
        """Extract and clean sprite frames from a local MP4/WebM/MOV/GIF (up to 256 MiB). Returns task_id; poll get_sprite_task for assets. Use this when an animation clip already exists."""
        path = Path(video_path).expanduser().resolve(strict=True)
        if not path.is_file() or path.stat().st_size > VIDEO_LIMIT:
            raise ValueError("Video must be a file of at most 256 MiB.")
        options, sheet = options or ImportOptions(), sheet or SheetOptions()
        sheet.check_layout(options.frame_count)
        with path.open("rb") as stream:
            return await client.request("POST", "/api/automation/import",
                                        data={"options": options.model_dump_json(), "sheet": sheet.model_dump_json()},
                                        files={"video": (path.name, stream)})

    @server.tool(annotations=read_only)
    async def get_sprite_task(task_id: str) -> dict[str, Any]:
        """Read queued/running/completed/failed/interrupted task state, live render activity, errors and final asset URLs. Poll every 5–10 seconds. A failed export may still include a recoverable job_id."""
        return await client.request("GET", f"/api/automation/tasks/{identifier(task_id, 16)}")

    @server.tool(annotations=mutate)
    async def finish_sprite_render(job_id: str, background_mode: Literal["chroma", "rembg", "none", "video_matte", "character_only"] | None = None,
                                   frame_count: int | None = None) -> dict[str, Any]:
        """Make the frames of a video that finished rendering when a later step failed, instead of rendering it again. job_id: the unfinished_job_id of a failed get_sprite_task, or an entry under "unfinished" in list_sprite_jobs. Unless given, background_mode and frame_count stay as first asked for; when background removal was what failed, choose another mode ("chroma" needs no model). The sheet layout given to animate_sprite is used again, except after the app was closed halfway: then call export_sprite_sheet for it. A failed transition opens as an animation of its own. Returns task_id; poll get_sprite_task."""
        options = {name: value for name, value in (("background_mode", background_mode), ("frame_count", frame_count)) if value is not None}
        return await client.request("POST", "/api/automation/operation", json={"kind": "finish", "job_id": identifier(job_id, 12), "arguments": options})

    @server.tool(annotations=read_only)
    async def get_sprite_job(job_id: str) -> dict[str, Any]:
        """Read a finished job's frames, curation, reproduction metadata and downloadable asset URLs."""
        return await client.request("GET", f"/api/jobs/{identifier(job_id, 12)}")

    @server.tool(annotations=read_only)
    async def list_sprite_jobs(limit: int = 20) -> dict[str, Any]:
        """List the most recently exported SpriteTake Studio jobs (limit 1–100), and under "unfinished" the finished videos that have no frames yet (see finish_sprite_render)."""
        return await client.request("GET", "/api/automation/jobs", params={"limit": limit})

    @server.tool(annotations=mutate)
    async def export_sprite_sheet(job_id: str, sheet: SheetOptions,
                                  frame_order: list[int] | None = None) -> dict[str, Any]:
        """Rebuild a job from immutable masters without rendering again. Set frame_width/frame_height for rectangular cells or sheet_width/sheet_height for an exact PNG canvas. If cells are omitted, they are derived by dividing the canvas by columns/rows; remainder pixels stay transparent. Sprites retain proportions and bottom-centre anchoring. Optional frame_order selects/reorders zero-based curation indices. Replaces this job's current exports; originals remain available."""
        return await client.request("POST", "/api/export", json={"job_id": identifier(job_id, 12),
                                    "frame_order": frame_order, **sheet.model_dump()})

    @server.tool(annotations=read_only)
    async def preview_sprite_sheet(job_id: str) -> MCPImage:
        """Return the exported PNG sheet as an image for visual inspection (preview fits 1536×1536). Use get_sprite_job for the full-resolution download."""
        await client.ensure_backend()
        async with httpx.AsyncClient(base_url=client.base_url, timeout=60, trust_env=False) as http:
            response = await http.get(f"/jobs/{identifier(job_id, 12)}/sprite_sheet.png")
            response.raise_for_status()
        with Image.open(io.BytesIO(response.content)) as image:
            image.thumbnail((1536, 1536), Image.Resampling.NEAREST)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
        return MCPImage(data=buffer.getvalue(), format="png")

    @server.tool(annotations=read_only)
    async def sprite_game_capabilities() -> dict[str, Any]:
        """Discover calibrated processing, packing, timing, camera and provider limits."""
        return await client.request("GET", "/api/game/capabilities")

    @server.tool(annotations=read_only)
    async def list_character_profiles() -> dict[str, Any]:
        """List saved character profiles (latest revisions). No character is built in; create one with save_character_profile."""
        return await client.request("GET", "/api/game/profiles")

    @server.tool(annotations=read_only)
    async def list_character_profile_templates() -> dict[str, Any]:
        """List character-free profile templates (hub sets, required transitions, tolerances) to start a new profile from; simple-object is for things that do not walk, such as a ship or a chest. Add character_id, profile_id and standing_height, then save."""
        return await client.request("GET", "/api/game/profile-templates")

    @server.tool(annotations=read_only)
    async def get_sprite_pose_graph(profile_id: str, package_roots: list[str] | None = None,
                                    template_id: str | None = None) -> dict[str, Any]:
        """Read a character's pose graph: hubs, clips (entry/exit hubs, exit windows, per-frame interrupt policy, speed contract) and the coverage report (missing edges, hubs that cannot be left or reached, left/right gait variants). package_roots adds existing external package folders (read-only). template_id adds a "controller" section: per state and gait change of that controller template, whether a clip exists and is validated."""
        params = {"package_root": package_roots or []} | ({"template": template_id} if template_id else {})
        return await client.request("GET", f"/api/game/profiles/{profile_id}/graph", params=params)

    @server.tool(annotations=mutate)
    async def export_character_bundle(profile_id: str, template_id: str, destination: str | None = None,
                                      bindings: dict[str, str] | None = None, allow_draft: bool = False) -> dict[str, Any]:
        """Write the engine-agnostic character bundle (sprite-studio-character/1): <destination>/<character>/<character>.sscharacter plus clips/<Clip>/clip.json and atlas pages, for every clip the controller template needs. Clips come from the character graph; explicit bindings {clip: job_id} override it. Refused with the blocking clips unless every clip is validated; allow_draft writes it marked as a draft. Default destination: SpriteTake Studio data/bundles. Import into Unity with the com.spritestudio.character package."""
        body = {"template_id": template_id, "destination": destination, "bindings": bindings or {}, "allow_draft": allow_draft}
        return await client.request("POST", f"/api/game/profiles/{profile_id}/bundle", json=body)

    @server.tool(annotations=read_only)
    async def list_controller_templates() -> dict[str, Any]:
        """List character-free controller templates (e.g. platformer_2d): the states, gait changes, parameters and events a game character controller needs. Use with apply_controller_template and get_sprite_pose_graph(template_id=...)."""
        return await client.request("GET", "/api/game/controller-templates")

    @server.tool(annotations=mutate)
    async def apply_controller_template(profile_id: str, template_id: str, save: bool = False,
                                        revision: int | None = None) -> dict[str, Any]:
        """Extend a character profile with a controller template's hubs and required edges (existing hubs and artwork are kept), and return the dependency-ordered build plan. save=false (default) only proposes; save=true writes a new profile revision when anything changed."""
        return await client.request("POST", f"/api/game/profiles/{profile_id}/apply-template",
                                    json={"template_id": template_id, "save": save, "revision": revision})

    @server.tool(annotations=read_only)
    async def list_sprite_graph_transitions(profile_id: str, clip: str, frame: int, package_roots: list[str] | None = None) -> dict[str, Any]:
        """List every legal transition from a zero-based frame of a clip, using only the graph manifest."""
        return await client.request("GET", f"/api/game/profiles/{profile_id}/graph/transitions",
                                    params={"clip": clip, "frame": frame, "package_root": package_roots or []})

    @server.tool(annotations=mutate)
    async def export_sprite_pose_graph(profile_id: str, package_roots: list[str] | None = None,
                                       destinations: list[str] | None = None) -> dict[str, Any]:
        """Write the character graph manifest (graph_<character>.json) beside the clip packages in each destination (default: profile delivery roots) and in SpriteTake Studio data. Returns paths and coverage."""
        return await client.request("POST", f"/api/game/profiles/{profile_id}/graph/export",
                                    json={"package_roots": package_roots or [], "destinations": destinations or []})

    @server.tool(annotations=mutate)
    async def save_character_profile(profile: CharacterProfile) -> dict[str, Any]:
        """Create an immutable profile revision. Jobs retain their own profile snapshots. quality_standard: "shippable" (default: speed checks allow at least 20%) or "strict" (speed_tolerance as set); save a revision to switch."""
        return await client.request("POST", "/api/game/profiles", json=profile.model_dump())

    @server.tool(annotations=read_only)
    async def get_sprite_workflow(job_id: str) -> dict[str, Any]:
        """Read calibration, source timing, annotations, phases, motion and latest game delivery."""
        return await client.request("GET", f"/api/game/jobs/{identifier(job_id, 12)}")

    @server.tool(annotations=mutate)
    async def configure_sprite_workflow(job_id: str, workflow: Workflow) -> dict[str, Any]:
        """Edit a calibrated job; changes invalidate prior reviews. Landmarks address render or logical pixel edges."""
        return await client.request("PUT", f"/api/game/jobs/{identifier(job_id, 12)}", json=workflow.model_dump())

    @server.tool(annotations=mutate)
    async def convert_sprite_job(job_id: str, workflow: Workflow, background_mode: str = "chroma") -> dict[str, Any]:
        """Explicitly create a calibrated copy using native source frames. Legacy jobs are preserved."""
        return await client.request("POST", f"/api/game/jobs/{identifier(job_id, 12)}/convert",
                                    json={"workflow": workflow.model_dump(), "background_mode": background_mode})

    @server.tool(annotations=mutate)
    async def export_game_animation(job_id: str, options: GameExport | None = None) -> dict[str, Any]:
        """Start an immutable game export task: atlas/sheet, animation.json, validation.json and exported preview. Strict delivery blocks failed/unchecked checks. Poll get_sprite_task."""
        return await client.request("POST", "/api/automation/operation", json={"kind": "game_export", "job_id": identifier(job_id, 12), "arguments": (options or GameExport()).model_dump()})

    @server.tool(annotations=mutate)
    async def review_sprite_validation(job_id: str, reviews: dict[str, Review]) -> dict[str, Any]:
        """Record manual checks/overrides with evidence and reasons for the exact current pixels and timeline."""
        return await client.request("POST", f"/api/game/jobs/{identifier(job_id, 12)}/reviews", json={k: v.model_dump() for k, v in reviews.items()})

    @server.tool(annotations=read_only)
    async def propose_sprite_landmarks(job_id: str) -> dict[str, Any]:
        """Return unconfirmed alpha-bounds proposals. Manual correction and confirmation are required."""
        return await client.request("GET", f"/api/game/jobs/{identifier(job_id, 12)}/proposals")

    @server.tool(annotations=mutate)
    async def build_sprite_guides(job_id: str) -> dict[str, Any]:
        """Build separate calibrated ground/ledge/pose guide layers without changing character pixels."""
        return await client.request("POST", f"/api/game/jobs/{identifier(job_id, 12)}/guides")

    @server.tool(annotations=mutate)
    async def generate_guided_sprite(image_path: str, video_path: str, options: dict[str, Any]) -> dict[str, Any]:
        """Animate image_path with the driving clip video_path as the chosen video model's motion reference (MiniMax H3 transfers action and cadence, not exact skeleton coordinates; clips up to 15 s), as a backend-owned task. options: action, seed, seamless_loop, frame_count, columns, cell_size, fps, background_mode, threshold, feather, position_lock, enhance_prompt, downscale_mode, subject (character, creature, vehicle, object, effect), subject_name, room, plus optional workflow. Poll get_sprite_task."""
        return await client.request("POST", "/api/automation/operation", json={"kind": "guided", "image_path": image_path, "video_path": video_path, "arguments": options})

    @server.tool(annotations=mutate)
    async def select_sprite_frames(job_id: str, keep: list[int] | None = None, drop: list[int] | None = None) -> dict[str, Any]:
        """Pick which timeline frames a clip plays, by zero-based position in its curation (get_sprite_job lists it in order). keep: enable exactly these and hide the rest; drop: hide these and leave the rest as they are. Hidden frames stay in the job and can be re-enabled. Use it to cut a bad stretch or trim an action to its useful part instead of rendering again; fill any gap with generate_sprite_inbetweens, then export_game_animation."""
        if (keep is None) == (drop is None):
            raise ValueError("Give either keep or drop.")
        job = await client.request("GET", f"/api/jobs/{identifier(job_id, 12)}")
        frames = job["curation"]
        chosen = set(keep if keep is not None else drop)
        if not chosen <= set(range(len(frames))):
            raise ValueError(f"Frame positions must be between 0 and {len(frames)-1}.")
        for n, frame in enumerate(frames):
            frame["enabled"] = (n in chosen) if keep is not None else (frame.get("enabled", True) and n not in chosen)
        payload = [{k: frame.get(k) for k in ("item_id", "source_id", "frame_id", "enabled")} for frame in frames]
        return await client.request("PUT", f"/api/jobs/{identifier(job_id, 12)}/curation", json={"frames": payload})

    @server.tool(annotations=mutate)
    async def generate_sprite_inbetweens(job_id: str, options: dict[str, Any]) -> dict[str, Any]:
        """Re-render new frames between two adjacent timeline frames first_item_id/last_item_id, keeping both (worded for the subject the job was made with): use it to smooth a jump between frames or fill a gap left by select_sprite_frames. options: frame_count (1–7), prompt, seed, video_frames (124 or 192). H3 keeps the endpoint artwork and renders on the job's own canvas (square, tall or wide) at its scale. Poll get_sprite_task."""
        return await client.request("POST", "/api/automation/operation", json={"kind": "inbetween", "job_id": identifier(job_id, 12), "arguments": options})

    @server.tool(annotations=mutate)
    async def generate_sprite_transition(options: dict[str, Any]) -> dict[str, Any]:
        """Create a cross-clip transition (its subject is the first clip's) with first/last {job_id,source_id} or {profile_id,hub_name,profile_revision}. MiniMax H3 renders it: options.video_frames is 124 (default) or 192, endpoints must fit 768-square without scale changes. options.guide: "auto" (default: "anchored" when both endpoints are looping clips, otherwise "none"), "none" (endpoint artworks as first/last frames), "anchored" (pins anchor_head frames of the outgoing loop leading into its hand-over at the start and anchor_tail frames of the incoming loop from its hand-over at the end, each 5/22/39/56; unset, the calmer loop gets 56 and the other 39; H3 renders only the bridge, kept whole at the loops' pace; anchor_model "i2v" default or "reference"; keep video_frames 124, longer bridges lose the backdrop), or "loops" (a motion guide cut from both loops). options.action=true for anything more than a change of gait (hop, jump, landing, mantle, drop): H3 renders it freely between the endpoint artworks on a tall 768x1344 canvas at the character's own scale (options.canvas "square", "tall" or "wide" 1344x768 to choose), the prompt describes the action rather than an in-place gait, and every rendered frame is kept. Then trim with select_sprite_frames and smooth any cut with generate_sprite_inbetweens rather than rendering again. background_hex (e.g. "#00ff00") names the generation background in the prompt and keys it out; left out it is neutral grey, or the first clip's own bright backdrop for an effect or a clip that vanishes. duration_seconds explicitly retimes output separately from native source duration. exact_anchor preserves original endpoint artwork. Poll get_sprite_task; inspect adjacent motion before validated delivery."""
        return await client.request("POST", "/api/automation/operation", json={"kind": "cross_clip", "arguments": options})

    @server.tool(annotations=mutate)
    async def auto_mark_sprite_contacts(job_id: str, confidence: float = .6) -> dict[str, Any]:
        """For two-legged figures: automatically mark planted foot contacts on a calibrated job (for example a gait loop) by tracking ground contacts, then re-export it inside SpriteTake Studio. Hand-placed marks are kept. Marks at or above `confidence` count toward validation and are labelled automatic."""
        return await client.request("POST", f"/api/game/jobs/{identifier(job_id, 12)}/auto-contacts", params={"confidence": confidence})

    @server.tool(annotations=mutate)
    async def rekey_sprite_job(job_id: str, threshold: float = 24, feather: float = 18,
                               mode: Literal["chroma", "video_matte", "character_only"] = "chroma") -> dict[str, Any]:
        """Re-cut a job's frames from its retained raw renders with the current keyer, in place and by the rules of the subject it was made with (effects stay see-through and take only "chroma"): pale or shaded parts of the subject that sit close to the backdrop colour stay solid instead of turning see-through. Native frames use threshold/feather; generated frames get an automatic threshold. Frame and hub IDs do not change; the previous frames are kept under superseded_masters. Use it on clips keyed before the keyer fix, before using them as hubs or pinned transition clips, then export again.

        mode "video_matte" re-mattes the native frames over the whole source clip with MatAnyone 2 (steadier edges, pale cloth kept, everything that moves with the subject kept); "character_only" also tracks the subject with SAM3.1 and cuts away scenery it touches, keeping the profile's matte_props. Both use the GPU through ComfyUI."""
        return await client.request("POST", f"/api/game/jobs/{identifier(job_id, 12)}/rekey",
                                    json={"threshold": threshold, "feather": feather, "mode": mode})

    @server.tool(annotations=mutate)
    async def compare_sprite_join(job_id: str, other_job_id: str, first_item_id: str, last_item_id: str) -> dict[str, Any]:
        """Preview anchor-aligned endpoints and report scale/facing/pixel differences; adjacent motion still requires review."""
        return await client.request("POST", f"/api/game/jobs/{identifier(job_id, 12)}/join", json={"other_job_id": identifier(other_job_id, 12), "first_item_id": first_item_id, "last_item_id": last_item_id})

    @server.tool(annotations=mutate)
    async def cleanup_sprite_frame(job_id: str, item_id: str, polygons: list[list[dict[str, float]]], action: str = "erase") -> dict[str, Any]:
        """Erase or restore explicit render-space polygon masks in a new immutable source; inspect overlapping contact pixels. Each point contains x,y."""
        return await client.request("POST", f"/api/game/jobs/{identifier(job_id, 12)}/cleanup", json={"item_id": item_id, "polygons": polygons, "action": action})

    return server


def main():
    parser = argparse.ArgumentParser(description="SpriteTake Studio MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--port", type=int, default=7866, help="Loopback MCP HTTP port")
    parser.add_argument("--backend-url", default=local_server.address(local_server.PREFERRED_PORT),
                        help="Only for a backend you started yourself on another port")
    parser.add_argument("--no-autostart", action="store_true")
    args = parser.parse_args()
    server = create_server(SpriteStudioClient(args.backend_url, not args.no_autostart))
    if args.transport == "stdio":
        server.run()
    else:
        server.run(transport="streamable-http", host="127.0.0.1", port=args.port,
                   max_request_body_size=48 * 1024 * 1024)


if __name__ == "__main__":
    main()
