# SpriteTake Studio MCP

The MCP server exposes SpriteTake Studio's local MiniMax H3 animation pipeline to an LLM. It accepts a concept image, starts an asynchronous render, and returns transparent frames, a sprite sheet, animated WebP and JSON metadata. You can also import an existing clip or rebuild a sheet from saved masters without generating again.

## Connect a local MCP host

Use a Python 3.11 to 3.14 environment with `requirements-mcp.txt` installed:

```powershell
py -3.13 -m venv .venv-mcp
.\.venv-mcp\Scripts\python.exe -m pip install -r requirements-mcp.txt
```

Copy the configuration in `config/mcp-client.example.json` into your MCP host and adjust the absolute paths if needed:

```json
{
  "mcpServers": {
    "sprite-studio": {
      "command": "C:\\path\\to\\SpriteStudio\\.venv-mcp\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\SpriteStudio\\tools\\sprite_studio_mcp.py"]
    }
  }
}
```

The host starts the MCP over stdio. No working directory is required. Backend logs go to `data/mcp-backend.log`, keeping stdout reserved for the protocol. The adapter uses the official [MCP Python SDK](https://py.sdk.modelcontextprotocol.io/) v2.

For a local HTTP host, double-click **Start SpriteTake Studio MCP.cmd**, or run:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-mcp.ps1 -Transport streamable-http
```

Connect to `http://127.0.0.1:7866/mcp`. HTTP binds only to loopback. A cloud LLM host cannot reach this local URL without a separate hosting/authentication setup. No public hosting is configured here.

The first tool call reuses the running SpriteTake Studio, or starts it without opening a browser. SpriteTake Studio normally runs at `http://127.0.0.1:7865`. When another program uses that port it takes the first free one from 7867 to 7874, and the MCP server finds it there. `--no-autostart` requires the app to be running; `--backend-url http://127.0.0.1:PORT` selects a local backend you started yourself on another port. To close an automatically started backend, open its address (`data/mcp-backend.log` shows it) and use **Close App**. Backend-owned tasks continue after an MCP disconnect, and results remain on disk. Restarting the backend interrupts unfinished tasks and reports them as `interrupted`; it does not automatically rerun a GPU render.

## Tools

The calibrated workflow is documented in [Game workflow](game-workflow.md).
Pass `options.workflow` to `animate_sprite` or `import_sprite_video` for a
calibrated job. Imported masters now preserve native detail by default; the sheet
still follows explicit export settings.

Additional tools expose capabilities, versioned character profiles, workflow
editing, explicit legacy conversion, game export, validation reviews, unconfirmed
landmark proposals, separate guide construction, manual cleanup, guided generation,
in-betweens and cross-clip transitions. The exact contracts
are discoverable from tool schemas. Generation and game export return backend-owned
task IDs; poll `get_sprite_task` for completion and persisted errors. Existing
tools and legacy sheet formats remain available.

| Tool | Purpose |
| --- | --- |
| `sprite_studio_status` | Model readiness, render lengths, export limits |
| `list_sprite_presets` | Motion prompt presets for each kind of sprite, with recommendations |
| `animate_sprite` | Concept image + motion → asynchronous task |
| `import_sprite_video` | Existing clip → asynchronous extraction task |
| `get_sprite_task` | Task status, activity, error or completed assets |
| `finish_sprite_render` | Make the frames of a finished video when a later step failed, without rendering again |
| `get_sprite_job` | Full saved job, manifest and reproduction settings |
| `list_sprite_jobs` | Recently exported jobs, and finished videos that have no frames yet |
| `export_sprite_sheet` | Resize/reorder/rebuild a saved job |
| `preview_sprite_sheet` | Image content for visual inspection |

Submit a concept image using exactly one of `image_path` (local to the MCP machine) or `image_base64` (raw base64 or a data URL). PNG, JPEG and WebP are supported, up to 32 MiB. Imported MP4/WebM/MOV/GIF clips can be up to 256 MiB.

Any sprite can be animated. `options.subject` says what the image shows:
`character` (the default), `creature`, `vehicle`, `object` or `effect`.
`options.subject_name` is the word the prompt uses for it. `options.room`
(`auto`, `little`, `some`, `lots`) is the empty space around it (not used with
a last image or a calibrated workflow, which place the picture themselves), and
`ending_behavior: "vanish"` ends on an empty background. Leave out
`background_hex` and `position_lock` to get what suits the subject: effects and
vanishing endings render on a bright backdrop the image does not contain, and
only characters and creatures are locked to one spot. `video_matte` and
`character_only` are refused for effects and vanishing endings. Use
`conditioning_mode: "first_frame"` for anything that bursts or vanishes, and
`"reference"` for a flame or glow that loops.

```json
{
  "action": "The grenade explodes: a white flash swallows it, a fireball bursts outward, the fire rolls into dark smoke, and the smoke clears, leaving only the plain backdrop.",
  "image_path": "C:/Art/grenade.png",
  "options": {
    "subject": "effect",
    "subject_name": "grenade",
    "ending_behavior": "vanish",
    "conditioning_mode": "first_frame"
  }
}
```

`animate_sprite` accepts a separate ending image through `last_image_path` or
`last_image_base64`. Supplying that image selects `first_last` conditioning and
defaults to a hold ending. Explicit loop/return, identity-reference
conditioning and Qwen rewriting are rejected for two endpoints. Both images use
one preparation transform and must share source scale and canvas coordinates, or
a measured calibrated reference transform. Originals and prepared images remain
with the job. `/api/status` reports `first_last` model readiness.

```json
{
  "action": "Crouch smoothly and hold the supplied crouching pose",
  "image_path": "C:/Art/character/stand.png",
  "last_image_path": "C:/Art/character/crouch.png",
  "options": {
    "conditioning_mode": "first_last",
    "video_frames": 124,
    "ending_behavior": "hold"
  }
}
```

The direct multipart API uses `reference` and `last_frame` on `/api/generate`,
with `conditioning_mode=first_last`, `video_frames=124` or `192`,
`ending_behavior=hold`, and
`first_frame_prep=normalize`. The automation route accepts the same two uploads
plus JSON `options`; it defaults first/last jobs to hold and persists the task.

`generate_sprite_inbetweens` and `generate_sprite_transition` render through
MiniMax H3 and accept `options.video_frames: 124` or `192`.
H3 generates 5.17 or 8 seconds at 24 FPS; transition `duration_seconds` explicitly
retimes selected frames separately from native source duration. Original endpoint
artwork is preserved by default. Calibrated endpoints must fit 768×768 without
scaling.

Example `animate_sprite` arguments:

```json
{
  "action": "The character walks in place, facing right, with a seamless loop",
  "image_path": "C:\\concepts\\knight.png",
  "options": {
    "video_frames": 124,
    "frame_count": 16,
    "seed": "123",
    "ending_behavior": "loop",
    "prepared_orientation": "preserve"
  },
  "sheet": {
    "columns": 4,
    "frame_width": 64,
    "frame_height": 96,
    "fps": 12,
    "downscale_mode": "nearest"
  }
}
```

The result contains `task_id`. Call `get_sprite_task` every 5–10 seconds until `status` is `completed`, `failed` or `interrupted`. A completed task includes `job_id` and URLs for its sheet, WebP, frames and manifest. A failure during final export can include a recoverable `job_id`; use `export_sprite_sheet` to retry the export. Use `get_sprite_job` for model settings, resolved seed and final prompt. Local URLs can be downloaded by a client on this machine; the files are also in `data/jobs/<job_id>/`.

Animations render with the video model chosen in SpriteTake Studio, at that model's own size, so `options` has no model or quality field. `sprite_studio_status` names it (`active_model`) and lists the others (`available_models`). `options.video_frames` defaults to 124 source video frames on MiniMax H3; explicitly choose 192 for a longer render. Other models use the length they offer that is nearest. In-betweens, transitions and pose-controlled motion always run on MiniMax H3. Source video length and exported `frame_count` are independent. Generating a new animation still requires the configured local models and ComfyUI installation; this MCP does not install models.

## Exact dimensions

`frame_width` and `frame_height` set the size of each exported frame. They support independent integer dimensions from 1 to 16383 pixels. The sprite keeps its aspect ratio and bottom-centre anchor, with transparent padding. `nearest` is useful for pixel art; `smooth` and `crisp` provide filtered resampling.

`sheet_width` and `sheet_height` set the exact PNG canvas size. If frame dimensions are omitted, the cells are derived by integer division of the sheet width by columns and sheet height by the required rows. For example, five frames in three columns on a 101×83 canvas yield 33×41 cells. The remaining two rightmost columns of pixels and bottom row are transparent. If explicit cells do not fit, the tool returns an error rather than cropping or changing the dimensions.

Example `export_sprite_sheet` arguments:

```json
{
  "job_id": "012345abcdef",
  "sheet": {"columns": 8, "sheet_width": 2048, "sheet_height": 512},
  "frame_order": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
}
```

`frame_order` contains zero-based indices into the job's current curation list. Omitting it retains the enabled sequence. Rebuilding replaces the current export files, while immutable master frames remain intact. The manifest includes exact frame dimensions, sheet dimensions, per-frame rectangles, source order and timing.

The sheet and the combined animation frames must each stay within 64 million pixels. These checks bound memory use; animated WebP limits individual frame dimensions to 16383. Columns support 1–256 and extraction supports 2–64 frames. Arbitrary dimensions within these limits are supported, including non-square and non-power-of-two sizes; upscaling does not add source detail.

The app and MCP share the same backend and GPU lock. Automation submissions are serialized and report a busy error while another task/render runs. Saved tasks live under `data/automation/<task_id>/task.json`; successful and failed tasks retain their status, and staged uploads are removed after processing.

Cross-clip transition options also accept `endpoint_padding` (16 to 128 pixels, default 16) to preserve movement clearance without scaling the character. A transition keeps up to 62 interior samples. Curate the action samples before final export; its native duration is independent of the requested output duration. Named endpoints retain their hub names, neighbouring loops are linked automatically, and source-loop graph occurrence IDs are cleared from the new timeline.


Cross-clip generation also accepts `background_hex`, `background_threshold` and `background_feather`. The endpoint composite uses that colour without scaling; prompts should name the same flat background. Left out, the background is neutral grey, or the first clip's own bright backdrop for an effect or a clip that vanishes. These settings are recorded in generation provenance.

`auto_mark_sprite_contacts` tracks planted contacts on any job. See
[the game workflow](game-workflow.md#measured-checks).
