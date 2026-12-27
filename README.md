![SpriteTake Studio: turn a picture or a video into game-ready sprites](docs/images/banner.png)

# SpriteTake Studio

SpriteTake Studio turns a picture or a video into game-ready sprites: transparent frames, a sprite sheet and an animated preview. It works for characters, animals, vehicles, objects and effects such as explosions.

1. Make a video from your picture with a video model on your own computer, or import a video you already have.
2. Pick the frames you want. The background is removed and the subject kept steady.
3. Export the sprites, or a finished character for Unity.

File formats, settings and tool names use the short name `sprite-studio`.

## Set up

SpriteTake Studio is the workspace. It includes no AI models: it runs the video models you choose in your own [ComfyUI](https://www.comfy.org/download).

### Install with your AI assistant (recommended)

Paste this into an assistant that can run commands on your computer, such as Claude Code or Codex:

```text
Check this repo and install it for me: https://github.com/bjornleroux/SpriteTake-Studio
```

AI assistants: follow [AGENTS.md](AGENTS.md). It has the install steps, what to ask first, and what to leave to the user, such as choosing models.

### Install it yourself

1. Install ComfyUI and check that it opens.
2. Download SpriteTake Studio: on [its GitHub page](https://github.com/bjornleroux/SpriteTake-Studio), choose **Code > Download ZIP** and extract the ZIP to a folder of your choice. Or, with Git: `git clone https://github.com/bjornleroux/SpriteTake-Studio.git`.
3. Install Python 3.11 to 3.14 ([python.org](https://www.python.org/downloads/)). Then install SpriteTake Studio's own Python packages: open PowerShell in the SpriteTake Studio folder (the one with this README in it) and run:

   ```powershell
   py -3.13 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements-desktop.txt
   ```

   With another version, put its number in place of 3.13.

   On a Mac, use `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt`, start it with `.venv/bin/python -m app.main` and open the address it prints (normally `http://127.0.0.1:7865`).
4. Double-click `Start SpriteTake Studio.cmd`. If Windows warns that it comes from the internet or an unknown publisher, that is because the file is not signed; choose to run it.

### Choose ComfyUI and a model

The **Models** screen opens by itself the first time:

- **ComfyUI**: choose the folder it found, or browse to it. **Test ComfyUI** starts it and checks that it can run the chosen model.
- **Models**: say what you want to do, and pick one of the models listed for it. Each one shows its maker, features, file size and licence, and for some models the suggested graphics memory or a choice of versions. Models whose files you already have are listed first.

Downloads go into a models folder you choose. SpriteTake Studio skips files you already have, never overwrites or deletes a model file, continues a download that was interrupted, and checks each finished file against its published checksum.

**Licences are between you and each model's author.** SpriteTake Studio shows what it knows about them, but which model you use, and whether its licence covers your country and your purpose, is your responsibility. MiniMax H3's free licence, for example, does not cover the US, UK, EU or South Korea.

### Three ways to start it

These files are for Windows; on a Mac, use the command in step 3 of **Install it yourself**. Each is in the SpriteTake Studio folder. Double-click the one you need:

| File | What it does | Use it for | How to stop |
| --- | --- | --- | --- |
| `Start SpriteTake Studio.cmd` | Opens SpriteTake Studio in its own window | Everyday use | Close the window, or **Close App** |
| `Start SpriteTake Studio Browser.cmd` | Opens the same app in your web browser, next to a window with its messages | When the normal window does not open, or to see error messages | **Close App**. Closing only the browser tab leaves it running |
| `Start SpriteTake Studio MCP.cmd` | Lets an AI assistant on this computer make sprites for you, at `http://127.0.0.1:7866/mcp` | Assistants that connect to a web address. Many start the connection themselves and don't need this file: see [MCP setup](docs/mcp.md) | Close its window. If SpriteTake Studio is still running, open it and use **Close App** |

The first two are the same app with the same sprites and settings, and only one copy runs at a time. The third needs one more install first: `.venv\Scripts\python -m pip install -r requirements-mcp.txt`.

### Model packs

A pack describes one model: its files, its licences and what it can do. SpriteTake Studio offers only the features the chosen pack supports. These packs are included (`packs/`); switch between them on the **Models** screen, or with **Video model** in the inspector:

| Pack | Starts from an image | First and last frame | Follows a motion clip | Download |
| --- | --- | --- | --- | --- |
| MiniMax H3 | Yes, also as a reference | Yes | Yes | about 44 GB for one feature, 72 GB for all |
| FastH3 | Yes, also as a reference | Yes | Yes | about 41 GB for one feature, 63 GB for all |
| Wan 2.2 14B | Yes | Yes | | 38 GB |
| LTX 2.3 | Yes | Yes | | 39 GB |
| LTX 2.5 | Yes | Yes | | 39 GB, and a free Hugging Face account |
| SCAIL-2 | | | Yes | 29 GB |
| Wan Animate 2 | | | Yes | 25 GB |
| Qwen Image Edit 2511 | Turns the character or object to face a chosen direction before animating | | | 31 GB |

Some packs share files, so a second one is often a smaller download.

**Smaller versions.** Some models come in more than one version: the same model, compressed further into smaller files. Pick one under **Version** on the model's card. SpriteTake Studio suggests one for your graphics card, and shows the smallest card each version works on. A smaller version is a smaller download and leaves less to load for every render, but its pictures can differ more from the original model's. Your choice is used for downloads and for every render, and you can switch back at any time.

ComfyUI keeps the part of a model that does not fit on the graphics card in the computer's memory, or reads it from the disk. On a small card, a fast SSD for the model files therefore saves the most time. On cards of 24 GB and more, SpriteTake Studio asks ComfyUI to keep 2 GB free, so that renders do not slow down on a full card.

To use a model that is not listed, build an image-to-video workflow in ComfyUI that ends in **Save Video**, check that it works there, export it with **Workflow → Export (API)**, and drop the file on **Add your own model**. Your packs are stored in `data/packs/`. In-betweens, transitions and Kimodo motions need MiniMax H3's files whichever pack is chosen.

ComfyUI has to be on the same computer.

## Working modes

### Prompt animation

Say what you are animating (a character, an animal or creature, a vehicle or machine, an object, or an effect or explosion), drop or browse to its image, and choose one of the built-in motion presets for it (57 in all, or save your own). Presets remain editable and carry timing recommendations. See [Any kind of sprite](#any-kind-of-sprite). SpriteTake Studio starts its own private, headless copy of your ComfyUI on `127.0.0.1:8191`; ComfyUI's window does not need to be open, and no cloud API is called.

The generated clip is automatically passed into the same extraction and cleanup pipeline below. A 124-frame clip is a good starting point; export 12 or 16 sprite frames from it.

MiniMax H3 renders at 768×768 and offers 124-frame (about 5.17 seconds) and 192-frame (8 seconds) clips. Identity/style reference is the default because it permits freer motion. First frame and first/last-frame modes need their own model files; the Models screen shows which are missing.

For two different endpoints, select **First + last frames** and supply both starting
and ending images. They share one preparation transform, so use matching source
scale and canvas coordinates. This mode holds the supplied ending and retains both
original images. First-frame mode still supports returning to the starting image.
MCP accepts `last_image_path` or `last_image_base64`; see [MCP usage](docs/mcp.md).
Calibrated cross-clip transitions and in-betweens render through H3 too.

**Seed** is either random each time or the same every time; through MCP, `-1` means random. The resolved value and exact final model prompt are retained for reproduction. The fixed bottom Generation Console shows each application stage plus the live Comfy backend log when opened. Its amber badge reports unread warnings or errors, and its Cancel button stops only SpriteTake Studio's private backend.

### Any kind of sprite

**What are you animating?** decides the wording sent to the model, the presets, and how the frames are cut out:

| Kind | Examples | What is different |
| --- | --- | --- |
| Character | knight, robot | Kept as one connected body on a fixed ground line |
| Animal or creature | dog, bat, slime | The same, with its own walks, flights and attacks |
| Vehicle or machine | space ship, tank | May fly or bob; loose pieces such as a flame or wreckage are kept |
| Object | coin, chest, crate | May spin, open or break apart |
| Effect or explosion | grenade, flame, smoke | Starts small with room to grow, stays see-through, and may disappear |

Give it a **name** for one thing ("space ship", "grenade") and the prompt uses that word. For an explosion the picture shows what blows up; for a flame or smoke it shows the effect itself. **Perform once and disappear** ends on an empty background and starts from exactly your picture (Image use: First frame). A flame or a glow that keeps going uses the picture as a reference instead, so that it does not stop at the same picture once a cycle.

Effects, and anything that disappears, render on a bright backdrop that your picture does not contain (magenta, or green for something pink or purple), so that smoke, fire and glow can be cut out see-through. Video matte and Subject only follow one solid outline, so they are switched off for these.

The calibrated game workflow, Kimodo and the controller templates are made for characters. Any other sprite exports as a sheet with its animation settings; it can also have a [profile](docs/game-workflow.md) for a fixed size and place.

### Import a video

The import and cleanup pipeline supports:

- Importing MP4, WebM, MOV and GIF animation clips.
- Uniformly extracting 2–64 frames, including both endpoints.
- Solid-background removal with automatic corner-colour detection.
- Optional `rembg` background removal.
- Optional clip-level background removal (`app/video_matte.py`, GPU through the private ComfyUI): **Video matte** carries the first frame's chroma cut through the whole clip with MatAnyone 2, for steady edges and pale cloth that chroma loses; **Subject only** also tracks it with SAM3.1 and cuts away scenery it touches, keeping the props listed in the profile's `matte_props`. Install MatAnyone 2 once: choose ComfyUI on the Models screen, close ComfyUI, then run `powershell -ExecutionPolicy Bypass -File .\setup-matting.ps1` in this folder. It needs [Git](https://git-scm.com/downloads), downloads about 550 MB, and adds the Python packages it needs (`hydra-core`, `imageio`, `opencv-python`, `timm`) to ComfyUI's own Python where they are missing. **MatAnyone 2 is for non-commercial use only** (S-Lab License 1.0): ask its authors before you use it for a game you sell. The script also installs CorridorKey, for cleaner colour on green backdrops; its licence allows images for a commercial project, but not repackaging it, selling it or offering it as a paid service. Subject only also needs `sam3.1_multiplex_fp16.safetensors` (1.7 GB, from [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1)) in ComfyUI's `models/checkpoints`; the SCAIL-2 pack includes it. Existing jobs can be re-cut with the rekey tool's `mode`. On a green backdrop (the generation form's **Backdrop**: Green screen) both modes also take their colour from CorridorKey, installed by the same script, which despills properly and keeps green-painted details opaque; the alpha stays the clip matte's.
- Edge decontamination to reduce green/grey halos.
- Bottom-centre subject anchoring without variable-sized batch crops.
- A visual frame timeline with per-frame visibility checkboxes, Ctrl/Shift multi-selection, group dragging, protected immutable originals and keyboard controls.
- A split selected-frame/live-loop viewer with live frame-number badges, playback transport, scrubbing and a persistent divider.
- Session Undo/Redo for visibility, ordering, duplication, removal, reset and generated in-between insertion.
- Immediate browser-side loop preview and serialized per-job curation persistence.
- Transparent PNG frames, PNG sprite sheet, animated WebP and JSON metadata.

### Guided animation

Guided Animation accepts an image and a local driving clip, for models that can follow one. MiniMax H3 uses the picture for identity/style and the clip for generative transfer of action, cadence and broad pose progression; it is explicitly not frame-accurate skeletal control. The output enters the same non-destructive curation, stabilization and high-resolution export pipeline.

With **Motion source: Kimodo** (characters only), no clip is needed: you describe the motion instead ("A person does a forward roll on the ground and stands back up."). Kimodo-SOMA-RP generates it, up to 10 seconds; the motion service rescales it to the character's proportions and draws it as an OpenPose keypoint video on the CPU, and MiniMax H3 follows that video frame for frame through the Fun ControlNet-Union. The prompt's timeline is written from the motion. Kimodo's model is under the NVIDIA Open Model License (commercial use allowed). It needs a Kimodo checkout with its own `.venv` (`SPRITE_STUDIO_KIMODO`; by default a `Kimodo` folder next to this one), a MotionBricks checkout for the motion service's environment (`SPRITE_STUDIO_MOTIONBRICKS`; by default a `MotionBricks` folder next to this one), `uv` on PATH, and `minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors` in the private ComfyUI's `models/model_patches`. Its text encoder runs on the CPU by default (`SPRITE_STUDIO_KIMODO_TEXT_DEVICE`), so the motion stage needs under 3 GB of VRAM. Setup: [docs/kimodo.md](docs/kimodo.md).

Start with a fixed-camera clip containing one unobstructed performer whose feet remain visible. Position lock, prompt enhancement and seamless-loop terminal handling can each be disabled in the form.

H3 driving clips are resampled locally to 24 FPS and letterboxed to 768×768 without cropping. Clips below 5.17 seconds loop only for seamless-loop output; one-shot output holds the final driving pose. Longer clips are rounded to H3's 17n+5 grid and clips over 15.08 seconds are rejected.

### Game workflow

The **Game workflow** button is for characters that need exact, repeatable results: shared character profiles, native rectangular masters, lossless packed atlases, explicit timing, manual landmarks, events and phases, guides, camera and root motion, and validated delivery. Older jobs can be converted without changing their originals. See [the workflow and consumer contract](docs/game-workflow.md).

## Run

Double-click `Start SpriteTake Studio.cmd`. It starts the FastAPI backend on `127.0.0.1:7865` and opens the docked workspace in a native WebView2 window. If another program uses that port, it takes the first free one from 7867 to 7874 instead; the launcher log says which. A second launch activates the existing SpriteTake Studio window instead of starting another server.

The desktop workspace is divided into three persistent stages:

- **Setup & Render** keeps media inputs, prompts and the render inspector above the fold.
- **Curation Timeline** provides the large loop viewer, selection tools and a horizontal frame timeline.
- **Export** consolidates preview, sizing, rebuilding and downloads.

The resizable Generation Console is a real bottom dock and reduces the working area when opened. Window geometry, the active stage, splitter positions and console height are restored on the next launch.

Use **Close App** in the top-right corner, or the native window close button, when finished. Either route asks before cancelling active work, unloads Comfy's models, stops SpriteTake Studio's private backend and Uvicorn, and then closes the application.

`Start SpriteTake Studio Browser.cmd` retains the browser-hosted version for diagnostics and development. Closing only the browser tab in that mode leaves the local server running; use **Close App** to stop it cleanly.

The launcher uses `.venv` in this folder. Without one it uses the Python of the ComfyUI chosen on the Models screen, if that has the packages in `requirements-desktop.txt`. Native window state and launcher logs live in `%LOCALAPPDATA%\SpriteStudio`; settings, the private ComfyUI's database and generated assets stay under this folder's `data/`.

## MCP access

LLMs can submit a concept image and motion prompt, poll a background task, preview the sheet, and export rectangular frames or an exact PNG canvas. Both stdio and local Streamable HTTP are available. See [MCP setup and tool examples](docs/mcp.md) and `config/mcp-client.example.json`. To use it, first run `.venv\Scripts\python -m pip install -r requirements-mcp.txt` in this folder. Then double-click `Start SpriteTake Studio MCP.cmd` to serve the local HTTP endpoint at `http://127.0.0.1:7866/mcp`.

## Unity

`engines/unity/com.spritestudio.character` is a package for Unity 6 that imports a finished character: sprites, animation clips and an Animator controller. In Unity, open **Window > Package Manager**, choose **+ > Install package from disk...** and pick the `package.json` in that folder. Export the character with the MCP tool `export_character_bundle`, then import it with **Tools > SpriteTake Studio > Import Character Bundle...**. The package's Platformer 2D sample shows a playable setup.

## Project data

A finished video is kept when a later step fails, for example background removal, or when the app closes before the frames are made. Setup & Render then shows a notice at the top. Open it to make the frames, with other background removal if you like, without rendering again.

Each run is stored under `data/jobs/<job-id>/`. `master_frames/` is the immutable extracted set; `curation.json` stores display order and hidden status; `frames/`, the animation, sheet and manifest are rebuildable exports. The most recent job reopens after a browser refresh. Custom prompt presets are stored locally in `data/custom_prompt_presets.json`. This data is ignored by Git.

## Credits

SpriteTake Studio is built on the work of these projects. Thank you to everyone behind them. Only sprite-gen's wording and method and the Inter typeface are part of this repository; you install or download the rest yourself, each under its own licence.

### Tools and code

| Project | By | What it does here | Licence |
| --- | --- | --- | --- |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | Comfy Org | Runs every model. The built-in packs need no add-ons, only SpriteTake Studio's own nodes in `comfy_nodes/` | GPL 3.0 |
| [sprite-gen](https://github.com/aldegad/sprite-gen) | Alex Kim | The in-place walking prompt and the way loops are cut follow it | Apache 2.0 |
| [Inter](https://github.com/rsms/inter) | Rasmus Andersson | The typeface of the interface, in `static/fonts/` | [SIL Open Font License 1.1](static/fonts/inter-OFL.txt) |
| [OpenCV](https://opencv.org/), with [FFmpeg](https://ffmpeg.org/) | Their contributors | Reads and writes videos, and works on the frames | Apache 2.0; LGPL 2.1 |
| [Pillow](https://python-pillow.github.io/) and [NumPy](https://numpy.org/) | Their contributors | Make the transparent frames and sprite sheets | MIT-CMU; BSD |
| [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://uvicorn.dev/) and [HTTPX](https://www.python-httpx.org/) | Sebastián Ramírez; Encode | The local server behind the interface | MIT; BSD |
| [pywebview](https://pywebview.flowrl.com/) | Roman Sirokov | The app window on Windows | BSD |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | Model Context Protocol | Lets AI assistants use SpriteTake Studio | MIT |

It also uses [ONNX Runtime](https://onnxruntime.ai/) (Microsoft, MIT), [PyYAML](https://pyyaml.org/) (MIT) and [python-multipart](https://github.com/Kludex/python-multipart) (Apache 2.0).

### Background removal (optional)

| Project | By | What it does here | Licence |
| --- | --- | --- | --- |
| [rembg](https://github.com/danielgatis/rembg), with [U²-Net](https://github.com/xuebinqin/U-2-Net) | Daniel Gatis; Xuebin Qin and others | Removes difficult backgrounds, frame by frame | MIT; Apache 2.0 |
| [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) | Peiqing Yang, Shangchen Zhou, Kai Hao and Qingyi Tao | Follows the subject through the whole clip and gives it soft edges | NTU S-Lab License 1.0, non-commercial use only |
| [SAM 3.1](https://github.com/facebookresearch/sam3) (Segment Anything) | Meta | Finds the character, so scenery can be cut away. SCAIL-2 uses it too | SAM License |
| [CorridorKey](https://github.com/nikopueringer/CorridorKey) | Niko Pueringer, Corridor Digital | Cleans the colours of green-screen clips | Corridor Key Licence, based on CC BY-NC-SA 4.0 |

### Motion from text (optional)

| Project | By | What it does here | Licence |
| --- | --- | --- | --- |
| [Kimodo](https://github.com/nv-tlabs/kimodo) | NVIDIA | Makes a human motion from a sentence | Code: Apache 2.0. Model: NVIDIA Open Model License |
| [MotionBricks](https://github.com/NVlabs/motionbricks) | NVIDIA | Provides the skeleton used to draw that motion | Code: Apache 2.0 |
| [SOMA](https://github.com/NVlabs/SOMA-X) | NVIDIA | The body model both of them share | Apache 2.0 |
| [LLM2Vec](https://github.com/McGill-NLP/llm2vec), on Llama 3 | McGill NLP; Meta | Reads the sentence for Kimodo | MIT; Llama 3 Community License |
| [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) | Carnegie Mellon University | The style in which the skeleton is drawn. Its code is not used | Not needed |

### Models

| Model | By | Licence |
| --- | --- | --- |
| [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax. Its [four-step version](https://huggingface.co/lightx2v/Minimax-h3-Turbo) is by LightX2V and its [pose control](https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union) by Alibaba PAI | MiniMax H3 Community License |
| [FastH3](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2) | [FastVideo](https://github.com/hao-ai-lab/FastVideo), from MiniMax H3 | MiniMax H3 Community License |
| [Wan 2.2](https://github.com/Wan-Video/Wan2.2) and [Wan Animate 2](https://github.com/Wan-Video/Wan-Animate-2) | Alibaba. The four-step version of Wan 2.2 is by [LightX2V](https://github.com/ModelTC/LightX2V) | Apache 2.0 |
| [LTX 2.3](https://huggingface.co/Lightricks/LTX-2.3) and [LTX 2.5](https://huggingface.co/Lightricks/LTX-2.5) | Lightricks. The [4-bit version](https://huggingface.co/JoaoZaokk/LTX-2.5-22B-distilled-W4A8-ConvRot) of LTX 2.5 is by JoaoZaokk | LTX-2 and LTX-2.x Community Licenses |
| [SCAIL-2](https://github.com/zai-org/SCAIL-2) | Zhipu AI | MIT or Apache 2.0 |
| [Qwen Image Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | Alibaba. Its [four-step version](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) is by LightX2V | Apache 2.0 |

[Comfy Org](https://huggingface.co/Comfy-Org) prepared most of these files for ComfyUI. The models read your prompt with Qwen (Alibaba), or with Gemma or UMT5 (Google). The **Models** screen links to the licence of every file.

The character in the banner was animated with Wan 2.2 14B.

## Licence

Copyright 2026 [Bjorn Le Roux](https://github.com/bjornleroux).

- SpriteTake Studio and its Unity package are under the [Apache License 2.0](LICENSE). You may use, change and share them, also in games you sell.
- The ComfyUI nodes in `comfy_nodes/` are under the [GNU General Public License, version 3](comfy_nodes/LICENSE), the same licence as ComfyUI, because they run inside it.

**Credit is required.** If you share SpriteTake Studio, a changed version or something built from its code, keep the copyright lines and include the text of [NOTICE](NOTICE). For the ComfyUI nodes, keep the two lines at the top of `comfy_nodes/__init__.py`. A game that ships with the Unity package needs the text of [its own NOTICE](engines/unity/com.spritestudio.character/NOTICE.txt), for example on the credits screen. Sprites you make with the tool need no credit to SpriteTake Studio.

These licences cover the code. They do not cover the models you add: the licence of each model you use decides what you may do with the sprites it makes.
