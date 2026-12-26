# Kimodo: motion from a text description

Guided Animation can make its own motion clip from a sentence such as "A person does a forward roll on the ground and stands back up." This is optional and only for characters with a human body. [Kimodo](https://github.com/nv-tlabs/kimodo) makes the motion, a second step draws it as a moving skeleton in the character's proportions, and MiniMax H3 follows that skeleton frame for frame.

## What you need

- **Kimodo**: a clone of `nv-tlabs/kimodo` in a folder called `Kimodo` next to SpriteTake Studio's folder, with its own Python environment in `.venv` (Python 3.11, PyTorch, `pip install -e ".[soma]"`). On Windows its `motion_correction` part is built with CMake and Visual Studio's C++ tools: run the install from an "x64 Native Tools" command prompt.
- **[uv](https://docs.astral.sh/uv/)** on PATH.
- **MotionBricks**: a clone of [NVlabs/motionbricks](https://github.com/NVlabs/motionbricks) in a folder called `MotionBricks` next to SpriteTake Studio's folder. Install [Git LFS](https://git-lfs.com/) first, then run `git lfs pull` and `uv sync` in the `MotionBricks` folder. It takes about 9 GB of disk space. The second step uses its skeleton and its Python environment, but none of its motion data.
- **About 17.5 GB of downloads, and about 16 GB of free memory (RAM)**, for Kimodo's model and its text encoder. SpriteTake Studio stops a motion that takes longer than 10 minutes, so download them once beforehand. In SpriteTake Studio's folder, run:

  ```powershell
  $env:TEXT_ENCODER_DEVICE = "cpu"
  ..\Kimodo\.venv\Scripts\python -c "import sys; sys.path.insert(0, 'tools/motionbricks'); from kimodo_engine import load; load()"
  ```

  Kimodo's own command asks for Meta's gated copy of Llama 3 instead, so do not use it for this.
- **The pose control model**, `minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors`: in the MiniMax H3 pack on the **Models** screen, "Exact pose control for generated motion".

## Settings

These are environment variables. Set them before starting SpriteTake Studio.

| Name | What it sets | Without it |
| --- | --- | --- |
| `SPRITE_STUDIO_KIMODO` | Kimodo's folder | `Kimodo` next to this folder |
| `SPRITE_STUDIO_MOTIONBRICKS` | MotionBricks' folder | `MotionBricks` next to this folder |
| `SPRITE_STUDIO_KIMODO_TEXT_DEVICE` | Where the text encoder runs. `cuda` is faster but needs about 17 GB of graphics memory | `cpu`, so this step needs under 3 GB |
| `SPRITE_STUDIO_LLAMA_REPO` | The Hugging Face copy of Llama 3 8B Instruct the text encoder uses | `NousResearch/Meta-Llama-3-8B-Instruct` |

## Limits

- One motion lasts at most 10 seconds, and its description has at most 300 characters. One or two actions work best.
- A motion plays once and holds its last pose; it does not loop.
- Kimodo knows nothing about walls, ladders or ledges.

## Licences

Kimodo-SOMA-RP is under the NVIDIA Open Model License, which allows commercial use. Its text encoder is built on Llama 3, so the Llama 3 Community License applies too. Read both before you use the results.
