# Installing SpriteTake Studio

For AI assistants asked to install SpriteTake Studio on someone's computer. The [README](README.md) explains the app.

**Ask the user first**

- Which folder to install into, if they did not say. If it already has files in it, stop and ask.
- Before installing anything that is missing: ComfyUI, Git or Python 3.11 to 3.14. Without Git, download the ZIP file from GitHub.
- If SpriteTake Studio already runs on this computer (the address in step 4 answers): only one copy runs at a time, so ask before closing it.

**Install**

1. Download the repository into the chosen folder.
2. In that folder, make a Python environment called `.venv` and install the packages in it. Never install them into ComfyUI's Python or the system's Python.
   - Windows: `py -3.13 -m venv .venv`, then `.venv\Scripts\python -m pip install -r requirements-desktop.txt`. Use the number of an installed version from 3.11 to 3.14.
   - Mac: `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt`
3. Start it from that folder.
   - Windows: `powershell -ExecutionPolicy Bypass -File .\start.ps1`
   - Mac: `.venv/bin/python -m app.main`, which keeps running in that terminal
4. Its window (on a Mac, a browser page) opens after a few seconds. Check that it runs: `http://127.0.0.1:7865/api/health` answers with `"service":"sprite-studio"` and `"ready":true`. If another program uses port 7865, try 7867 to 7874. On Windows, errors are in `%LOCALAPPDATA%\SpriteStudio\sprite-studio.log`. Leave the app open for the user.

**Update**

1. Ask the user to close SpriteTake Studio.
2. In its folder, run `git pull`. If it was installed from a ZIP file, download the new one and copy its files over the old ones. Never delete the folder: `data` holds the user's sprites and settings.
3. Run the `pip install` command from step 2 of **Install** again, then start it and check it as in step 4.

**Leave alone**

- Do not download models or accept a licence for the user. They choose a model on the **Models** screen, which opens by itself the first time.
- Do not change or delete the user's ComfyUI, its add-ons or its models.
- If a step fails, show the error and what you suggest before trying something else.

**When it runs, tell the user**

- Where it is installed, and the folder of their ComfyUI, which they choose on the **Models** screen. `/api/setup/suggestions` on the same address lists the ones it found.
- That each model has its own licence, which may not cover their country or purpose. The **Models** screen shows it.
- How to start it next time: on Windows, double-click `Start SpriteTake Studio.cmd`. On a Mac, use the command in step 3.
