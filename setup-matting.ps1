param(
    [switch]$DryRun,
    [string]$ComfyPython  # the Python that runs ComfyUI; found from the Models screen's choice when left out
)

# Installs the models behind the "video_matte" and "character_only" background modes, each at a
# pinned commit with its checksummed checkpoint, under env\third_party (git-ignored):
#   MatAnyone 2 (NTU S-Lab License 1.0, non-commercial use only): the clip matte, node SpriteStudioMatAnyone.
#   CorridorKey (Corridor Key Licence, based on CC BY-NC-SA 4.0: images for a commercial project are
#   allowed, repackaging, resale and paid services are not): colour on green-screen renders, node SpriteStudioCorridorKey. Optional; without it
#   green renders keep the built-in despill.
# "character_only" also needs SAM3.1 (sam3.1_multiplex_fp16.safetensors) in ComfyUI's models\checkpoints.

$ErrorActionPreference = "Stop"
$installs = @(
    @{
        Name = "MatAnyone 2"
        Repository = "https://github.com/pq-yang/MatAnyone2"
        Commit = "0079197acd6d16a741f71558809c06c586c579e0"
        Target = Join-Path $PSScriptRoot "env\third_party\MatAnyone2"
        Weights = "pretrained_models\matanyone2.pth"
        Url = "https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth"
        Sha256 = "5e9821e4087231427376b437c85bb6e072b41e582314f06fd524f75bc4af5914"
    },
    @{
        Name = "CorridorKey"
        Repository = "https://github.com/nikopueringer/CorridorKey"
        Commit = "97e55a453060745bead1befd293f6e523c4b845c"
        Target = Join-Path $PSScriptRoot "env\third_party\CorridorKey"
        Weights = "CorridorKeyModule\checkpoints\CorridorKey_v1.0.safetensors"
        Url = "https://huggingface.co/nikopueringer/CorridorKey_v1.0/resolve/main/CorridorKey_v1.0.safetensors"
        Sha256 = "74d614f7d92fc559a118c30a7deadedc3cacd8ef83dcb85a030d0bed7af8b20b"
    }
)

Write-Host "MatAnyone 2 is for non-commercial use only (S-Lab License 1.0). Ask its authors before you use it for a game you sell."
Write-Host "CorridorKey may process images for a commercial project, but may not be repackaged, sold or offered as a paid service."
foreach ($install in $installs) {
    $weights = Join-Path $install.Target $install.Weights
    if ((Test-Path -LiteralPath $weights -PathType Leaf) -and (Get-FileHash -Algorithm SHA256 -LiteralPath $weights).Hash -eq $install.Sha256) {
        Write-Host "$($install.Name) is already installed: $($install.Target)"
        continue
    }
    if ($DryRun) {
        Write-Host "Would clone $($install.Repository) at $($install.Commit) into $($install.Target) and download $($install.Url)"
        continue
    }
    if (-not (Test-Path -LiteralPath (Join-Path $install.Target ".git"))) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $install.Target) -Force | Out-Null
        git clone --quiet $install.Repository $install.Target
        if ($LASTEXITCODE -ne 0) { throw "Could not clone $($install.Repository)." }
    }
    git -C $install.Target fetch --quiet --depth 1 origin $install.Commit
    git -C $install.Target checkout --quiet $install.Commit
    if ($LASTEXITCODE -ne 0) { throw "Could not check out $($install.Name) commit $($install.Commit)." }

    New-Item -ItemType Directory -Path (Split-Path -Parent $weights) -Force | Out-Null
    Invoke-WebRequest -Uri $install.Url -OutFile $weights
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $weights).Hash -ne $install.Sha256) {
        Remove-Item -LiteralPath $weights
        throw "The $($install.Name) checkpoint did not match its expected SHA-256."
    }
    Write-Host "Installed $($install.Name): $($install.Target)"
}

# Both projects run inside ComfyUI, so what they import has to be in ComfyUI's own Python. Only what is
# missing is installed, and numpy keeps its version: a second OpenCV or a new numpy can break other add-ons.
if (-not $ComfyPython) {
    $settingsPath = Join-Path $PSScriptRoot "data\settings.json"
    if (Test-Path -LiteralPath $settingsPath) {
        $settings = Get-Content -LiteralPath $settingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($settings.comfy_python) { $ComfyPython = $settings.comfy_python }
        elseif ($settings.comfy_root) {
            $parent = Split-Path -Parent $settings.comfy_root
            $ComfyPython = @(
                "$($settings.comfy_root)\.venv\Scripts\python.exe", "$($settings.comfy_root)\venv\Scripts\python.exe",
                "$parent\.venv\Scripts\python.exe", "$parent\venv\Scripts\python.exe",
                "$parent\python_embeded\python.exe", "$parent\python_embedded\python.exe"
            ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        }
    }
}
if (-not $ComfyPython) {
    throw "ComfyUI's Python was not found. Choose ComfyUI on the Models screen first, or run this again with -ComfyPython and the full path of the python.exe that runs ComfyUI."
}
$check = "import importlib.util as u; print(' '.join(p for m, p in (('hydra', 'hydra-core'), ('imageio', 'imageio'), ('cv2', 'opencv-python'), ('timm', 'timm')) if u.find_spec(m) is None))"
$absent = @("$(& $ComfyPython -c $check)" -split " " | Where-Object { $_ })
if ($LASTEXITCODE -ne 0) { throw "ComfyUI's Python did not run: $ComfyPython" }
if (-not $absent) {
    Write-Host "ComfyUI's Python already has the packages they need."
} elseif ($DryRun) {
    Write-Host "Would install $($absent -join ', ') into $ComfyPython"
} else {
    $numpy = & $ComfyPython -c "import numpy; print(numpy.__version__)"
    & $ComfyPython -m pip install @absent "numpy==$numpy"
    if ($LASTEXITCODE -ne 0) { throw "Could not install $($absent -join ', ') into $ComfyPython." }
}
