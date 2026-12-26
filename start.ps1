param([switch]$Browser)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
# The Python of the ComfyUI chosen on the Models screen already has most of what SpriteTake Studio needs.
$comfyPython = $null
$settingsPath = Join-Path $projectRoot "data\settings.json"
if (Test-Path -LiteralPath $settingsPath) {
    $settings = Get-Content -LiteralPath $settingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($settings.comfy_python) { $comfyPython = $settings.comfy_python }
    elseif ($settings.comfy_root) { $comfyPython = Join-Path $settings.comfy_root ".venv\Scripts\python.exe" }
}
$candidates = @(
    @(
        $env:SPRITE_STUDIO_PYTHON,
        (Join-Path $projectRoot ".venv\Scripts\python.exe"),
        $comfyPython
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
)

if (-not $candidates) {
    throw "No Python found for SpriteTake Studio. Create .venv in $projectRoot and install requirements-desktop.txt in it (see README.md), or set SPRITE_STUDIO_PYTHON."
}

Set-Location -LiteralPath $projectRoot
$pythonExe = [string]$candidates[0]
if ($Browser) {
    & $pythonExe -m app.main
    exit $LASTEXITCODE
}

$pythonwExe = Join-Path (Split-Path -Parent $pythonExe) "pythonw.exe"
if (-not (Test-Path -LiteralPath $pythonwExe)) {
    $pythonwExe = $pythonExe
}

# Windows PowerShell stops at anything a program writes to its error output, so ask without causing an error.
& $pythonExe -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('webview') is None)"
if ($LASTEXITCODE -ne 0) {
    throw "The Windows desktop dependency is missing. Open PowerShell in $projectRoot and run: & `"$pythonExe`" -m pip install -r requirements-desktop.txt"
}

Start-Process -FilePath $pythonwExe -ArgumentList @("-m", "app.desktop") -WorkingDirectory $projectRoot -WindowStyle Hidden
