param(
    [ValidateSet("stdio", "streamable-http")][string]$Transport = "stdio",
    [int]$Port = 7866,
    [switch]$NoAutostart
)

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
        $env:SPRITE_STUDIO_MCP_PYTHON,
        (Join-Path $projectRoot ".venv-mcp\Scripts\python.exe"),
        $env:SPRITE_STUDIO_PYTHON,
        (Join-Path $projectRoot ".venv\Scripts\python.exe"),
        $comfyPython
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
)
if (-not $candidates) {
    throw "Set SPRITE_STUDIO_MCP_PYTHON to a Python environment with requirements-mcp.txt installed."
}
$pythonExe = [string]$candidates[0]
& $pythonExe -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('mcp') is None)"
if ($LASTEXITCODE -ne 0) {
    throw "The MCP packages are missing. Open PowerShell in $projectRoot and run: & `"$pythonExe`" -m pip install -r requirements-mcp.txt"
}
$arguments = @((Join-Path $projectRoot "tools\sprite_studio_mcp.py"), "--transport", $Transport, "--port", [string]$Port)
if ($NoAutostart) { $arguments += "--no-autostart" }
& $pythonExe @arguments
exit $LASTEXITCODE
