@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-mcp.ps1" -Transport streamable-http
if errorlevel 1 pause
