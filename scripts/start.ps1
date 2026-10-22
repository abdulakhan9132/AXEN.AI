# scripts/start.ps1
# Startup script for AEXN AI Application
# Created by Abdullah Khan Suri

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "Starting AEXN AI — Unified Local Assistant" -ForegroundColor Green
Write-Host "Created by Abdullah Khan Suri" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python.exe"
}

Write-Host "Using Python: $PythonExe" -ForegroundColor Yellow
& $PythonExe -m uvicorn app.ui.app:app --host 127.0.0.1 --port 8000
