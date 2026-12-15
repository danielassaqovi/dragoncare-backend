<#
.SYNOPSIS
Menjalankan server backend DragonCare (FastAPI + Uvicorn) di Windows PowerShell.

.EXAMPLE
.\scripts\run_backend.ps1 -WebPort 8090
#>

[CmdletBinding()]
param(
    [int]$WebPort = 0,
    [string]$AppHost = "",
    [int]$AppPort = 0,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Push-Location $RootDir

try {
    if (-not $Python) {
        if (Test-Path ".venv\Scripts\python.exe") {
            $Python = ".venv\Scripts\python.exe"
        } else {
            $Python = "python"
        }
    }

    if ($AppHost) {
        $env:APP_HOST = $AppHost
    } elseif (-not $env:APP_HOST) {
        $env:APP_HOST = if ($env:FLASK_HOST) { $env:FLASK_HOST } else { "0.0.0.0" }
    }

    if ($AppPort -gt 0) {
        $env:APP_PORT = [string]$AppPort
    } elseif (-not $env:APP_PORT) {
        $env:APP_PORT = if ($env:FLASK_PORT) { $env:FLASK_PORT } else { "5000" }
    }

    if ($WebPort -gt 0) {
        $env:WEB_PORT = [string]$WebPort
    }

    if (-not $env:CORS_ALLOWED_ORIGINS -and $env:WEB_PORT) {
        $env:CORS_ALLOWED_ORIGINS = "http://localhost:$($env:WEB_PORT),http://127.0.0.1:$($env:WEB_PORT)"
    }

    Write-Host "Menjalankan backend di http://$($env:APP_HOST):$($env:APP_PORT)"
    Write-Host "Dokumentasi API: http://127.0.0.1:$($env:APP_PORT)/docs"
    if ($env:CORS_ALLOWED_ORIGINS) {
        Write-Host "CORS: $($env:CORS_ALLOWED_ORIGINS)"
    }

    & $Python run.py
} finally {
    Pop-Location
}
