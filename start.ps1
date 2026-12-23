# BiFed-S Unified Single-Command Startup Script (Windows PowerShell)
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$PreferredVenv = Join-Path $PSScriptRoot "venv_multimodal\Scripts\python.exe"
$ExistingVenv = Join-Path $PSScriptRoot "venv\Scripts\python.exe"

if (Test-Path $PreferredVenv) {
    $Py = $PreferredVenv
} elseif (Test-Path $ExistingVenv) {
    $Py = $ExistingVenv
} else {
    $Py = "python"
}

Write-Host "Starting BiFed-S using $Py on http://${BindHost}:${Port} ..."
$ArgsList = @("-m", "uvicorn", "app:app", "--host", $BindHost, "--port", "$Port", "--workers", "1")
if ($Reload) { $ArgsList += "--reload" }
& $Py @ArgsList
