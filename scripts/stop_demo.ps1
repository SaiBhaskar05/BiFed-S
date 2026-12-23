<#
.SYNOPSIS
  Safely stops only the BiFed-S demo processes started by start_demo.ps1.
#>
$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $Root "runtime\.demo_pids.json"

if (-not (Test-Path $PidFile)) {
  Write-Host "No active BiFed-S demo PID file found."
  exit 0
}

$entries = Get-Content -Path $PidFile -Raw | ConvertFrom-Json
foreach ($e in $entries) {
  $proc = Get-Process -Id $e.pid -ErrorAction SilentlyContinue
  if ($proc) {
    Stop-Process -Id $e.pid -Force -ErrorAction SilentlyContinue
    Write-Host "Stopped $($e.name) (PID $($e.pid))"
  } else {
    Write-Host "$($e.name) (PID $($e.pid)) already stopped"
  }
}
Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "BiFed-S demo shutdown complete."
