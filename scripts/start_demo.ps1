<#
.SYNOPSIS
  Starts the complete BiFed-S live demonstration environment:
    - Central FL Server + Biometric Admin/Kiosk on http://127.0.0.1:8000
    - CLIENT-01 (Main Campus) on http://127.0.0.1:8101
    - CLIENT-02 (Engineering Block) on http://127.0.0.1:8102
    - CLIENT-03 (Research Centre) on http://127.0.0.1:8103
#>
param(
  [switch]$NoBrowser,
  [switch]$ServerOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "venv_multimodal\Scripts\python.exe"
if (-not (Test-Path $Py)) {
  $Py = Join-Path $Root "venv\Scripts\python.exe"
}
if (-not (Test-Path $Py)) {
  Write-Error "Python virtual environment not found. Run setup.ps1 first."
  exit 1
}

$RuntimeDir = Join-Path $Root "runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
$PidFile = Join-Path $RuntimeDir ".demo_pids.json"

# Prepare 3-client disjoint demo shards if not already created
$ShardCheck = Join-Path $Root "runtime\client_01\local_shard\face_train.npz"
if (-not (Test-Path $ShardCheck)) {
  Write-Host "Preparing 3-client identity-disjoint clean paired shards..."
  & $Py (Join-Path $Root "scripts\prepare_fl_demo_data.py")
}

$Started = @()

Write-Host "[1/4] Starting BiFed-S Central Server (http://127.0.0.1:8000)..."
$srv = Start-Process -FilePath $Py -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
  -ArgumentList @("-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000", "--workers", "1") `
  -RedirectStandardOutput (Join-Path $RuntimeDir "server_stdout.log") `
  -RedirectStandardError (Join-Path $RuntimeDir "server_stderr.log")
$Started += @{ name = "server"; pid = $srv.Id; url = "http://127.0.0.1:8000" }

# Wait for server readiness
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
  Start-Sleep -Milliseconds 500
  try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/fl/health" -UseBasicParsing -TimeoutSec 2
    if ($r.StatusCode -eq 200) { $ready = $true; break }
  } catch {}
}
if (-not $ready) {
  Write-Warning "Server did not respond within 15s; check runtime\server_stderr.log"
}

if (-not $ServerOnly) {
  $Clients = @(
    @{ name = "client_01"; cfg = "configs/client_01.yaml"; url = "http://127.0.0.1:8101" },
    @{ name = "client_02"; cfg = "configs/client_02.yaml"; url = "http://127.0.0.1:8102" },
    @{ name = "client_03"; cfg = "configs/client_03.yaml"; url = "http://127.0.0.1:8103" }
  )
  $idx = 2
  foreach ($c in $Clients) {
    Write-Host "[$idx/4] Starting $($c.name) ($($c.url))..."
    $p = Start-Process -FilePath $Py -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
      -ArgumentList @("-m", "client.fl_worker", "--config", $c.cfg) `
      -RedirectStandardOutput (Join-Path $RuntimeDir "$($c.name)_stdout.log") `
      -RedirectStandardError (Join-Path $RuntimeDir "$($c.name)_stderr.log")
    $Started += @{ name = $c.name; pid = $p.Id; url = $c.url }
    $idx++
  }
  Start-Sleep -Seconds 3
}

$Started | ConvertTo-Json -Depth 3 | Set-Content -Path $PidFile -Encoding UTF8

Write-Host ""
Write-Host "BiFed-S Demo Environment Started:" -ForegroundColor Green
Write-Host "  Portal:            http://127.0.0.1:8000/"
Write-Host "  Server Console:    http://127.0.0.1:8000/server"
Write-Host "  Client Admin:      http://127.0.0.1:8000/admin/dashboard"
Write-Host "  Auth Kiosk:        http://127.0.0.1:8000/kiosk/scanner"
if (-not $ServerOnly) {
  Write-Host "  CLIENT-01 Branch:  http://127.0.0.1:8101/"
  Write-Host "  CLIENT-02 Branch:  http://127.0.0.1:8102/"
  Write-Host "  CLIENT-03 Branch:  http://127.0.0.1:8103/"
}
Write-Host ""
Write-Host "Stop all demo processes anytime with: .\scripts\stop_demo.ps1"

if (-not $NoBrowser) {
  Start-Process "http://127.0.0.1:8000/"
}
