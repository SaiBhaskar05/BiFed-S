# BiFed-S Safe Environment Setup Script (Windows PowerShell)
# Creates an isolated venv_multimodal without modifying existing d:\fed\venv!
param(
    [switch]$WithVoice,
    [switch]$WithFL
)

$ErrorActionPreference = "Stop"
$VenvDir = Join-Path $PSScriptRoot "venv_multimodal"

if (-not (Test-Path $VenvDir)) {
    Write-Host "Creating isolated Python 3.11 virtual environment at $VenvDir..."
    py -3.11 -m venv $VenvDir
}

$Py = Join-Path $VenvDir "Scripts\python.exe"
& $Py -m pip install --upgrade pip
& $Py -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")

if ($WithVoice) {
    Write-Host "Installing optional voice dependencies (PyTorch 2.8 + TorchAudio 2.8 + DeepFilterNet3 + Silero + SpeechBrain)..."
    & $Py -m pip install -r (Join-Path $PSScriptRoot "requirements-voice.txt")
}

if ($WithFL) {
    Write-Host "Installing optional FaceNet & evaluation dependencies..."
    & $Py -m pip install -r (Join-Path $PSScriptRoot "requirements-fl.txt")
}

if (-not (Test-Path (Join-Path $PSScriptRoot ".env"))) {
    Copy-Item (Join-Path $PSScriptRoot ".env.example") (Join-Path $PSScriptRoot ".env")
    Write-Host "Created .env from .env.example — please review secrets & credentials before production use."
}

Write-Host "`nRunning health check..."
& $Py (Join-Path $PSScriptRoot "scripts\check_health.py")
