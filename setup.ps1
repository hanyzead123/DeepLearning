$ErrorActionPreference = "Stop"

Write-Host "=== MSGC Research Environment Setup ===" -ForegroundColor Cyan

$WheelPath = "D:\torch-2.14.1+cu126-cp313-cp313-win_amd64.whl"
if (-not (Test-Path $WheelPath)) {
    throw "Required local PyTorch wheel not found at: $WheelPath"
}

$PythonExe = $null
try {
    $pyCheck = & py -3.13 -c "import sys; print(sys.executable)" 2>$null
    if ($LASTEXITCODE -eq 0 -and $pyCheck) {
        $PythonExe = $pyCheck.Trim()
    }
} catch {}

if (-not $PythonExe) {
    $Fallback = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
    if (Test-Path $Fallback) {
        $PythonExe = $Fallback
    }
}

if (-not $PythonExe) {
    throw "Python 3.13.5 was not found. Please install Python 3.13.5 (64-bit) without replacing it."
}

Write-Host "Using Python: $PythonExe"
& $PythonExe --version

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment .venv..."
    & $PythonExe -m venv .venv
}

$VenvPython = ".\.venv\Scripts\python.exe"
Write-Host "Upgrading pip..."
& $VenvPython -m pip install --upgrade pip

Write-Host "Installing local CUDA PyTorch wheel..."
& $VenvPython -m pip install "$WheelPath"

Write-Host "Installing general dependencies from requirements.txt..."
& $VenvPython -m pip install -r requirements.txt

Write-Host "Running pip check..."
& $VenvPython -m pip check

Write-Host "Verifying environment and CUDA GPU execution..."
& $VenvPython -m scripts.check_environment

Write-Host "Setup completed successfully." -ForegroundColor Green
