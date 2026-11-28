# Autonomous Driving Perception Stack - Automated Windows Local Environment Setup
# This script sets up Python 3.10, PyTorch with CUDA, and all perception stack dependencies.

$ErrorActionPreference = "Stop"
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Autonomous Driving Perception - Local Setup Utility      " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Check Python versions
Write-Host "`n[1/4] Checking Python versions..." -ForegroundColor Yellow
$py310 = $null

try {
    $pyList = py -0p 2>$null
    Write-Host "Found Python installations:"
    Write-Host $pyList
    if ($pyList -match "3\.10") {
        $py310 = "py -3.10"
    }
} catch {}

if (-not $py310) {
    # Check standard paths
    $testPaths = @(
        "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
        "C:\Program Files\Python310\python.exe",
        "$env:USERPROFILE\miniconda3\python.exe",
        "$env:USERPROFILE\anaconda3\python.exe"
    )
    foreach ($p in $testPaths) {
        if (Test-Path $p) {
            $py310 = "& `"$p`""
            break
        }
    }
}

# 2. Download and install Python 3.10 if missing
if (-not $py310) {
    Write-Host "`nPython 3.10 was not found on your system." -ForegroundColor Yellow
    Write-Host "Your system has Python 3.15, but PyTorch and CUDA require Python 3.10." -ForegroundColor Yellow
    Write-Host "Downloading official Python 3.10.11 64-bit installer from python.org..." -ForegroundColor Green
    
    $installerPath = "$PSScriptRoot\python-3.10.11-amd64.exe"
    $installerUrl = "https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe"
    
    if (-not (Test-Path $installerPath)) {
        Invoke-WebRequest -Uri $installerUrl -OutFile $installerPath
    }
    
    Write-Host "Installing Python 3.10 silently (user-only, adding to PATH)..." -ForegroundColor Green
    $process = Start-Process -FilePath $installerPath -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 SimpleInstall=1" -Wait -PassThru
    
    # Refresh PATH environment variable
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","User") + ";" + [System.Environment]::GetEnvironmentVariable("Path","Machine")
    
    $py310 = "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe"
    if (Test-Path $py310) {
        $py310 = "& `"$py310`""
        Write-Host "Python 3.10 installed successfully at $py310!" -ForegroundColor Green
    } else {
        $py310 = "py -3.10"
    }
}

# 3. Create or update virtual environment
Write-Host "`n[2/4] Creating local virtual environment (.venv)..." -ForegroundColor Yellow
$venvDir = "$PSScriptRoot\.venv"
if (-not (Test-Path "$venvDir\Scripts\python.exe")) {
    Invoke-Expression "$py310 -m venv `"$venvDir`""
}
$venvPython = "$venvDir\Scripts\python.exe"
$venvPip = "$venvDir\Scripts\pip.exe"
Write-Host "Virtual environment ready at: $venvDir" -ForegroundColor Green

# 4. Install PyTorch with CUDA 12.1 for NVIDIA RTX 3050
Write-Host "`n[3/4] Installing PyTorch with CUDA 12.1 acceleration..." -ForegroundColor Yellow
Write-Host "Running: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121" -ForegroundColor Cyan
& $venvPip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 5. Install perception stack requirements
Write-Host "`n[4/4] Installing Perception Stack requirements..." -ForegroundColor Yellow
& $venvPip install -r "$PSScriptRoot\requirements.txt"
& $venvPip install -e "$PSScriptRoot"

# 6. Verify GPU Acceleration
Write-Host "`n================ Verification ================" -ForegroundColor Cyan
& $venvPython -c "import torch; print('PyTorch Version:', torch.__version__); print('CUDA Available:', torch.cuda.is_available()); print('Active GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

Write-Host "`n[SUCCESS] Setup complete!" -ForegroundColor Green
Write-Host "To activate this environment anytime in PowerShell, run:" -ForegroundColor Cyan
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor Yellow
