<#
.SYNOPSIS
    PromptPrism Windows Anaconda Environment Setup Script.

.DESCRIPTION
    Creates or updates the PromptPrism Anaconda environment on Windows 10/11
    (e.g., RTX 3080 / RTX 4000 workstations), auto-detects NVIDIA CUDA version
    for PyTorch wheels, installs PromptPrism + extras + optional tau2-bench,
    pulls Git LFS ONNX weights, and runs a 5-point verification test.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
    powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -WithTau2 -Cuda auto
    powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -EnvName PromptPrism -Mode core
#>

[CmdletBinding()]
param(
    [string]$EnvName = "PromptPrism",
    [string]$PythonVersion = "3.12",
    [ValidateSet("auto", "cu128", "cu126", "cu124", "cu121", "cpu")]
    [string]$Cuda = "auto",
    [ValidateSet("full", "core")]
    [string]$Mode = "full",
    [switch]$WithTau2,
    [switch]$SkipLfs,
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

Write-Host "======================================================================"
Write-Host " PromptPrism Windows Anaconda Setup"
Write-Host " Repo : $RepoRoot"
Write-Host " Env  : $EnvName (Python $PythonVersion, Mode=$Mode)"
Write-Host "======================================================================"

# 1. Locate conda
$CondaCmd = Get-Command conda -ErrorAction SilentlyContinue
if (-not $CondaCmd) {
    $Candidates = @(
        "D:\anaconda\Scripts\conda.exe",
        "$env:USERPROFILE\anaconda3\Scripts\conda.exe",
        "$env:USERPROFILE\miniconda3\Scripts\conda.exe",
        "$env:USERPROFILE\miniforge3\Scripts\conda.exe",
        "C:\ProgramData\anaconda3\Scripts\conda.exe"
    )
    foreach ($c in $Candidates) {
        if (Test-Path $c) { $CondaExe = $c; break }
    }
} else {
    $CondaExe = $CondaCmd.Source
}

if (-not $CondaExe) {
    throw "conda executable not found. Please run from Anaconda PowerShell Prompt or install Miniconda/Anaconda."
}
Write-Host "[*] Using Conda: $CondaExe"

# 2. Auto-detect NVIDIA CUDA version
if ($Cuda -eq "auto") {
    $NvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($NvidiaSmi) {
        $GpuName = (& nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1)
        $SmiOut = (& nvidia-smi 2>$null | Out-String)
        $CudaMatch = [regex]::Match($SmiOut, "CUDA Version:\s*(\d+)\.(\d+)")
        Write-Host "[*] Detected NVIDIA GPU: $GpuName"
        if ($GpuName -match "RTX 50|Blackwell|GB10|B200") {
            $Cuda = "cu128"
        } elseif ($CudaMatch.Success) {
            $maj = [int]$CudaMatch.Groups[1].Value
            $min = [int]$CudaMatch.Groups[2].Value
            if ($maj -gt 12 -or ($maj -eq 12 -and $min -ge 8)) { $Cuda = "cu128" }
            elseif ($maj -eq 12 -and $min -ge 6) { $Cuda = "cu126" }
            elseif ($maj -eq 12 -and $min -ge 4) { $Cuda = "cu124" }
            else { $Cuda = "cu121" }
        } else {
            $Cuda = "cu124"
        }
    } else {
        $Cuda = "cpu"
    }
}
Write-Host "[*] Selected PyTorch wheel target: $Cuda"

# 3. Create or reuse Conda environment
$EnvList = (& $CondaExe env list | Out-String)
$EnvExists = $EnvList -match "(?m)^\s*$([regex]::Escape($EnvName))\s"

if ($EnvExists -and $Recreate) {
    Write-Host "[*] Removing existing environment '$EnvName'..."
    & $CondaExe env remove -n $EnvName -y
    $EnvExists = $false
}

if (-not $EnvExists) {
    Write-Host "[*] Creating Conda environment '$EnvName' (Python $PythonVersion)..."
    & $CondaExe create -n $EnvName -c conda-forge --override-channels "python=$PythonVersion" pip git git-lfs nodejs -y
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Conda environment." }
} else {
    Write-Host "[*] Conda environment '$EnvName' already exists; updating packages in place."
}

& $CondaExe env config vars set -n $EnvName PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID | Out-Null

function Invoke-InEnv {
    param([string[]]$CmdArgs)
    & $CondaExe run --no-capture-output -n $EnvName @CmdArgs
    if ($LASTEXITCODE -ne 0) { throw "Command failed inside '$EnvName': $($CmdArgs -join ' ')" }
}

# 4. Install PyTorch
Write-Host "[*] Upgrading pip / setuptools / wheel..."
Invoke-InEnv @("python", "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")

if ($Cuda -eq "cpu") {
    Write-Host "[*] Installing CPU PyTorch..."
    Invoke-InEnv @("python", "-m", "pip", "install", "torch", "torchvision", "torchaudio")
} else {
    $TorchIdx = "https://download.pytorch.org/whl/$Cuda"
    Write-Host "[*] Installing CUDA PyTorch from $TorchIdx ..."
    Invoke-InEnv @("python", "-m", "pip", "install", "torch", "torchvision", "torchaudio", "--index-url", $TorchIdx)
}

# 5. Install PromptPrism editable package
Push-Location $RepoRoot
try {
    if ($Mode -eq "core") {
        Write-Host "[*] Installing PromptPrism (core inference only)..."
        Invoke-InEnv @("python", "-m", "pip", "install", "-e", ".")
    } else {
        Write-Host "[*] Installing PromptPrism with full extras [docs,training,benchmark]..."
        Invoke-InEnv @("python", "-m", "pip", "install", "-e", ".[docs,training,benchmark]")
        Invoke-InEnv @("python", "-m", "pip", "install", "opencc-python-reimplemented", "tiktoken", "ollama")
    }

    # 6. Optional: tau2-bench
    if ($WithTau2) {
        $ThirdParty = Join-Path $RepoRoot "third_party"
        $Tau2Dir = Join-Path $ThirdParty "tau2-bench"
        New-Item -ItemType Directory -Force -Path $ThirdParty | Out-Null
        if (-not (Test-Path (Join-Path $Tau2Dir ".git"))) {
            Write-Host "[*] Cloning sierra-research/tau2-bench into $Tau2Dir..."
            git clone https://github.com/sierra-research/tau2-bench.git $Tau2Dir
        } else {
            Write-Host "[*] Updating existing tau2-bench repo..."
            git -C $Tau2Dir pull --ff-only
        }
        Write-Host "[*] Installing tau2-bench (editable)..."
        Invoke-InEnv @("python", "-m", "pip", "install", "-e", $Tau2Dir)
    }

    # 7. Pull Git LFS model weights
    if (-not $SkipLfs) {
        Write-Host "[*] Pulling Git LFS model weights (model_int8.onnx)..."
        Invoke-InEnv @("git", "lfs", "install", "--local")
        Invoke-InEnv @("git", "lfs", "pull")
    }

    # 8. Post-install smoke test
    Write-Host "[*] Running 5-point environment verification..."
    $VerifyPy = @'
import platform, sys
from pathlib import Path
print(f"  [1/5] Python       : {sys.version.split()[0]} ({platform.machine()})")
import torch
cuda_ok = torch.cuda.is_available()
gpu_info = f"{torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}" if cuda_ok else "CPU-only"
print(f"  [2/5] PyTorch      : {torch.__version__} | CUDA={cuda_ok} ({gpu_info})")
import onnxruntime as ort
print(f"  [3/5] ONNX Runtime : {ort.__version__} | providers={ort.get_available_providers()}")
import prompt_prism
sample = (
    'Please check {"name":"get_order","parameters":{"type":"object",'
    '"properties":{"order_id":{"type":"string"}},"required":["order_id"]}}\n'
    '[{"id":"A1","qty":2},{"id":"A2","qty":5}]'
)
res = prompt_prism.compress(sample, return_stats=True)
print(f"  [4/5] PromptPrism  : {res.summary()}")
try:
    import tau2
    print(f"  [5/5] tau2-bench   : Installed ({Path(tau2.__file__).parent})")
except ImportError:
    print("  [5/5] tau2-bench   : Not installed (pass -WithTau2 to install)")
'@
    Invoke-InEnv @("python", "-c", $VerifyPy)
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "======================================================================"
Write-Host " Setup Complete! Activate with:"
Write-Host "   conda activate $EnvName"
Write-Host "======================================================================"
