#!/usr/bin/env bash
# ==============================================================================
# PromptPrism Cross-Platform Anaconda Environment Setup Script
# Supports: Linux x86_64, NVIDIA DGX (A100/H100), NVIDIA DGX Spark (aarch64/GB10),
#           and macOS (Apple Silicon / Intel).
#
# Usage:
#   bash scripts/setup_env.sh [options]
#
# Options:
#   --env-name NAME   Conda environment name (default: PromptPrism)
#   --python VER      Python version for Conda (default: 3.12, required by tau2-bench)
#   --cuda TAG        PyTorch wheel tag: auto | cu128 | cu126 | cu124 | cu121 | cpu
#                     (default: auto - detects nvidia-smi & CPU arch, selects cu128 on DGX Spark)
#   --mode MODE       Install profile: full | core (default: full = docs,training,benchmark)
#   --with-tau2       Clone & install sierra-research/tau2-bench into third_party/tau2-bench
#   --skip-lfs        Skip `git lfs pull` for model_int8.onnx
#   --recreate        Remove existing Conda env before creating a fresh one
#   -h, --help        Show this help message
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_NAME="PromptPrism"
PYTHON_VER="3.12"
CUDA_TAG="auto"
INSTALL_MODE="full"
WITH_TAU2=0
SKIP_LFS=0
RECREATE=0

usage() {
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-name)  ENV_NAME="$2"; shift 2 ;;
        --python)    PYTHON_VER="$2"; shift 2 ;;
        --cuda)      CUDA_TAG="$2"; shift 2 ;;
        --mode)      INSTALL_MODE="$2"; shift 2 ;;
        --with-tau2) WITH_TAU2=1; shift ;;
        --skip-lfs)  SKIP_LFS=1; shift ;;
        --recreate)  RECREATE=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        *)           echo "[ERROR] Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

echo "======================================================================"
echo " PromptPrism Anaconda Setup"
echo " Repo   : ${REPO_ROOT}"
echo " OS/Arch: $(uname -s) / $(uname -m)"
echo " Env    : ${ENV_NAME} (Python ${PYTHON_VER}, mode=${INSTALL_MODE})"
echo "======================================================================"

# ------------------------------------------------------------------------------
# 1. Locate conda / mamba
# ------------------------------------------------------------------------------
CONDA_BIN=""
if command -v mamba >/dev/null 2>&1; then
    CONDA_BIN="$(command -v mamba)"
elif command -v conda >/dev/null 2>&1; then
    CONDA_BIN="$(command -v conda)"
else
    for candidate in \
        "$HOME/miniforge3/bin/conda" \
        "$HOME/mambaforge/bin/conda" \
        "$HOME/miniconda3/bin/conda" \
        "$HOME/anaconda3/bin/conda" \
        "/opt/conda/bin/conda"; do
        if [[ -x "$candidate" ]]; then
            CONDA_BIN="$candidate"
            break
        fi
    done
fi

if [[ -z "${CONDA_BIN}" ]]; then
    echo "[ERROR] Neither conda nor mamba was found in PATH or standard directories." >&2
    echo "        On NVIDIA DGX / DGX Spark (aarch64), install Miniforge3:" >&2
    echo "        curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-\$(uname -m).sh" >&2
    exit 1
fi
echo "[*] Using Conda frontend: ${CONDA_BIN}"

# Always use `conda` for `run` and `env config vars` compatibility
REAL_CONDA="$(command -v conda || echo "${CONDA_BIN}")"

# ------------------------------------------------------------------------------
# 2. Auto-detect GPU / CUDA / DGX Architecture
# ------------------------------------------------------------------------------
ARCH="$(uname -m)"
OS_NAME="$(uname -s)"

if [[ "${CUDA_TAG}" == "auto" ]]; then
    if [[ "${OS_NAME}" == "Darwin" ]]; then
        CUDA_TAG="cpu"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
        CUDA_DRV="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | awk '{print $3}' | head -n 1 || true)"
        echo "[*] Detected NVIDIA GPU : ${GPU_NAME:-Unknown} (Driver CUDA: ${CUDA_DRV:-Unknown})"

        # DGX Spark (aarch64 / GB10 Blackwell) or Blackwell SM12x requires cu128+
        if [[ "${ARCH}" == "aarch64" || "${ARCH}" == "arm64" ]] || echo "${GPU_NAME}" | grep -qiE "GB10|B200|B100|RTX 50|Blackwell"; then
            CUDA_TAG="cu128"
        elif [[ -n "${CUDA_DRV}" ]]; then
            CUDA_MAJOR="${CUDA_DRV%%.*}"
            CUDA_MINOR="${CUDA_DRV#*.}"
            if (( CUDA_MAJOR > 12 || (CUDA_MAJOR == 12 && CUDA_MINOR >= 8) )); then
                CUDA_TAG="cu128"
            elif (( CUDA_MAJOR == 12 && CUDA_MINOR >= 6 )); then
                CUDA_TAG="cu126"
            elif (( CUDA_MAJOR == 12 && CUDA_MINOR >= 4 )); then
                CUDA_TAG="cu124"
            else
                CUDA_TAG="cu121"
            fi
        else
            CUDA_TAG="cu124"
        fi
    else
        CUDA_TAG="cpu"
    fi
fi
echo "[*] Selected PyTorch wheel target: ${CUDA_TAG}"

# ------------------------------------------------------------------------------
# 3. Create or reuse Conda environment
# ------------------------------------------------------------------------------
ENV_EXISTS=0
if "${REAL_CONDA}" env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
    ENV_EXISTS=1
fi

if [[ "${ENV_EXISTS}" -eq 1 && "${RECREATE}" -eq 1 ]]; then
    echo "[*] Removing existing Conda environment '${ENV_NAME}'..."
    "${REAL_CONDA}" env remove -n "${ENV_NAME}" -y
    ENV_EXISTS=0
fi

if [[ "${ENV_EXISTS}" -eq 0 ]]; then
    echo "[*] Creating Conda environment '${ENV_NAME}' (Python ${PYTHON_VER})..."
    "${CONDA_BIN}" create -n "${ENV_NAME}" -c conda-forge --override-channels \
        "python=${PYTHON_VER}" pip git git-lfs nodejs -y
else
    echo "[*] Conda environment '${ENV_NAME}' already exists; updating packages in place."
fi

# Configure persistent environment variables inside Conda env
"${REAL_CONDA}" env config vars set -n "${ENV_NAME}" \
    PYTHONUTF8=1 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID >/dev/null

run_in_env() {
    "${REAL_CONDA}" run --no-capture-output -n "${ENV_NAME}" "$@"
}

# ------------------------------------------------------------------------------
# 4. Install PyTorch matching detected CUDA / DGX architecture
# ------------------------------------------------------------------------------
echo "[*] Upgrading pip / setuptools / wheel..."
run_in_env python -m pip install --upgrade pip setuptools wheel

if [[ "${OS_NAME}" == "Darwin" || "${CUDA_TAG}" == "cpu" ]]; then
    echo "[*] Installing standard PyTorch (CPU / Apple MPS)..."
    run_in_env python -m pip install torch torchvision torchaudio
else
    TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"
    echo "[*] Installing PyTorch from ${TORCH_INDEX} ..."
    run_in_env python -m pip install torch torchvision torchaudio --index-url "${TORCH_INDEX}"
fi

# ------------------------------------------------------------------------------
# 5. Install PromptPrism editable package & extras
# ------------------------------------------------------------------------------
cd "${REPO_ROOT}"
if [[ "${INSTALL_MODE}" == "core" ]]; then
    echo "[*] Installing PromptPrism (core inference only)..."
    run_in_env python -m pip install -e .
else
    echo "[*] Installing PromptPrism with full extras [docs,training,benchmark]..."
    run_in_env python -m pip install -e ".[docs,training,benchmark]"
    # Extra utilities used by benchmarks/data prep/statistics
    run_in_env python -m pip install opencc-python-reimplemented tiktoken ollama
fi

# ------------------------------------------------------------------------------
# 6. Optional: Install sierra-research/tau2-bench
# ------------------------------------------------------------------------------
if [[ "${WITH_TAU2}" -eq 1 ]]; then
    TAU2_DIR="${REPO_ROOT}/third_party/tau2-bench"
    mkdir -p "${REPO_ROOT}/third_party"
    if [[ ! -d "${TAU2_DIR}/.git" ]]; then
        echo "[*] Cloning sierra-research/tau2-bench into ${TAU2_DIR}..."
        git clone https://github.com/sierra-research/tau2-bench.git "${TAU2_DIR}"
    else
        echo "[*] Updating existing tau2-bench repo..."
        git -C "${TAU2_DIR}" pull --ff-only || true
    fi
    echo "[*] Installing tau2-bench (editable)..."
    run_in_env python -m pip install -e "${TAU2_DIR}"
fi

# ------------------------------------------------------------------------------
# 7. Pull Git LFS model weights (model_int8.onnx)
# ------------------------------------------------------------------------------
if [[ "${SKIP_LFS}" -eq 0 ]]; then
    if command -v git-lfs >/dev/null 2>&1 || run_in_env git lfs version >/dev/null 2>&1; then
        echo "[*] Pulling Git LFS model weights (model_int8.onnx)..."
        run_in_env git lfs install --local
        run_in_env git lfs pull
    else
        echo "[WARN] git-lfs not available; verify models/prompt_boundary_tagger/model_int8.onnx manually."
    fi
fi

# ------------------------------------------------------------------------------
# 8. Post-install verification smoke test
# ------------------------------------------------------------------------------
echo "[*] Running 5-point environment verification..."
run_in_env python - <<'PYEOF'
import platform
import sys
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
    print("  [5/5] tau2-bench   : Not installed (pass --with-tau2 to install)")
PYEOF

echo ""
echo "======================================================================"
echo " Setup Complete! Activate with:"
echo "   conda activate ${ENV_NAME}"
echo "======================================================================"
