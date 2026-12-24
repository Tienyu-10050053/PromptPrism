#!/usr/bin/env bash
# ==============================================================================
# PromptPrism One-Click Ollama & Evaluation Model Setup (Linux / WSL2 / NVIDIA DGX)
# Installs Ollama (if missing), optionally pins GPU(s) + Flash Attention,
# downloads the GGUF weights (resumable), builds the custom Ollama model
# (default: qwen27b-iq4:latest), and runs a quick inference verification.
#
# Usage:
#   bash scripts/setup_ollama_model.sh [options]
#
# Options:
#   --model-dir DIR   Directory to store GGUF weights (default: ~/runLLM)
#   --quant Q         Quantization variant: iq4 | iq3 | iq2 (default: iq4)
#   --num-ctx N       Context length for Modelfile (default: 16384)
#   --gpu IDS         Optional CUDA_VISIBLE_DEVICES pin (e.g., --gpu 0 for mixed-GPU
#                     workstations such as RTX 4000 Ada + 2x RTX 2080 Ti)
#   --skip-test       Skip the post-install inference test
#   -h, --help        Show this help message
# ==============================================================================

set -euo pipefail

MODEL_DIR="${HOME}/runLLM"
QUANT="iq4"
NUM_CTX="16384"
GPU_IDS=""
SKIP_TEST=0

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir) MODEL_DIR="$2"; shift 2 ;;
        --quant)     QUANT="$2"; shift 2 ;;
        --num-ctx)   NUM_CTX="$2"; shift 2 ;;
        --gpu)       GPU_IDS="$2"; shift 2 ;;
        --skip-test) SKIP_TEST=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        *)           echo "[ERROR] Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

case "${QUANT}" in
    iq4)
        GGUF_FILE="Qwen3.8-27B-UD-IQ4_XS.gguf"
        MODEL_NAME="qwen27b-iq4"
        ;;
    iq3)
        GGUF_FILE="Qwen3.8-27B-UD-IQ3_XXS.gguf"
        MODEL_NAME="qwen27b-iq3"
        ;;
    iq2)
        GGUF_FILE="Qwen3.8-27B-UD-IQ2_XXS.gguf"
        MODEL_NAME="qwen27b-iq2"
        ;;
    *)
        echo "[ERROR] Unsupported --quant '${QUANT}'. Choose iq4, iq3, or iq2." >&2
        exit 1
        ;;
esac

GGUF_URL="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/${GGUF_FILE}"

echo "======================================================================"
echo " PromptPrism Ollama & Model Setup (Linux / WSL2 / NVIDIA DGX)"
echo " Model     : ${MODEL_NAME}:latest (${GGUF_FILE}, num_ctx=${NUM_CTX})"
echo " Model Dir : ${MODEL_DIR}"
echo " GPU Pin   : ${GPU_IDS:-auto (all visible GPUs)}"
echo "======================================================================"

# ------------------------------------------------------------------------------
# 1. Install Ollama if not already present
# ------------------------------------------------------------------------------
if ! command -v ollama >/dev/null 2>&1; then
    echo "[*] Installing Ollama..."
    curl -fsSL https://ollama.com/install.sh | sh
else
    echo "[*] Ollama already installed: $(ollama --version)"
fi

# ------------------------------------------------------------------------------
# 2. Configure systemd override (Flash Attention + optional GPU pinning)
# ------------------------------------------------------------------------------
if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files 2>/dev/null | grep -q "^ollama\.service"; then
    if [[ -n "${GPU_IDS}" ]]; then
        echo "[*] Configuring ollama.service (CUDA_VISIBLE_DEVICES=${GPU_IDS}, OLLAMA_FLASH_ATTENTION=1)..."
        sudo mkdir -p /etc/systemd/system/ollama.service.d
        sudo tee /etc/systemd/system/ollama.service.d/override.conf >/dev/null <<EOF
[Service]
Environment="CUDA_DEVICE_ORDER=PCI_BUS_ID"
Environment="CUDA_VISIBLE_DEVICES=${GPU_IDS}"
Environment="OLLAMA_FLASH_ATTENTION=1"
EOF
        sudo systemctl daemon-reload
        sudo systemctl restart ollama
    else
        echo "[*] Ensuring ollama.service is running..."
        sudo systemctl start ollama || true
    fi
fi

# Wait briefly for Ollama daemon to accept connections
for i in $(seq 1 15); do
    if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "[WARN] Ollama daemon is not reachable on http://127.0.0.1:11434."
    echo "       If systemd is disabled in this container/shell, start it manually in another terminal:"
    echo "       OLLAMA_FLASH_ATTENTION=1 ollama serve"
fi

# ------------------------------------------------------------------------------
# 3. Download GGUF weights (resumable)
# ------------------------------------------------------------------------------
mkdir -p "${MODEL_DIR}"
cd "${MODEL_DIR}"

echo "[*] Downloading ${GGUF_FILE} (resumable)..."
if command -v wget >/dev/null 2>&1; then
    wget -c "${GGUF_URL}" -O "${GGUF_FILE}"
else
    curl -L -C - "${GGUF_URL}" -o "${GGUF_FILE}"
fi

# ------------------------------------------------------------------------------
# 4. Generate Modelfile & create Ollama model
# ------------------------------------------------------------------------------
MODELFILE="${MODEL_DIR}/Modelfile_${QUANT}"
cat > "${MODELFILE}" <<EOF
FROM ./${GGUF_FILE}
PARAMETER num_ctx ${NUM_CTX}
PARAMETER temperature 0
EOF

echo "[*] Creating Ollama model '${MODEL_NAME}' from ${MODELFILE}..."
ollama create "${MODEL_NAME}" -f "${MODELFILE}"
ollama list

# ------------------------------------------------------------------------------
# 5. Optional inference smoke test
# ------------------------------------------------------------------------------
if [[ "${SKIP_TEST}" -eq 0 ]]; then
    echo "[*] Running quick inference verification..."
    ollama run "${MODEL_NAME}:latest" "Say OK in one word." --verbose
fi

echo ""
echo "======================================================================"
echo " Ollama Model Ready: ${MODEL_NAME}:latest"
echo " Unload VRAM when done: ollama stop ${MODEL_NAME}"
echo "======================================================================"
