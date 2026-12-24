# Local LLM & End-to-End Reproduction Guide (Unified Linux / WSL2 / NVIDIA DGX)

[English](ollama_setup.md) | [繁體中文](ollama_setup_zh-TW.md)

The τ²-bench experiments in PromptPrism use a custom local Ollama model (`qwen27b-iq4:latest`) built from the Unsloth GGUF quantization of **Qwen3.8-27B** (`num_ctx 16384`, `temperature 0`). Both PromptPrism and Ollama run inside the **same Linux environment**—natively on Linux / NVIDIA DGX (including DGX Spark `aarch64`), or inside **WSL2 Ubuntu** on Windows.

---

## 0. Windows Users Only — Install WSL2 *(Skip on Native Linux / DGX)*

Run in **Windows PowerShell (Administrator)** (reference guide: https://pcion123.github.io/2026/03/21/wsl-install/):

```powershell
wsl --install -d Ubuntu-24.04
# Reboot Windows, then configure your Linux username & password.
# Verify WSL2 status anytime via: wsl --status
```

> Install NVIDIA drivers on Windows only; do **not** install Linux NVIDIA drivers inside WSL2.

---

## 1. One-Command Automated Setup (Recommended)

After cloning PromptPrism and running `bash scripts/setup_env.sh --with-tau2`:

```bash
cd ~/runLLM/PromptPrism

# Install Ollama, download Qwen3.8-27B-UD-IQ4_XS.gguf into ~/runLLM, create qwen27b-iq4, and verify:
bash scripts/setup_ollama_model.sh

# On mixed-generation multi-GPU workstations (e.g., RTX 4000 Ada 20GB + 2x RTX 2080 Ti),
# pin Ollama to GPU 0 with Flash Attention to avoid cross-architecture stalls:
bash scripts/setup_ollama_model.sh --gpu 0
```

Options supported by `scripts/setup_ollama_model.sh`:
- `--model-dir DIR` (default: `~/runLLM`)
- `--quant iq4|iq3|iq2` (default: `iq4`)
- `--num-ctx 16384`
- `--gpu 0` (optional `CUDA_VISIBLE_DEVICES` pin)

---

## 2. Step-by-Step Manual Setup (Reference)

```bash
# 1. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. (Optional, recommended on mixed-arch multi-GPU workstations) Pin to GPU 0 + Flash Attention
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf << 'EOF'
[Service]
Environment="CUDA_DEVICE_ORDER=PCI_BUS_ID"
Environment="CUDA_VISIBLE_DEVICES=0"
Environment="OLLAMA_FLASH_ATTENTION=1"
EOF
sudo systemctl daemon-reload
sudo systemctl restart ollama

# 3. Download GGUF weights (resumable) & create custom model
mkdir -p ~/runLLM && cd ~/runLLM
wget -c https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ4_XS.gguf

cat << 'EOF' > Modelfile_iq4
FROM ./Qwen3.8-27B-UD-IQ4_XS.gguf
PARAMETER num_ctx 16384
PARAMETER temperature 0
EOF

ollama create qwen27b-iq4 -f Modelfile_iq4
ollama list
```

Test speed & release VRAM when finished:

```bash
ollama run qwen27b-iq4:latest "Say OK in one word." --verbose
ollama stop qwen27b-iq4
```

---

## 3. End-to-End Smoke Verification & GPU Monitoring

```bash
cd ~/runLLM/PromptPrism
conda activate PromptPrism

# 1. Verify PromptPrism (Pure CPU ONNX Int8)
python benchmarks/quickstart_demo.py

# 2. Run a 1-task τ²-bench end-to-end smoke test (PromptPrism <-> tau2-bench <-> Ollama)
python benchmarks/tau2/run_unified_5groups.py \
  --groups calibrated_60_40 \
  --domains retail \
  --tasks 1 \
  --model qwen27b-iq4:latest
```

Real-time GPU monitoring in a second terminal:

```bash
watch -n 1 nvidia-smi
# Or interactive graphical monitor:
nvtop
```
