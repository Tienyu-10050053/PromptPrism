# 本地 LLM 與端到端復現指南（統一 Linux / WSL2 / NVIDIA DGX）

[English](ollama_setup.md) | [繁體中文](ollama_setup_zh-TW.md)

PromptPrism 的 τ²-bench 多輪評測採用自訂本地 Ollama 模型 `qwen27b-iq4:latest`，底層為 Unsloth 量化之 **Qwen3.8-27B** GGUF 權重（`num_ctx 16384`、`temperature 0`）。PromptPrism 與 Ollama 皆統一運行於 **同一套 Linux 環境**——於 Linux 工作站／NVIDIA DGX（含 DGX Spark `aarch64`）原生執行，於 Windows 則統一透過 **WSL2 Ubuntu** 執行，無須跨系統網路設定。

---

## 0. 僅 Windows 使用者 — 安裝 WSL2 *（原生 Linux / DGX 直接跳過）*

以系統管理員開啟 **Windows PowerShell** 執行（安裝參考：https://pcion123.github.io/2026/03/21/wsl-install/）：

```powershell
wsl --install -d Ubuntu-24.04
# 重啟電腦，重開後設定 Linux 帳號與密碼。
# 隨時確認 WSL2 狀態：wsl --status
```

> 只需在 Windows 端安裝 NVIDIA 驅動，**切勿**於 WSL2 內部再安裝 Linux NVIDIA 驅動。

---

## 1. 一鍵自動化安裝（推薦）

於 Linux / WSL2 / DGX 完成 `bash scripts/setup_env.sh --with-tau2` 後，直接執行：

```bash
cd ~/runLLM/PromptPrism

# 自動安裝 Ollama、斷點續傳下載 Qwen3.8-27B-UD-IQ4_XS.gguf 至 ~/runLLM、建立 qwen27b-iq4 並驗證：
bash scripts/setup_ollama_model.sh

# 若為跨代多卡工作站（如 RTX 4000 Ada 20GB + 2× RTX 2080 Ti），建議鎖定 GPU 0 並啟用 Flash Attention：
bash scripts/setup_ollama_model.sh --gpu 0
```

`scripts/setup_ollama_model.sh` 支援參數：
- `--model-dir DIR`（預設：`~/runLLM`）
- `--quant iq4|iq3|iq2`（預設：`iq4`）
- `--num-ctx 16384`
- `--gpu 0`（選配，鎖定 `CUDA_VISIBLE_DEVICES` 避免跨代顯卡切分卡頓）

---

## 2. 手動逐行復現指令（完整參考）

```bash
# 1. 安裝 Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. （跨代多卡工作站建議）鎖定單卡 GPU 0 並開啟 Flash Attention
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf << 'EOF'
[Service]
Environment="CUDA_DEVICE_ORDER=PCI_BUS_ID"
Environment="CUDA_VISIBLE_DEVICES=0"
Environment="OLLAMA_FLASH_ATTENTION=1"
EOF
sudo systemctl daemon-reload
sudo systemctl restart ollama

# 3. 下載 GGUF（斷點續傳）並建立評測模型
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

測試速度與釋放顯存：

```bash
ollama run qwen27b-iq4:latest "Say OK in one word." --verbose
ollama stop qwen27b-iq4
```

---

## 3. 端到端冒煙測試與 GPU 監控

```bash
cd ~/runLLM/PromptPrism
conda activate PromptPrism

# 1. 測 PromptPrism 本體（純 CPU ONNX Int8）
python benchmarks/quickstart_demo.py

# 2. 跑 1 題 τ²-bench 端到端冒煙測試（確認 PromptPrism ↔ tau2-bench ↔ Ollama 打通）
python benchmarks/tau2/run_unified_5groups.py \
  --groups calibrated_60_40 \
  --domains retail \
  --tasks 1 \
  --model qwen27b-iq4:latest
```

另開終端機即時監控 GPU：

```bash
watch -n 1 nvidia-smi
# 或圖形化監控：
nvtop
```
