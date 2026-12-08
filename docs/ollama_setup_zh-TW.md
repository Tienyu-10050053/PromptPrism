# 本地 LLM 模型部署指南（透過 Ollama 建立 `qwen27b-iq4:latest`）

[English](ollama_setup.md) | [繁體中文](ollama_setup_zh-TW.md)

PromptPrism 的 τ²-bench 多輪評測採用自訂本地 Ollama 模型 `qwen27b-iq4:latest`，底層為 Unsloth 量化之 **Qwen3.8-27B** GGUF 權重，並配置 16K 上下文視窗（`num_ctx 16384`）與確定性解碼（`temperature 0`）。由於 `qwen27b-iq4` 為本地建立的自訂模型而非 Ollama 官方庫標籤，請依以下步驟還原完全一致的評測模型。

---

## 1. Windows 原生 Ollama vs. WSL2 怎麼選？

- **Windows 原生 Ollama（若只跑 Ollama，推薦）**：開銷最低、原生支援多卡 CUDA，無需跨子系統網路設定。
- **WSL2 + Ollama（選用）**：若同時需要運行僅支援 Linux 的推論引擎（如 **vLLM**），或習慣將模型服務獨立管理於 Ubuntu 子系統並與 Windows Anaconda 開發環境隔離時適用。
  - WSL2 安裝參考指南：https://pcion123.github.io/2026/03/21/wsl-install/

---

## 2. 下載 GGUF 模型權重

從 Hugging Face（`unsloth/Qwen3.8-27B-GGUF`）下載主實驗使用的 `Qwen3.8-27B-UD-IQ4_XS.gguf`：

```bash
mkdir -p ~/runLLM && cd ~/runLLM

# 主實驗模型（IQ4_XS，推薦）
wget -c https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ4_XS.gguf

# 選用：更低顯存需求之輕量化版本
# wget -c https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ3_XXS.gguf
# wget -c https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ2_XXS.gguf
```

> 若在 Windows PowerShell 環境沒有 `wget`，可直接用瀏覽器下載或使用 `curl.exe -L -C - -O <URL>`。

---

## 3. 建立 `qwen27b-iq4` Ollama 模型

在 `.gguf` 同目錄下建立 `Modelfile_iq4`（`num_ctx 16384` 避免 τ²-bench 多輪對話被截斷；`temperature 0` 確保工具調用結果可重現）：

```bash
cat << 'EOF' > Modelfile_iq4
FROM ./Qwen3.8-27B-UD-IQ4_XS.gguf
PARAMETER num_ctx 16384
PARAMETER temperature 0
EOF

ollama create qwen27b-iq4 -f Modelfile_iq4
```

測試啟動模型並檢視推論速度（`--verbose`）：

```bash
ollama run qwen27b-iq4:latest --verbose
# 使用完畢釋放 GPU 顯存：
ollama stop qwen27b-iq4
```

*（若需建立輕量版 `qwen27b-iq3` / `qwen27b-iq2`，將 `FROM` 替換為對應 `.gguf` 檔名並視顯存調整 `num_ctx` 即可，例如 `4096` 或 `16384`。）*

---

## 4. WSL2 與 Windows 跨系統連線設定

若 Ollama 運行於 **WSL2 Ubuntu** 而 PromptPrism 執行於 **Windows Anaconda**，啟動 Ollama 服務時需綁定 `0.0.0.0`，讓 Windows 端能直接透過 `http://localhost:11434` 呼叫：

```bash
# 於 WSL2 Ubuntu 終端機執行：
OLLAMA_HOST=0.0.0.0 ollama serve
```

於 WSL2 中即時監控 GPU 使用率與顯存佔用：

```bash
watch -n 1 nvidia-smi
```

接著回到 Windows Anaconda 終端機即可直接執行評測（預設連線 `http://localhost:11434`）：

```powershell
conda activate PromptPrism
python benchmarks/tau2/run_unified_5groups.py --groups main3 --model qwen27b-iq4:latest
```
