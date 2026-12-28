# PromptPrism

**面向 LLM Agent 的結構感知自適應提示詞壓縮框架 — 純 CPU 零顯存、免人工調參**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | [繁體中文](README_zh-TW.md) | [完整實驗數據](docs/benchmarks_zh-TW.md)

---

## 為什麼需要 PromptPrism？

多輪 Tool-Use Agent 的上下文常混雜 **自然語言規則（`NARRATIVE`）**、**API 工具規格（`SCHEMA`）**、**JSON 工具回傳（`DATA_INSTANCE`）** 與 **程式碼（`CODE`）**。現有通用語意剪枝器（如 **LLMLingua-2**）將輸入視為扁平純文字統一刪字，容易破壞 JSON／Schema 語法、必須逐領域反覆猜測壓縮率、引發重試導致端到端更耗時，且需搶佔 GPU 顯存。

**PromptPrism** 如稜鏡般將混雜輸入拆解為四大模態並分流壓縮，全程運行於 **純 CPU（`0 MB VRAM`）** 且 **免人工設定壓縮率**：

- **壓縮更深、準確率反奪第一**：於 τ²-bench 150 題實測節省 **`-20.5%` 真實 BPE Token**（`cl100k_base`），任務成功率達 **`65.3%`（#1）**——勝過未壓縮原版（`61.3%`）與 **全部 7 組 LLMLingua-2 倍率（`0.90 → 0.20`）**。
- **依資訊密度全自動調整**：JSON 密集的 **電商領域** 自動壓縮 **`-29.7%`**（Pass@1 **`70%`**，遠超壓縮較淺的 LLMLingua-2 `r=0.75` 之 `46%` / `-24.8%`）；高密度 **電信排障手冊** 則自動收斂至 **`-11.1%`** 避免誤傷。
- **純 CPU 完勝所有 GPU 對照組**：150 題總壓縮開銷僅 **`102.3 秒`（0 MB VRAM）**，比 GPU 版 LLMLingua-2（`260.7–376.8 秒`）快 **`2.5×–3.7×`**，比 CPU 版（`1,705.3 秒`）快 **`16.7×`**。

---

## 核心成果總覽（τ²-bench 150 題多輪 Agent 實測）

> 評測模型：本地 Ollama `qwen27b-iq4:latest`，橫跨 Retail（50）、Airline（50）、Telecom（50）。全專案壓縮率統一以 **真實 LLM Tokenizer（`tiktoken:cl100k_base`）** 計數。

| 實驗策略 | 執行硬體 | 真實 Token 壓縮率 (`cl100k`) | 整體 Pass@1 | 電商 / 航空 / 電信 | 平均單題耗時 | 150 題壓縮開銷 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw（未壓縮原版）** | — | `0.0%` | 61.3% (92/150) | 68% / 74% / 42% | 370.0 秒 | 0.0 秒 |
| **PromptPrism（預設，免調參）** | **純 CPU（0 MB VRAM）** | **`-20.5%`** | **65.3% (98/150) #1** | **70% / 82% / 44%** | **404.7 秒** *(71題交集: 328.0秒)* | **102.3 秒** |
| LLMLingua-2 `r=0.90`（`1.11×`） | GPU | `-11.4%` | 63.3% (95/150) | 66% / 82% / 42% | 353.7 秒 | 260.7 秒（慢 `2.5×`） |
| LLMLingua-2 `r=0.85`（`1.18×`） | GPU | `-16.1%` | 62.7% (94/150) | 66% / 80% / 42% | 445.6 秒 *(71題交集: 406.2秒)* | 376.8 秒（慢 `3.7×`） |
| LLMLingua-2 `r=0.75`（`1.33×`） | GPU | `-24.6%` | 49.3% (74/150) | 46% / 60% / 42% | 454.9 秒 | 279.1 秒（慢 `2.7×`） |
| LLMLingua-2 `r=0.33`（`3.03×`） | GPU | `-65.7%` | 24.7% (37/150) | 6% / 48% / 20% | **653.8 秒 (+76.7%)** | 312.1 秒（慢 `3.1×`） |

![10-Group Pareto Frontier](results/figures/tau2_sweep_1_pareto_frontier.png)

![Pure CPU vs All GPU Sweep Overhead](results/figures/tau2_sweep_3_overhead_all_rates.png)

> **想查看完整詳細實驗數據與統計檢定？** 請見 **[`docs/benchmarks_zh-TW.md`](docs/benchmarks_zh-TW.md)**，完整收錄：
> - **全部 10 組全倍率掃描表**（`0.90 → 0.20`）與 **三階段失敗機制診斷**
> - **71 題共同成功交集分析**（同題耗時快 `-19.3%`、對 `r=0.85` 勝率 `74.6%`）
> - **ONNX 邊界分類器 3,700 題四大模態隔離評測**（HumanEval/MBPP、BFCL、WTQ、MeetingBank/VCSUM）
> - **POS 權重與門檻連動消融實驗**、**跨 Tokenizer（`o200k_base`）覆核** 與 **配對統計顯著性檢定**（`McNemar`、`Bootstrap 95% CI`、`Wilcoxon`）

---

## 核心架構

PromptPrism 結合 **毫秒級規則快路徑**（處理標準 JSON／表格工具回傳）與 **~97.7 MB 純 CPU ONNX Int8 邊界標註器**（`bert-base-chinese` BIO 分類器，`0 MB VRAM`）：

```mermaid
flowchart LR
    P["混合模態 Agent Prompt"] --> R{"標準純 JSON / 表格?"}
    R -- "是 (規則快路徑)" --> D["DATA_INSTANCE\n1NF -> CSV / 緊湊 JSON"]
    R -- "否 (神經慢路徑)" --> T["ONNX Int8 邊界標註器\n(純 CPU, 0 MB VRAM)"]
    T --> C["CODE\n100% 無損保留"]
    T --> S["SCHEMA\nJSON Schema -> TypeScript DSL\n(含神經 Fallback 容錯保護)"]
    T --> D
    T --> N["NARRATIVE\n詞性先驗 + 結構顯著度剪枝"]
    C --> O["結構重組精簡 Prompt"]
    S --> O
    D --> O
    N --> O
```

- **`CODE`**：100% 無損完整保留（保護 AST 語法、縮排與識別碼）。
- **`SCHEMA`**：無損將冗長 JSON／YAML Schema 轉為精簡 **TypeScript DSL** 介面簽章（含非標準語法容錯保護）。
- **`DATA_INSTANCE`**：1NF 同構紀錄陣列轉為緊湊 **CSV**；巢狀物件輸出最小化合法 JSON。
- **`NARRATIVE`**：結合四級詞性先驗權重與結構邊界顯著度（$I = \lambda S_{\text{neural}} + (1 - \lambda) w_{\text{POS}}$）精準剃除冗詞。

---

## 快速開始

```python
import prompt_prism

prompt = """請檢查以下感測器數據並在超標時呼叫告警工具。
{"name": "alert_node", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}
[{"id": "N1", "temp": -4.2}, {"id": "N2", "temp": -18.5}]
"""

# 1. 一行呼叫直接壓縮
compact = prompt_prism.compress(prompt)

# 2. 查看真實 Token 節省率與耗時
res = prompt_prism.compress(prompt, return_stats=True)
print(res.summary())

# 3. 多輪 Agent 對話 messages 與檔案壓縮
prism = prompt_prism.PromptPrism()
compact_messages = prism.compress_messages(messages)
compact_doc = prism.compress_file("benchmarks/sample_docs/ToolBench_真實API契約與調度基準.txt")
```

命令列工具（安裝 `pip install -e .` 後）：

```bash
prompt-prism "你的長提示詞..." --stats
prompt-prism --file benchmarks/sample_docs/ToolBench_真實API契約與調度基準.txt --stats
python benchmarks/quickstart_demo.py
```

---

## 環境安裝（統一 Linux / WSL2 / DGX 流程）

本專案全面統一採 **單一 Linux 復現流程**，無縫適用 **原生 Linux**、**NVIDIA DGX／DGX Spark（`aarch64`）** 與 **Windows（透過 WSL2 Ubuntu）**。

> **僅 Windows 使用者**：請先以系統管理員 PowerShell 執行 `wsl --install -d Ubuntu-24.04` 並重開機，再於 Ubuntu 終端機執行下列指令（NVIDIA 驅動僅需裝在 Windows 端）。

```bash
# 1. 安裝基礎工具與 Miniforge3（自動偵測 x86_64 / aarch64）
sudo apt update && sudo apt install -y git git-lfs curl wget zstd build-essential tmux htop nvtop
git lfs install
mkdir -p ~/runLLM && cd ~/runLLM
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
bash "Miniforge3-Linux-$(uname -m).sh" -b -p "$HOME/miniforge3"
rm -f "Miniforge3-Linux-$(uname -m).sh"
"$HOME/miniforge3/bin/conda" init bash && source ~/.bashrc

# 2. 拉取專案並一鍵建置環境與 Git LFS ONNX 權重
git clone https://github.com/Tienyu-10050053/PromptPrism.git
cd PromptPrism
bash scripts/setup_env.sh --with-tau2   # 若只需輕量推論核心，可改加 --mode core
conda activate PromptPrism

# 3. （選配，跑 τ²-bench 時使用）一鍵安裝 Ollama 與 qwen27b-iq4 模型
bash scripts/setup_ollama_model.sh      # 跨代多卡工作站請加 --gpu 0
```

---

## 延伸文件與專案架構

| 文件連結 | 說明 |
| :--- | :--- |
| [`docs/benchmarks_zh-TW.md`](docs/benchmarks_zh-TW.md) / [`English`](docs/benchmarks.md) | 完整實驗數據、全部 8+ 張圖表、ONNX 3,700 題隔離評測、消融、失敗機制與統計檢定 |
| [`docs/ollama_setup_zh-TW.md`](docs/ollama_setup_zh-TW.md) / [`English`](docs/ollama_setup.md) | 統一 Linux / WSL2 / DGX 本地模型部署、GGUF 量化與 GPU 監控指南 |
| [`docs/data_sources_zh-TW.md`](docs/data_sources_zh-TW.md) / [`English`](docs/data_sources.md) | 訓練語料與隔離基準測試集來源紀錄 |

```text
PromptPrism/
├── src/
│   └── prompt_prism/
│       ├── api.py                   # 極簡高階介面 (compress / PromptPrism / CLI)
│       ├── adaptive_compressor.py   # 核心 v3.1 結構感知自適應壓縮器（含 ONNX Fallback 與逐字顯著度精準對齊）
│       ├── token_counter.py         # 真實 LLM Tokenizer 計數模組 (tiktoken / HuggingFace)
│       ├── llmlingua_baseline.py    # LLMLingua-2 對照封裝模組
│       ├── doc_loader.py            # 多格式文件解析器 (PDF/DOCX/ODT/XLSX/TXT)
│       └── ollama_client.py         # Ollama 串流客戶端與效能統計
├── training/
│   ├── tagger/
│   │   ├── data/                    # 四大模態精選雙語訓練池 (*.jsonl, 共 12,294 筆)
│   │   ├── 1_collect_raw_pools.py   # 四大模態原始特徵池收集
│   │   ├── 2_build_dataset.py       # BIO 序列標註資料集建構
│   │   ├── 3_train.py               # BERT-base-chinese Token 分類微調
│   │   ├── 4_inference_test.py      # CPU 切分效果驗證
│   │   └── 5_export_onnx.py         # FP32 ONNX 匯出與動態 Int8 量化
│   └── data_prep/                   # 雙語真實語料前處理腳本 (WikiSQL / ToolBench / 法規 / 程式碼)
├── benchmarks/
│   ├── quickstart_demo.py           # 獨立快速體驗腳本
│   ├── evaluate_token_metrics.py    # 真實 Tokenizer (cl100k / o200k) 節省率評測腳本
│   ├── sample_docs/                 # 多格式基準測試樣本文件 (DOCX/ODT/XLSX/TXT)
│   ├── tau2/
│   │   ├── run_unified_5groups.py                  # τ²-bench 五組統一評測腳本（全面採真實 Token 壓縮率）
│   │   ├── run_llmlingua2_rate_sweep.py            # LLMLingua-2 多壓縮率掃描腳本 (0.90 -> 0.20)
│   │   ├── statistical_significance.py             # 配對 McNemar、10,000× Bootstrap 95% CI 與 Wilcoxon 延遲檢定
│   │   ├── audit_real_tokens_from_trajectories.py  # 歷史軌跡離線真實 Tokenizer 精算腳本
│   │   ├── plot_tau2_charts.py                     # 300 DPI 主實驗與消融圖表生成
│   │   ├── plot_rate_sweep_charts.py               # 300 DPI 正式實驗圖表生成（全部 8 張圖）
│   │   └── analyze_success_metrics.py
│   └── onnx_tagger/
│       ├── compare_code_onnx.py     # HumanEval + MBPP 評測
│       ├── compare_schema_onnx.py   # Berkeley BFCL 評測
│       ├── compare_data_onnx.py     # Stanford WTQ 評測
│       ├── compare_narrative_onnx.py# MeetingBank + VCSUM 評測
│       └── plot_onnx_benchmarks.py
├── models/
│   └── prompt_boundary_tagger/      # 預訓練 ONNX Int8 推論權重（由 Git LFS 追蹤）
├── results/
│   ├── figures/                     # 300 DPI 正式實驗圖表
│   ├── token_metrics_summary.csv    # 靜態政策與樣本文件之真實 Token (cl100k / o200k) 節省率報表
│   ├── tau2_qwen27b_iq4/            # τ²-bench 摘要、倍率校準 (0.79–0.85)、政策快照、真實 Token 與統計檢定報表
│   └── onnx_tagger/                 # ONNX 標註器摘要 CSV
├── scripts/
│   ├── setup_env.sh                 # 一鍵 Conda 環境建置腳本 (Linux / WSL2 / NVIDIA DGX & DGX Spark ARM64)
│   └── setup_ollama_model.sh        # 一鍵安裝 Ollama、下載 GGUF 與建立 qwen27b-iq4 模型
├── configs/
│   └── modelfiles/
│       └── Modelfile_qwen27b_iq4    # 版控 Ollama Modelfile (num_ctx 16384, temperature 0)
├── tests/
│   └── test_v31_fixes.py            # 自動化單元測試 (ONNX Fallback、顯著度對齊、真實 Token 計數)
├── docs/
│   ├── benchmarks.md                # 完整實驗數據、消融、失敗診斷與統計檢定 (EN)
│   ├── benchmarks_zh-TW.md          # 完整實驗數據、消融、失敗診斷與統計檢定 (繁體中文)
│   ├── data_sources.md              # 資料集與評測基準來源紀錄 (EN)
│   ├── data_sources_zh-TW.md        # 資料集與評測基準來源紀錄 (繁體中文)
│   ├── ollama_setup.md              # 統一 Linux / WSL2 / DGX 本地模型部署指南 (EN)
│   └── ollama_setup_zh-TW.md        # 統一 Linux / WSL2 / DGX 本地模型部署指南 (繁體中文)
├── environment.yml                  # 跨架構通用 Conda 基礎環境檔 (Linux / WSL2 / DGX)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## 授權條款

本專案採用 [MIT License](LICENSE) 釋出。專案中使用之第三方評測資料集與基準框架均依循其各自原授權條款。
