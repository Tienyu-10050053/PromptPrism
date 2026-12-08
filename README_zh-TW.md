# PromptPrism

**面向 LLM Agent 的結構感知自適應提示詞壓縮框架**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | [繁體中文](README_zh-TW.md)

---

## 專案簡介

多輪對話 LLM Agent 的上下文通常同時混雜了 **自然語言規範（`NARRATIVE`）**、**工具與 API 定義（`SCHEMA`）**、**結構化工具回傳資料（`DATA_INSTANCE`）** 與 **可執行程式碼（`CODE`）**。傳統通用剪枝方法（如 LLMLingua-2）將整段提示詞視為純文字統一刪除 Token，往往會破壞 JSON 語法、誤刪必填參數欄位、損毀程式碼識別碼，且容易造成額外 GPU 顯存與推論開銷。

**PromptPrism**（`v3.0_clean_universal_core`）採用 **零顯存 CPU ONNX Int8 邊界標註器** 結合 **分模態結構壓縮引擎**：

1. **神經邊界與顯著度雙任務提取器（CPU ONNX Int8）**：基於微調之 `bert-base-chinese` BIO 標註模型並進行動態 Int8 量化（約 `97.7 MB`，佔用 **0 MB GPU VRAM**），在 CPU 上即時切分出 `CODE`、`SCHEMA`、`DATA_INSTANCE`、`NARRATIVE` 四大區塊並估算 Token 顯著度。
2. **結構感知分流壓縮**：
   - **`CODE`**：無損完整保留（保護 AST 語法、縮排階層與識別碼）。
   - **`SCHEMA`**：將冗長 JSON Schema 無損轉換為精簡 TypeScript 介面簽章。
   - **`DATA_INSTANCE`**：一階正規化（1NF）同構紀錄陣列自動轉為緊湊 CSV，巢狀結構輸出標準緊湊 JSON。
   - **`NARRATIVE`**：結合四級詞性先驗權重與神經顯著度進行字句級剪枝：
     $$I = \lambda \cdot S_{\text{neural}} + (1 - \lambda) \cdot w_{\text{POS}}$$
     預設組態 `optimal_80_20` 採用 $\lambda = 0.35$、$w_{\text{POS}} = (1.00, 0.80, 0.20, 0.00)$、廢字門檻 $= 0.45$、廢句門檻 $= 0.48$。

```mermaid
flowchart LR
    P["混合模態 Agent Prompt"] --> T["ONNX Int8 邊界標註器\n(CPU, 0 MB VRAM)"]
    T --> C["CODE\n無損保留"]
    T --> S["SCHEMA\nJSON Schema -> TypeScript"]
    T --> D["DATA_INSTANCE\n1NF -> CSV / 巢狀 -> 緊湊 JSON"]
    T --> N["NARRATIVE\n詞性先驗 + 神經顯著度剪枝"]
    C --> O["重組後精簡 Prompt"]
    S --> O
    D --> O
    N --> O
```

---

## 核心實驗成果

### 1. τ²-bench 多輪 Agent 端到端評測（`qwen27b-iq4:latest`，橫跨 Retail / Airline / Telecom 共 150 題）

| 實驗策略 | 任務成功率 (Pass@1) | 關鍵工具命中率 | 工具調用合法率 | 全鏈路壓縮率 | 平均單題耗時 | 壓縮器總開銷 (150 題) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **未壓縮基準 (Raw)** | 61.3% (92/150) | 82.9% | **99.3%** | 0.0% | 370.0 秒 | 0.0 秒 |
| **LLMLingua-2 (`rate=0.55`, CPU)** | 35.3% (53/150) | 75.9% | 99.0% | -40.9% | 575.2 秒 | 1,705.3 秒 |
| **LLMLingua-2 (`rate=0.85`, GPU)** | 62.7% (94/150) | **85.4%** | 98.9% | -15.0% | 445.6 秒 | 376.8 秒 |
| **PromptPrism v3.0 (`optimal_80_20`, CPU)** | **62.7% (94/150)** | 84.1% | 98.8% | **-15.1%** | **385.3 秒** | **95.7 秒** |
| **PromptPrism v3.0 (`calibrated_60_40`, CPU)** | **65.3% (98/150)** | 83.3% | 98.1% | -14.9% | 404.7 秒 | 102.3 秒 |
| **PromptPrism v3.0 (`uncalibrated_60_40`, CPU)** | 43.3% (65/150) | 81.7% | 98.6% | -57.5% | 351.6 秒 | 92.1 秒 |

> 完整總表 CSV 與各領域分項報告請見 [`results/tau2_qwen27b_iq4/`](results/tau2_qwen27b_iq4/)。

| 任務成功率比較 | 工具調用指標 |
| :---: | :---: |
| ![Success Rate](results/figures/tau2_chart_1_success_rate.png) | ![Tool Metrics](results/figures/tau2_chart_2_tool_metrics.png) |

| 推論延遲比較 | 全鏈路壓縮率 |
| :---: | :---: |
| ![Latency](results/figures/tau2_chart_3_latency.png) | ![Compression Ratio](results/figures/tau2_chart_4_compression_ratio.png) |

### 2. ONNX Int8 邊界標註器評測（四大模態共 3,700 題真實資料集）

| 模態與評測基準 | 裸切直接合法率 (英文 / 雙語) | 容錯修復合法率 (英文 / 雙語) | 關鍵結構保留率 (英文 / 雙語) | CPU P50 延遲 |
| :--- | :---: | :---: | :---: | :---: |
| **CODE** (HumanEval + MBPP, 1,000 題) | 86% / 85% | 95% / 96% | 95% / 96%（函式定義） | 27.1 / 31.3 ms |
| **SCHEMA** (Berkeley BFCL, 1,000 題) | 88% / 92% | **99% / 98%** | **99% / 98%**（必填參數） | 57.5 / 76.7 ms |
| **DATA** (Stanford WTQ, 1,000 題) | 82% / 89% | 97% / 98% | 91% / 92%（表頭欄位） | 39.9 / 42.3 ms |
| **NARRATIVE** (MeetingBank + VCSUM, 700 題) | **95% / 95%**（零誤切放行） | **99.4% / 99.7%**（背景純度） | **100% / 100%**（假代碼抵抗） | 48.3 / 261.3 ms |

> 完整 ONNX 數據與群組直條圖請見 [`results/onnx_tagger/`](results/onnx_tagger/) 與 [`results/figures/`](results/figures/)。

---

## 目錄結構

```text
PromptPrism/
├── src/
│   └── prompt_prism/
│       ├── adaptive_compressor.py   # 核心 v3.0 結構感知自適應壓縮器
│       ├── llmlingua_baseline.py    # LLMLingua-2 對照封裝模組
│       ├── doc_loader.py            # 多格式文件解析器 (PDF/DOCX/ODT/XLSX/TXT)
│       └── ollama_client.py         # Ollama 串流客戶端與效能統計
├── training/
│   ├── tagger/
│   │   ├── 1_collect_raw_pools.py   # 四大模態原始特徵池收集
│   │   ├── 2_build_dataset.py       # BIO 序列標註資料集建構
│   │   ├── 3_train.py               # BERT-base-chinese Token 分類微調
│   │   ├── 4_inference_test.py      # CPU 切分效果驗證
│   │   └── 5_export_onnx.py         # FP32 ONNX 匯出與動態 Int8 量化
│   └── data_prep/                   # 雙語真實語料前處理腳本 (WikiSQL / ToolBench / 法規 / 程式碼)
├── benchmarks/
│   ├── quickstart_demo.py           # 獨立快速體驗腳本
│   ├── sample_docs/                 # 多格式基準測試樣本文件 (DOCX/ODT/XLSX/TXT)
│   ├── tau2/
│   │   ├── run_unified_5groups.py   # τ²-bench 五組統一評測腳本
│   │   ├── plot_tau2_charts.py      # 300 DPI 論文/簡報圖表生成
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
│   ├── figures/                     # 代表性實驗圖表
│   ├── tau2_qwen27b_iq4/            # τ²-bench 摘要 CSV 與報告
│   └── onnx_tagger/                 # ONNX 標註器摘要 CSV 與新舊 A/B 報告
├── docs/
│   └── data_sources.md              # 資料集與評測基準來源紀錄
├── environment.yml                  # 預設 Anaconda 環境檔（跨平台通用）
├── environment.workstation.yml      # Windows RTX4000 (CUDA 12.1) 完整鎖定環境快照
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## 環境安裝

### 1. 建立 Anaconda 環境（預設方式）

```bash
# 推薦：跨平台通用 Anaconda 環境 (Windows / Linux)
conda env create -f environment.yml
conda activate PromptPrism

# 若需在同規格 Windows RTX4000 (CUDA 12.1) 工作站完全鎖定重現：
# conda env create -f environment.workstation.yml
# conda activate PromptPrism

# 以可編輯模式安裝 prompt_prism 套件
pip install -e .
```

### 2. 預訓練 ONNX 模型權重（Git LFS）

`models/prompt_boundary_tagger/model_int8.onnx`（約 97.7 MB）已透過 **Git LFS** 納入追蹤，clone 後即可直接推論：

```bash
git lfs install
git lfs pull
```

亦可透過環境變數指定自訂模型目錄：`PROMPT_TAGGER_MODEL_DIR=/path/to/prompt_boundary_tagger`。
> 若本機尚未拉取 ONNX 模型，壓縮器會自動無縫切換至內建 **Heuristic Fallback** 模式運行。

---

## 快速開始

### Python API 呼叫

```python
from prompt_prism import compress_prompt_adaptive, print_adaptive_compression_stats

prompt = """請檢查以下感測器數據並在超標時呼叫告警工具。
{"name": "alert_node", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}
[{"id": "N1", "temp": -4.2}, {"id": "N2", "temp": -18.5}]
"""

result = compress_prompt_adaptive(prompt)
print_adaptive_compression_stats(result)
print(result["compressed_prompt"])
```

### 執行內建範例

```bash
python benchmarks/quickstart_demo.py
```

---

## 重現評測與訓練

### τ²-bench 五組統一評測

1. 於同一環境安裝 [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)。
2. 啟動本地 Ollama 服務（預設 `http://localhost:11434`）並準備評測模型（如 `qwen27b-iq4:latest`）。
3. 執行評測腳本：

```bash
# 執行主實驗 3 組 (raw, llmlingua2, optimal_80_20)
python benchmarks/tau2/run_unified_5groups.py --groups main3 --model qwen27b-iq4:latest

# 執行 60/40 消融實驗 2 組
python benchmarks/tau2/run_unified_5groups.py --groups ablation2 --model qwen27b-iq4:latest

# 互動式選單
python benchmarks/tau2/run_unified_5groups.py -i
```

### 訓練與匯出 ONNX 邊界標註器

```bash
python training/tagger/1_collect_raw_pools.py
python training/tagger/2_build_dataset.py
python training/tagger/3_train.py
python training/tagger/5_export_onnx.py
```

---

## 授權條款

本專案採用 [MIT License](LICENSE) 釋出。專案中使用之第三方評測資料集與基準框架（如 τ²-bench、BFCL、HumanEval、WikiTableQuestions、LLMLingua-2）均依循其各自原授權條款。
