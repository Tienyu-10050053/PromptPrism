# PromptPrism

**Structure-Aware Adaptive Prompt Compression for LLM Agents**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | [繁體中文](README_zh-TW.md)

---

## Overview

Multi-turn LLM agents routinely accumulate heterogeneous prompts containing **natural-language policies (`NARRATIVE`)**, **tool/API JSON schemas (`SCHEMA`)**, **structured tool outputs (`DATA_INSTANCE`)**, and **executable code (`CODE`)**. General-purpose token-pruning compressors (e.g., LLMLingua-2) treat the entire prompt uniformly as flat text, which frequently breaks JSON syntax, drops required schema keys, corrupts code identifiers, or incurs high GPU overhead.

**PromptPrism** (`v3.0_clean_universal_core`) solves this with a **zero-VRAM CPU ONNX Int8 boundary tagger** paired with **modality-specific compression**:

1. **Neural Boundary & Salience Tagging (CPU ONNX Int8)**: A fine-tuned `bert-base-chinese` BIO token classifier quantized to Int8 (`~97.7 MB`, 0 MB GPU VRAM) segments mixed prompts into `CODE`, `SCHEMA`, `DATA_INSTANCE`, and `NARRATIVE` blocks while estimating token-level salience.
2. **Structure-Preserving Routing**:
   - **`CODE`** -> Losslessly preserved (protects AST structure, indentation, and identifiers).
   - **`SCHEMA`** -> Losslessly transformed from verbose JSON Schema into compact TypeScript interface signatures.
   - **`DATA_INSTANCE`** -> Flat 1NF homogeneous record lists are converted to compact CSV; nested payloads are serialized as compact JSON.
   - **`NARRATIVE`** -> Pruned with a four-tier POS prior fused with neural salience:
     $$I = \lambda \cdot S_{\text{neural}} + (1 - \lambda) \cdot w_{\text{POS}}$$
     where default profile `optimal_80_20` uses $\lambda = 0.35$, $w_{\text{POS}} = (1.00, 0.80, 0.20, 0.00)$, token threshold $= 0.45$, and clause threshold $= 0.48$.

```mermaid
flowchart LR
    P["Mixed Agent Prompt"] --> T["ONNX Int8 Boundary Tagger\n(CPU, 0 MB VRAM)"]
    T --> C["CODE\nLossless Preservation"]
    T --> S["SCHEMA\nJSON Schema -> TypeScript"]
    T --> D["DATA_INSTANCE\n1NF -> CSV / Nested -> Compact JSON"]
    T --> N["NARRATIVE\nPOS + Neural Salience Pruning"]
    C --> O["Reconstructed Compact Prompt"]
    S --> O
    D --> O
    N --> O
```

---

## Key Results

### 1. Multi-Turn Agent Evaluation on τ²-bench (`qwen27b-iq4:latest`, 150 tasks across Retail / Airline / Telecom)

| Strategy | Pass@1 Success | Tool Hit Rate | Valid Tool Calls | Context Compression | Avg Latency / Task | Compressor Overhead (150 tasks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | 61.3% (92/150) | 82.9% | **99.3%** | 0.0% | 370.0 s | 0.0 s |
| **LLMLingua-2 (`rate=0.55`, CPU)** | 35.3% (53/150) | 75.9% | 99.0% | -40.9% | 575.2 s | 1,705.3 s |
| **LLMLingua-2 (`rate=0.85`, GPU)** | 62.7% (94/150) | **85.4%** | 98.9% | -15.0% | 445.6 s | 376.8 s |
| **PromptPrism v3.0 (`optimal_80_20`, CPU)** | **62.7% (94/150)** | 84.1% | 98.8% | **-15.1%** | **385.3 s** | **95.7 s** |
| **PromptPrism v3.0 (`calibrated_60_40`, CPU)** | **65.3% (98/150)** | 83.3% | 98.1% | -14.9% | 404.7 s | 102.3 s |
| **PromptPrism v3.0 (`uncalibrated_60_40`, CPU)** | 43.3% (65/150) | 81.7% | 98.6% | -57.5% | 351.6 s | 92.1 s |

> Full CSV tables and domain-level breakdowns are available in [`results/tau2_qwen27b_iq4/`](results/tau2_qwen27b_iq4/).

| Success Rate | Tool Metrics |
| :---: | :---: |
| ![Success Rate](results/figures/tau2_chart_1_success_rate.png) | ![Tool Metrics](results/figures/tau2_chart_2_tool_metrics.png) |

| Latency | Compression Ratio |
| :---: | :---: |
| ![Latency](results/figures/tau2_chart_3_latency.png) | ![Compression Ratio](results/figures/tau2_chart_4_compression_ratio.png) |

### 2. ONNX Int8 Boundary Tagger Evaluation (3,700 Real-World Samples)

| Modality & Benchmark | Strict Valid (EN / Bilingual) | Recovered Valid (EN / Bilingual) | Structure Retention (EN / Bilingual) | CPU P50 Latency |
| :--- | :---: | :---: | :---: | :---: |
| **CODE** (HumanEval + MBPP, 1,000) | 86% / 85% | 95% / 96% | 95% / 96% (Func Def) | 27.1 / 31.3 ms |
| **SCHEMA** (Berkeley BFCL, 1,000) | 88% / 92% | **99% / 98%** | **99% / 98%** (Required Keys) | 57.5 / 76.7 ms |
| **DATA** (Stanford WTQ, 1,000) | 82% / 89% | 97% / 98% | 91% / 92% (Headers) | 39.9 / 42.3 ms |
| **NARRATIVE** (MeetingBank + VCSUM, 700) | **95% / 95%** (Clean Pass) | **99.4% / 99.7%** (Purity) | **100% / 100%** (Anti-Code) | 48.3 / 261.3 ms |

> Detailed ONNX comparison summaries and grouped bar charts are in [`results/onnx_tagger/`](results/onnx_tagger/) and [`results/figures/`](results/figures/).

---

## Repository Structure

```text
PromptPrism/
├── src/
│   └── prompt_prism/
│       ├── adaptive_compressor.py   # Core v3.0 structure-aware adaptive compressor
│       ├── llmlingua_baseline.py    # LLMLingua-2 comparison wrapper
│       ├── doc_loader.py            # Multi-format document extractor (PDF/DOCX/ODT/XLSX/TXT)
│       └── ollama_client.py         # Ollama streaming client & latency/token stats
├── training/
│   ├── tagger/
│   │   ├── 1_collect_raw_pools.py   # Raw 4-modality pool collection
│   │   ├── 2_build_dataset.py       # BIO sequence labeling dataset builder
│   │   ├── 3_train.py               # BERT-base-chinese token classifier training
│   │   ├── 4_inference_test.py      # CPU PyTorch boundary inference sanity check
│   │   └── 5_export_onnx.py         # FP32 ONNX export + Dynamic Int8 quantization
│   └── data_prep/                   # Bilingual real-world corpus builders (WikiSQL / ToolBench / Law / Code)
├── benchmarks/
│   ├── quickstart_demo.py           # Zero-dependency quickstart demo
│   ├── sample_docs/                 # Multi-format sample benchmark documents (DOCX/ODT/XLSX/TXT)
│   ├── tau2/
│   │   ├── run_unified_5groups.py   # Unified 5-group τ²-bench evaluation harness
│   │   ├── plot_tau2_charts.py      # 300 DPI publication bar chart generator
│   │   └── analyze_success_metrics.py
│   └── onnx_tagger/
│       ├── compare_code_onnx.py     # HumanEval + MBPP benchmark
│       ├── compare_schema_onnx.py   # Berkeley BFCL benchmark
│       ├── compare_data_onnx.py     # Stanford WTQ benchmark
│       ├── compare_narrative_onnx.py# MeetingBank + VCSUM benchmark
│       └── plot_onnx_benchmarks.py
├── models/
│   └── prompt_boundary_tagger/      # Pretrained ONNX Int8 weights (tracked via Git LFS)
├── results/
│   ├── figures/                     # Representative benchmark figures
│   ├── tau2_qwen27b_iq4/            # τ²-bench summary CSVs & reports
│   └── onnx_tagger/                 # ONNX tagger summary CSVs & A/B report
├── docs/
│   └── data_sources.md              # Dataset & benchmark provenance notes
├── environment.yml                  # Default Anaconda environment (portable)
├── environment.workstation.yml      # Exact Windows RTX4000 (CUDA 12.1) Anaconda lock snapshot
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation

### 1. Environment Setup (Anaconda Default)

```bash
# Recommended: Portable Anaconda environment (Windows / Linux)
conda env create -f environment.yml
conda activate PromptPrism

# Exact Windows RTX4000 (CUDA 12.1) workstation lock snapshot:
# conda env create -f environment.workstation.yml
# conda activate PromptPrism

# Install prompt_prism in editable mode
pip install -e .
```

### 2. Pretrained ONNX Model Weights (Git LFS)

`models/prompt_boundary_tagger/model_int8.onnx` (~97.7 MB) is tracked with **Git LFS** so the repository works out-of-the-box after cloning:

```bash
git lfs install
git lfs pull
```

You can also override the model directory via `PROMPT_TAGGER_MODEL_DIR=/path/to/prompt_boundary_tagger`. *(If no ONNX model is present, PromptPrism gracefully falls back to its built-in heuristic mode.)*

---

## Quickstart

### Python API

```python
from prompt_prism import compress_prompt_adaptive, print_adaptive_compression_stats

prompt = """Please inspect the sensor payload and call the tool if needed.
{"name": "alert_node", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}
[{"id": "N1", "temp": -4.2}, {"id": "N2", "temp": -18.5}]
"""

result = compress_prompt_adaptive(prompt)
print_adaptive_compression_stats(result)
print(result["compressed_prompt"])
```

### Run Standalone Demo

```bash
python benchmarks/quickstart_demo.py
```

---

## Reproducing Benchmarks

### τ²-bench Unified 5-Group Evaluation

1. Install [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) in the same Python environment.
2. Start a local Ollama server (default `http://localhost:11434`) with your target model (e.g., `qwen27b-iq4:latest`).
3. Run the evaluation harness:

```bash
# Run main 3 groups (raw, llmlingua2, optimal_80_20)
python benchmarks/tau2/run_unified_5groups.py --groups main3 --model qwen27b-iq4:latest

# Run 60/40 ablation groups
python benchmarks/tau2/run_unified_5groups.py --groups ablation2 --model qwen27b-iq4:latest

# Interactive group selector
python benchmarks/tau2/run_unified_5groups.py -i
```

### Training & Exporting the ONNX Boundary Tagger

```bash
python training/tagger/1_collect_raw_pools.py
python training/tagger/2_build_dataset.py
python training/tagger/3_train.py
python training/tagger/5_export_onnx.py
```

---

## License

This project is released under the [MIT License](LICENSE). Third-party evaluation benchmarks (such as τ²-bench, BFCL, HumanEval, WikiTableQuestions, and LLMLingua-2) remain subject to their respective licenses.
