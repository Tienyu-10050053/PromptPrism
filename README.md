# PromptPrism

**Structure-Aware Adaptive Prompt Compression for LLM Agents**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | [繁體中文](README_zh-TW.md)

---

## Overview & Motivation

Multi-turn LLM agents routinely accumulate heterogeneous prompts mixing **natural-language policies (`NARRATIVE`)**, **tool/API JSON schemas (`SCHEMA`)**, **structured tool outputs (`DATA_INSTANCE`)**, and **executable code (`CODE`)**.

### Limitations of Existing General-Purpose Compressors (e.g., LLMLingua-2)

While general-purpose token-pruning compressors such as **LLMLingua-2** are model-agnostic and effective on long-form prose, applying them directly to multi-turn Tool-Use Agents exposes five practical bottlenecks:

| Limitation | Observed Impact in Multi-Turn Tool-Use Agents |
| :--- | :--- |
| **1. Structure-Blind Syntax Corruption** | Treats JSON schemas, API outputs, code, and policies as flat text—breaking JSON brackets/quotes, dropping required schema keys, or corrupting identifiers. |
| **2. Fixed Compression Ratio & Manual Tuning Cost** | Requires manually tuning a fixed `rate` per domain. Aggressive defaults (e.g., `rate=0.55`) collapse agent accuracy (`35.3%` Pass@1), whereas finding a safe rate per task requires costly trial-and-error. |
| **3. Token-Saving Paradox (Latency Inflation)** | Corrupted syntax and missing conditions force the agent into extra reasoning and retry turns, making end-to-end task completion **slower** than uncompressed prompts—even at matched `-15%` compression (`445.6 s` vs. `370.0 s` raw). |
| **4. High CPU Latency & GPU VRAM Contention** | Compressing 1,513 → 755 tokens takes `5.153 s` on CPU vs. `0.312 s` on GPU. Running on GPU competes for VRAM with local LLMs; running on CPU incurs prohibitive overhead (`1,705.3 s` across 150 tasks). |
| **5. Special-Symbol Tokenization Artifacts** | Flat subword/punctuation pruning introduces formatting defects around brackets, colons, delimiters, and indentation. |

---

## Method: Hybrid Fast-Path + Zero-VRAM ONNX Int8 Routing

**PromptPrism** (`v3.0_clean_universal_core`) refracts mixed agent prompts into four semantic bands—like a prism—and applies modality-specific compression with **zero GPU VRAM usage** and **zero manual ratio tuning**:

1. **Hybrid Fast-Path + Neural Slow-Path**:
   - **Rule Fast-Path**: Clean, parseable structured payloads (e.g., standard JSON tool responses) bypass neural inference and undergo lossless structural compaction in milliseconds.
   - **Neural Slow-Path (CPU ONNX Int8)**: Heterogeneous or unstructured prompts are segmented by a fine-tuned `bert-base-chinese` BIO token classifier dynamically quantized to Int8 (`~97.7 MB`, **0 MB GPU VRAM**), jointly predicting modality boundaries and token-level salience.
2. **Structure-Preserving Modality Routing**:
   - **`CODE`** → **100% lossless preservation** (protects AST syntax, indentation, and identifiers).
   - **`SCHEMA`** → Losslessly transformed from verbose JSON/YAML Schema into compact **TypeScript DSL** interface signatures.
   - **`DATA_INSTANCE`** → Flat 1NF homogeneous record lists are converted into compact **CSV** matrices; nested JSON payloads are serialized as minimal valid JSON.
   - **`NARRATIVE`** → Pruned using a four-tier POS prior fused with neural salience:
     $$I = \lambda \cdot S_{\text{neural}} + (1 - \lambda) \cdot w_{\text{POS}}$$
     Default profile `calibrated_60_40` (threshold-coupled 60/40) uses $\lambda = 0.35$, $w_{\text{POS}} = (1.00, 0.60, 0.40, 0.00)$, token threshold $= 0.35$, and clause threshold $= 0.38$.

```mermaid
flowchart LR
    P["Mixed Agent Prompt"] --> R{"Clean JSON / Table?"}
    R -- "Yes (Fast-Path)" --> D["DATA_INSTANCE\n1NF -> CSV / Compact JSON"]
    R -- "No (Slow-Path)" --> T["ONNX Int8 Boundary Tagger\n(Pure CPU, 0 MB VRAM)"]
    T --> C["CODE\n100% Lossless Preservation"]
    T --> S["SCHEMA\nJSON Schema -> TypeScript DSL"]
    T --> D
    T --> N["NARRATIVE\nPOS Prior + Neural Salience Pruning"]
    C --> O["Reconstructed Compact Prompt"]
    S --> O
    D --> O
    N --> O
```

---

## Experimental Results

> **Evaluation Environment**: Local Ollama `qwen27b-iq4:latest` on RTX 4000 (20 GB) + RTX 2080 Ti (12 GB), 96 GB RAM. PromptPrism runs **100% on CPU (0 MB VRAM)**; equal-ratio LLMLingua-2 (`rate=0.85`) runs on GPU.

### 1. Boundary Tagger Refactoring & Isolated 4-Modality Benchmarks (3,700 Samples)

Early prototypes trained primarily on AI-generated synthetic samples suffered from severe overfitting on real-world bilingual inputs. We rebuilt the boundary tagger training corpus using **12,500 real-world open-source bilingual samples**:

| Modality | Samples | Open-Source Sources | ZH : EN Ratio |
| :--- | :---: | :--- | :---: |
| **CODE** | 3,000 | CodeAlpaca-20k (1,500) + CPython Standard Library (1,500) | 15 : 85 |
| **SCHEMA** | 2,500 | OpenBMB ToolBench (2,500) | 45 : 55 |
| **DATA** | 3,000 | Salesforce WikiSQL (3,000) | 10 : 90 |
| **NARRATIVE** | 4,000 | Taiwan Civil & Criminal Law (1,000) + ToolBench (1,000) + Awesome ChatGPT Prompts (2,000) | 55 : 45 |

Evaluated on **3,700 strictly isolated real-world benchmark samples** (zero source overlap with training data), comparing the legacy synthetic-trained tagger (**Old**) against the refactored corpus tagger (**New**):

| Modality & Benchmark | Metric 1 (Strict Valid / Clean Pass) | Metric 2 (Recovered Valid / Purity) | Metric 3 (Structure Retention / Anti-Code) | CPU P50 Latency (EN / Bilingual) |
| :--- | :---: | :---: | :---: | :---: |
| **CODE** (HumanEval 164 + MBPP 836) | Old: 95% / 13% → **New: 86% / 85%** | Old: 96% / 96% → **New: 95% / 96%** | Old: 96% / 96% → **New: 95% / 96%** (`def` AST) | 27.1 / 31.3 ms |
| **SCHEMA** (UC Berkeley BFCL, 1,000) | Old: 0% / 0% → **New: 88% / 92%** | Old: 1% / 0% → **New: 99% / 98%** | Old: 1% / 0% → **New: 99% / 98%** (Required Keys) | 57.5 / 76.7 ms |
| **DATA** (Stanford WTQ, 1,000) | Old: 0% / 0% → **New: 82% / 89%** | Old: 0% / 0% → **New: 97% / 98%** | Old: 0% / 0% → **New: 91% / 92%** (Headers) | 39.9 / 42.3 ms |
| **NARRATIVE** (MeetingBank 500 + VCSUM 200) | Old: 0% / 4% → **New: 95.2% / 95%** | Old: 0% / 92.2% → **New: 99.4% / 99.7%** | Old: 0% / 99% → **New: 100% / 100%** (Anti-Code) | 48.3 / 261.3 ms |

- **Metric Definitions**: *Strict Valid* tests raw model-predicted spans directly via `ast.parse()` / `json.loads()` / `pd.read_csv(sep="|")`; *Recovered Valid* applies lightweight bracket/indentation/delimiter normalization; *Clean Pass* checks 100% zero false-structure alarms on pure prose; *Anti-Code* tests resistance to prose keywords like `class`, `import`, `return`, `for`.
- On an additional **800-sample multi-modal A/B validation set**, strict Entity F1 jumped from `5.64%` → **`97.22%`** and token accuracy from `65.22%` → **`99.97%`** ([full A/B report](results/onnx_tagger/old_vs_new_ab_report.txt)).

| CODE (HumanEval + MBPP) | SCHEMA (Berkeley BFCL) |
| :---: | :---: |
| ![CODE Benchmark](results/figures/onnx_1_code_benchmark.png) | ![SCHEMA Benchmark](results/figures/onnx_2_schema_benchmark.png) |

| DATA (Stanford WTQ) | NARRATIVE (MeetingBank + VCSUM) |
| :---: | :---: |
| ![DATA Benchmark](results/figures/onnx_3_data_benchmark.png) | ![NARRATIVE Benchmark](results/figures/onnx_4_narrative_benchmark.png) |

---

### 2. Multi-Turn Agent Evaluation on τ²-bench (Fair Equal-Ratio Comparison, 150 Tasks)

To ensure a **strictly fair comparison**, our primary evaluation aligns LLMLingua-2's compression budget (`rate=0.85`, global `-15.0%`, running on GPU) with **PromptPrism's automatic, zero-tuning compression** (`optimal_80_20`, global `-15.1%`, running on pure CPU) across all 150 τ²-bench tasks (50 Retail / 50 Airline / 50 Telecom, scored strictly by final database state):

| Strategy (Matched ~-15% Budget) | Overall Pass@1 | Retail / Airline / Telecom | Tool Hit Rate | Valid Tool Calls | Context Reduction | Avg Latency / Task | Compressor Overhead (150 tasks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | 61.3% (92/150) | 68% / 74% / 42% | 82.9% | **99.3%** | 0.0% | 370.0 s | 0.0 s |
| **LLMLingua-2 (`rate=0.85`, GPU)** | **62.7% (94/150)** | 66% / **80%** / 42% | **85.4%** | 98.9% | -15.0% | 445.6 s (+20.4%) | 376.8 s (GPU) |
| **PromptPrism (`optimal_80_20`, Pure CPU)** | **62.7% (94/150)** | **70%** / 74% / **44%** | 84.1% | 98.8% | **-15.1%** | **385.3 s (-13.5% vs LLMLingua-2)** | **95.7 s (0 MB VRAM)** |

#### Common-Success Intersection Analysis (70 Shared Tasks)

To eliminate bias from early task failures or trivial tool loops, we further isolate the **70 tasks solved successfully by all three methods** (`Raw ∩ LLMLingua-2 r=0.85 ∩ PromptPrism`: 19 Retail, 32 Airline, 19 Telecom):

| Strategy (70 Shared Tasks) | Retail Latency | Airline Latency | Telecom Latency | Overall Avg Latency | Shared Context Reduction | Win Rate vs. LLMLingua-2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | 259.8 s | 351.0 s | 286.6 s | 308.8 s | 0.0% | — |
| **LLMLingua-2 (`rate=0.85`, GPU)** | 333.7 s | 490.4 s (+39.7%) | 368.6 s (+28.6%) | 414.8 s (+34.3%) | -14.6% | — |
| **PromptPrism (`optimal_80_20`, Pure CPU)** | **279.4 s** | **371.5 s** | **299.1 s** | **326.8 s (-21.2% / -88.0 s)** | **-15.1%** | **74.3%** |

| Equal-Ratio Pass@1 Success Rate | Domain-Adaptive Compression Ratio |
| :---: | :---: |
| ![Success Rate](results/figures/tau2_equal_1_success_rate.png) | ![Compression Ratio](results/figures/tau2_equal_2_compression_ratio.png) |

| Full 150-Task End-to-End Latency | 70-Task Common-Success Intersection Latency |
| :---: | :---: |
| ![End-to-End Latency](results/figures/tau2_equal_3_latency.png) | ![Intersection Latency](results/figures/tau2_equal_4_intersection_latency.png) |

#### Why PromptPrism's Compression Ratio Adapts Across Domains
- **Retail (`-22.8%` overall)**: Static policy compresses `-12.2%`, while multi-indented product/order JSON tool outputs compact losslessly by **`-30.8%`**, outperforming LLMLingua-2's `-19.3%` with 100% valid JSON.
- **Airline (`-14.4%` overall)**: Static fare/baggage policy compresses `-12.9%` alongside `-16.0%` lossless flight/reservation JSON compaction.
- **Telecom (`-8.2%` overall)**: A dense ~23k-char troubleshooting manual (`-8.9%` static) paired with already-compact Python object strings (`0.0%` dynamic). PromptPrism recognizes high information density and avoids damaging diagnostic fields—whereas fixed-rate pruning over-prunes (`-11.7%`) and inflates shared-task latency to `368.6 s` (`+28.6%`).

> **Note on Unequal Default-Rate Sensitivity (`LLMLingua-2 rate=0.55`, `-40.9%`)**: When LLMLingua-2 is run at its uncalibrated default `rate=0.55` without per-domain tuning, Pass@1 collapses to **`35.3%` (53/150)** (Retail drops to `22.0%`), average latency spikes to **`575.2 s`** (Retail `+108.8%` due to broken JSON retry loops averaging 18.3 turns), and on the 46-task common-success intersection it still takes **`417.1 s`** vs. PromptPrism's **`316.1 s`** (`-24.2%`). Because compression budgets differ (`-40.9%` vs. `-15.1%`), this result is reported separately as evidence of **fixed-rate fragility**, rather than as an equal-budget comparison. Full CSV tables are available in [`results/tau2_qwen27b_iq4/`](results/tau2_qwen27b_iq4/).

---

### 3. Compression Overhead: Pure CPU Fast-Path + ONNX Int8 Slow-Path

| Compressor | Hardware | 150-Task Total Overhead | Mean / Median per Task | Speedup vs. Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **LLMLingua-2 (CPU)** | CPU | 1,705.33 s | 11.37 s / 8.00 s | 17.8× slower |
| **LLMLingua-2 (GPU)** | GPU (VRAM) | 376.79 s | 2.51 s / 1.95 s | 3.9× slower |
| **PromptPrism (`optimal_80_20`)** | **Pure CPU (0 MB VRAM)** | **95.70 s** | **0.64 s / 0.008 s** | **Fastest (1.0×)** |

Even in the **Telecom domain—where 100% of dynamic tool outputs are Python object strings that MUST execute the full ONNX Int8 neural slow-path** (excluding cached `task00` policy)—PromptPrism on pure CPU remains **3.5× faster than LLMLingua-2 on GPU** and **11.5× faster than LLMLingua-2 on CPU**:

| Domain / Slice | PromptPrism (Pure CPU) | LLMLingua-2 (GPU) | LLMLingua-2 (CPU) | Routing Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **Retail (`task01–49`)** | Med `0.004 s` / Avg `0.004 s` | — | — | Policy cached + 100% JSON fast-path |
| **Airline (`task01–49`)** | Med `0.003 s` / Avg `0.911 s` | — | — | ~50% fast-path / ~50% slow-path |
| **Telecom (`task01–49`, 100% ONNX)** | **Med `0.493 s` / Avg `0.685 s`** | Med `1.731 s` / Avg `1.943 s` | Med `5.684 s` / Avg `6.645 s` | **3.5× faster than GPU, 11.5× faster than CPU** |
| **Telecom (All 50 tasks incl. policy)** | **Total `44.76 s` (Med `0.508 s`)** | Total `97.17 s` (Med `1.732 s`) | Total `342.12 s` (Med `5.845 s`) | **2.2× faster than GPU, 7.6× faster than CPU** |

![Compressor Overhead](results/figures/tau2_compressor_overhead.png)

---

### 4. Ablation Study: POS Prior Weights & Threshold Coupling

We evaluate how the four-tier POS prior weights $w_{\text{POS}}$ interact with token/clause deletion thresholds ($\lambda = 0.35$, so POS contributes $1 - \lambda = 0.65$):

| Profile | Pass@1 (150 tasks) | Retail / Airline / Telecom | Context Reduction | Noun Score Floor ($0.65 \cdot w_{\text{noun}}$) | Adverb Ceiling ($0.65 \cdot w_{\text{adv}} + 0.35$) | Thresholds (Token / Clause) | Protects All Nouns? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`optimal_80_20` (Polarized)** | 62.7% (94/150) | 70% / 74% / 44% | -15.1% | `0.52` | `0.48` | `0.45 / 0.48` | Yes (`0.52 > 0.48`) |
| **`calibrated_60_40` (Threshold-Coupled)** | 65.3% (98/150) | 70% / 82% / 44% | -14.9% | `0.39` | `0.61` | `0.35 / 0.38` | Yes (`0.39 > 0.38`) |
| **`uncalibrated_60_40` (Fixed Threshold)** | 43.3% (65/150) | 76% / 26% / 28% | -57.5% | `0.39` | `0.61` | `0.45 / 0.48` | **No (`0.39 < 0.45`)** |

**Key Finding**: Diffing the actual compressed prompts reveals that `optimal_80_20` and `calibrated_60_40` produce **nearly identical text** (Retail is 100% identical; Airline and Telecom differ by only a single line)—meaning the `62.7%` vs. `65.3%` gap reflects LLM sampling variance rather than a structural shift, because both configurations mathematically guarantee strict noun protection (`floor > clause_threshold`). By contrast, lowering POS contrast without recalibrating thresholds (`uncalibrated_60_40`) pushes content nouns below the deletion cutoff, causing destructive `-57.5%` pruning and collapsing Airline/Telecom accuracy to `26%` / `28%`.

![POS Ablation](results/figures/tau2_ablation_pos_weights.png)

---

## Repository Structure

```text
PromptPrism/
├── src/
│   └── prompt_prism/
│       ├── api.py                   # High-level 1-line API (compress / PromptPrism / CLI)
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
│   ├── figures/                     # Publication-grade 300 DPI benchmark figures
│   ├── tau2_qwen27b_iq4/            # τ²-bench summary CSVs & reports
│   └── onnx_tagger/                 # ONNX tagger summary CSVs & A/B report
├── docs/
│   └── data_sources.md              # Dataset & benchmark provenance notes
├── environment.yml                  # Default Anaconda environment (portable)
├── environment.workstation.yml      # Exact Windows CUDA 12.1 Anaconda lock snapshot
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

# Exact Windows CUDA 12.1 workstation lock snapshot:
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

### 1. One-Line Python API (Simplest)

```python
import prompt_prism

prompt = """Please inspect the sensor payload and call the tool if needed.
{"name": "alert_node", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}
[{"id": "N1", "temp": -4.2}, {"id": "N2", "temp": -18.5}]
"""

# Directly returns the compressed string
compact = prompt_prism.compress(prompt)
print(compact)

# Optional: inspect compression ratio, latency, and detected blocks
res = prompt_prism.compress(prompt, return_stats=True)
print(res.summary())
```

### 2. Callable Object, Multi-Turn Agent Messages & Files

```python
from prompt_prism import PromptPrism

prism = PromptPrism()  # Default: calibrated_60_40, auto-loads CPU ONNX Int8 model

# Call directly like a function
compact = prism("Your heterogeneous prompt...")

# Compress OpenAI / Ollama multi-turn agent messages (system & tool roles by default)
compact_messages = prism.compress_messages(messages)

# Extract & compress documents directly (PDF / DOCX / ODT / XLSX / TXT / JSON)
compact_doc = prism.compress_file("benchmarks/sample_docs/ToolBench_真實API契約與調度基準.txt")
```

### 3. Command-Line Interface (CLI)

After `pip install -e .`, you can invoke `prompt-prism` (or `python -m prompt_prism`) directly:

```bash
# Compress inline text with stats
prompt-prism "Your long prompt..." --stats

# Compress a file
prompt-prism --file benchmarks/sample_docs/ToolBench_真實API契約與調度基準.txt --stats

# Run standalone demo
python benchmarks/quickstart_demo.py
```

---

## Reproducing Benchmarks

### τ²-bench Unified 5-Group Evaluation

1. Install [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) in the same Anaconda environment.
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

## Positioning & Future Work

PromptPrism does **not** pursue extreme lossy compression ratios at the expense of agent reliability. Instead, it addresses the structural, tuning, and hardware limitations of general-purpose prompt compressors in multi-turn Tool-Use Agent settings through a **zero-tuning, zero-syntax-corruption, pure-CPU routed compression** framework.

**Planned Future Directions**:
- Benchmarking across additional open- and closed-weight LLM backbones of varying sizes.
- Direct comparison against domain-specific SOTA compressors (code, schema, and table-specialized methods).
- Scaling evaluation to larger multi-turn agent benchmarks with broader sample sizes.

---

## License

This project is released under the [MIT License](LICENSE). Third-party benchmark datasets and evaluation frameworks referenced in this repository (e.g., τ²-bench, BFCL, HumanEval, MBPP, WikiTableQuestions, MeetingBank, LongBench-VCSUM, LLMLingua-2) remain subject to their respective licenses.
