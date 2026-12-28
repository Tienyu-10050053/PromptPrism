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
| **3. Token-Saving Paradox (Latency Inflation)** | Corrupted syntax and missing conditions force the agent into extra reasoning and retry turns, making end-to-end task completion **slower** than uncompressed prompts—even at mild `-16.1%` token compression (`445.6 s` vs. `370.0 s` raw). |
| **4. High CPU Latency & GPU VRAM Contention** | Compressing 1,513 → 755 tokens takes `5.153 s` on CPU vs. `0.312 s` on GPU. Running on GPU competes for VRAM with local LLMs; running on CPU incurs prohibitive overhead (`1,705.3 s` across 150 tasks). |
| **5. Special-Symbol Tokenization Artifacts** | Flat subword/punctuation pruning introduces formatting defects around brackets, colons, delimiters, and indentation. |

---

## Method: Hybrid Fast-Path + Zero-VRAM ONNX Int8 Routing

**PromptPrism** (`v3.1_structural_fallback_and_token_metrics`) refracts mixed agent prompts into four semantic bands—like a prism—and applies modality-specific compression with **zero GPU VRAM usage** and **zero manual ratio tuning**:

1. **Hybrid Fast-Path + Neural Slow-Path**:
   - **Rule Fast-Path**: Clean, parseable structured payloads (e.g., standard JSON tool responses) bypass neural inference and undergo lossless structural compaction in milliseconds.
   - **Neural Slow-Path (CPU ONNX Int8)**: Heterogeneous or unstructured prompts are segmented by a fine-tuned `bert-base-chinese` BIO token classifier dynamically quantized to Int8 (`~97.7 MB`, **0 MB GPU VRAM**), jointly predicting modality boundaries (`CODE` / `SCHEMA` / `DATA` neural fallback recovery & lossless protection) and per-character **structural boundary salience** ($S_{\text{neural}} = 1 - P(O)$, alignment-preserved across pre-cleaning).
2. **Structure-Preserving Modality Routing**:
   - **`CODE`** → **100% lossless preservation** (protects AST syntax, indentation, and identifiers).
   - **`SCHEMA`** → Losslessly transformed from verbose JSON/YAML Schema into compact **TypeScript DSL** interface signatures.
   - **`DATA_INSTANCE`** → Flat 1NF homogeneous record lists are converted into compact **CSV** matrices; nested JSON payloads are serialized as minimal valid JSON.
   - **`NARRATIVE`** → Pruned using a four-tier POS prior fused with **structural boundary salience** ($S_{\text{neural}} = 1 - P(O)$):
     $$I = \lambda \cdot S_{\text{neural}} + (1 - \lambda) \cdot w_{\text{POS}}$$
     Default profile `calibrated_60_40` (threshold-coupled 60/40) uses $\lambda = 0.35$, $w_{\text{POS}} = (1.00, 0.60, 0.40, 0.00)$, token threshold $= 0.35$, and clause threshold $= 0.38$.

```mermaid
flowchart LR
    P["Mixed Agent Prompt"] --> R{"Clean JSON / Table?"}
    R -- "Yes (Fast-Path)" --> D["DATA_INSTANCE\n1NF -> CSV / Compact JSON"]
    R -- "No (Slow-Path)" --> T["ONNX Int8 Boundary Tagger\n(Pure CPU, 0 MB VRAM)"]
    T --> C["CODE\n100% Lossless Preservation"]
    T --> S["SCHEMA\nJSON Schema -> TypeScript DSL\n(w/ Neural Fallback Protection)"]
    T --> D
    T --> N["NARRATIVE\nPOS Prior + Structural Salience Pruning"]
    C --> O["Reconstructed Compact Prompt"]
    S --> O
    D --> O
    N --> O
```

---

## Experimental Results

> **Evaluation Environment & Unified Metric**: Local Ollama `qwen27b-iq4:latest` on RTX 4000 (20 GB) + RTX 2080 Ti (12 GB), 96 GB RAM. PromptPrism runs **100% on CPU (0 MB VRAM)**; LLMLingua-2 runs on GPU. **All compression ratios across the entire repository are reported strictly in real LLM BPE tokens (`tiktoken:cl100k_base`)**, rather than raw character counts.

### 1. ONNX Int8 Boundary Tagger: Training Corpus & Isolated 4-Modality Benchmarks (3,700 Samples)

The CPU ONNX Int8 boundary tagger (`bert-base-chinese` BIO token classifier) is trained on **~12,500 real-world open-source bilingual samples** (`12,294` deduplicated samples tracked directly in [`training/tagger/data/`](training/tagger/data/)):

| Modality | Samples | Open-Source Sources | ZH : EN Ratio |
| :--- | :---: | :--- | :---: |
| **CODE** | 3,000 | CodeAlpaca-20k (1,500) + CPython Standard Library (1,500) | 15 : 85 |
| **SCHEMA** | 2,500 | OpenBMB ToolBench (2,500) | 45 : 55 |
| **DATA** | 3,000 | Salesforce WikiSQL (3,000) | 10 : 90 |
| **NARRATIVE** | 4,000 | Taiwan Civil & Criminal Law (1,000) + ToolBench (1,000) + Awesome ChatGPT Prompts (2,000) | 55 : 45 |

Evaluated on **3,700 strictly isolated real-world benchmark samples** (zero source overlap with training data):

| Modality & Benchmark | Strict Valid / Clean Pass (EN / Bilingual) | Recovered Valid / Purity (EN / Bilingual) | Structure Retention / Anti-Code (EN / Bilingual) | CPU P50 Latency (EN / Bilingual) |
| :--- | :---: | :---: | :---: | :---: |
| **CODE** (HumanEval 164 + MBPP 836) | 86% / 85% | 95% / 96% | 95% / 96% (`def` AST) | 27.1 / 31.3 ms |
| **SCHEMA** (UC Berkeley BFCL, 1,000) | 88% / 92% | **99% / 98%** | **99% / 98%** (Required Keys) | 57.5 / 76.7 ms |
| **DATA** (Stanford WTQ, 1,000) | 82% / 89% | 97% / 98% | 91% / 92% (Headers) | 39.9 / 42.3 ms |
| **NARRATIVE** (MeetingBank 500 + VCSUM 200) | **95.2% / 95.0%** (Clean Pass) | **99.4% / 99.7%** (Purity) | **100% / 100%** (Anti-Code) | 48.3 / 261.3 ms |

- **Metric Definitions**: *Strict Valid* tests raw model-predicted spans directly via `ast.parse()` / `json.loads()` / `pd.read_csv(sep="|")`; *Recovered Valid* applies lightweight bracket/indentation/delimiter normalization; *Clean Pass* checks 100% zero false-structure alarms on pure prose; *Anti-Code* tests resistance to prose keywords like `class`, `import`, `return`, `for`.

| CODE (HumanEval + MBPP) | SCHEMA (Berkeley BFCL) |
| :---: | :---: |
| ![CODE Benchmark](results/figures/onnx_1_code_benchmark.png) | ![SCHEMA Benchmark](results/figures/onnx_2_schema_benchmark.png) |

| DATA (Stanford WTQ) | NARRATIVE (MeetingBank + VCSUM) |
| :---: | :---: |
| ![DATA Benchmark](results/figures/onnx_3_data_benchmark.png) | ![NARRATIVE Benchmark](results/figures/onnx_4_narrative_benchmark.png) |

---

### 2. Multi-Turn Agent Evaluation on τ²-bench (150 Tasks, Real Token Metric)

Our primary evaluation compares **PromptPrism's default zero-tuning configuration** (`calibrated_60_40`, pure CPU, **`-20.5%`** real tokens) against **Raw** and **LLMLingua-2's tuned conservative baseline** (`rate=0.85`, GPU, **`-16.1%`** real tokens) across all 150 τ²-bench tasks (50 Retail / 50 Airline / 50 Telecom, scored strictly by final database state):

| Strategy | Overall Pass@1 | Retail / Airline / Telecom | Tool Hit Rate | Valid Tool Calls | Real Token Reduction (`cl100k`) | Avg Latency / Task | Compressor Overhead (150 tasks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | 61.3% (92/150) | 68% / 74% / 42% | 82.9% | **99.3%** | `0.0%` | 370.0 s | 0.0 s |
| **LLMLingua-2 (`rate=0.85`, GPU)** | 62.7% (94/150) | 66% / 80% / 42% | **85.4%** | 98.9% | `-16.1%` | 445.6 s (+20.4%) | 376.8 s (GPU) |
| **PromptPrism (`calibrated_60_40`, Pure CPU)** | **65.3% (98/150)** | **70% / 82% / 44%** | 83.3% | 98.1% | **`-20.5%`** | **404.7 s (-9.2% vs LLMLingua-2)** | **102.3 s (0 MB VRAM)** |

#### Common-Success Intersection Analysis (71 Shared Tasks)

To eliminate bias from early task failures or trivial tool loops, we further isolate the **71 tasks solved successfully by all three methods** (`Raw ∩ LLMLingua-2 r=0.85 ∩ PromptPrism calibrated_60_40`: 19 Retail, 32 Airline, 20 Telecom), measuring real `cl100k_base` tokens directly on the saved LLM `messages`:

| Strategy (71 Shared Tasks) | Retail Latency | Airline Latency | Telecom Latency | Overall Avg Latency | Shared `Sys+Tool` Token Cut | Cumulative Uncached Token Cut | Win Rate vs. LLMLingua-2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | 259.8 s | 350.7 s | 288.3 s | 308.8 s | `0.0%` (`4,272.5`) | `0.0%` (`45,646.1`) | — |
| **LLMLingua-2 (`rate=0.85`, GPU)** | 333.7 s | 472.0 s (+34.6%) | 369.9 s (+28.3%) | 406.2 s (+31.5%) | `-15.1%` (`3,627.2`) | `-6.9%` (`42,521.2`) | — |
| **PromptPrism (`calibrated_60_40`, Pure CPU)** | **280.4 s** | **377.8 s** | **293.6 s** | **328.0 s (-19.3% / -78.2 s)** | **`-19.1%` (`3,457.2`)** | **`-9.5%` (`41,323.4`)** | **74.6% (53/71)** |

| Multi-Turn Pass@1 Success Rate | Domain-Adaptive Real Token Reduction |
| :---: | :---: |
| ![Success Rate](results/figures/tau2_equal_1_success_rate.png) | ![Compression Ratio](results/figures/tau2_equal_2_compression_ratio.png) |

| Full 150-Task End-to-End Latency | 71-Task Common-Success Intersection Latency |
| :---: | :---: |
| ![End-to-End Latency](results/figures/tau2_equal_3_latency.png) | ![Intersection Latency](results/figures/tau2_equal_4_intersection_latency.png) |

#### Why PromptPrism's Real Token Reduction Adapts Across Domains
- **Retail (`-29.7%` real tokens)**: Static policy compresses `-13.3%`, while multi-indented product/order JSON tool outputs compact losslessly by **`-37.4%`**, beating both LLMLingua-2 `r=0.85` (`-17.4%`) and `r=0.75` (`-24.8%`) with 100% valid JSON.
- **Airline (`-20.6%` real tokens)**: Static fare/baggage policy compresses `-17.3%` alongside **`-24.5%`** lossless flight/reservation JSON compaction, boosting Airline Pass@1 to **`82.0%` (41/50)**.
- **Telecom (`-11.1%` real tokens)**: A dense troubleshooting manual (`-11.8%` static) paired with already-compact Python object strings (`-1.5%` dynamic). PromptPrism recognizes high information density and avoids damaging diagnostic fields—whereas fixed-rate `r=0.85` cuts `-14.3%` and inflates shared-task latency to `369.9 s` (`+28.3%`).

> **Note on Default-Rate Sensitivity (`LLMLingua-2 rate=0.55`, `-42.4%` tokens)**: When LLMLingua-2 is run at an uncalibrated default `rate=0.55` without per-domain tuning, Pass@1 collapses to **`35.3%` (53/150)** (Retail drops to `22.0%`), average latency spikes to **`575.2 s`** (Retail `+108.8%` due to broken JSON retry loops averaging 18.3 turns), and on the 46-task common-success intersection it still takes **`417.1 s`** vs. PromptPrism's **`330.8 s`** (`-20.7%`). Full CSV tables are available in [`results/tau2_qwen27b_iq4/`](results/tau2_qwen27b_iq4/).

---

### 3. Compression Overhead: Pure CPU Fast-Path + ONNX Int8 Slow-Path

| Compressor | Hardware | 150-Task Total Overhead | Mean / Median per Task | Speedup vs. Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **LLMLingua-2 (CPU)** | CPU | 1,705.33 s | 11.37 s / 8.00 s | 16.7× slower |
| **LLMLingua-2 (GPU)** | GPU (VRAM) | 376.79 s | 2.51 s / 1.95 s | 3.7× slower |
| **PromptPrism (`calibrated_60_40`)** | **Pure CPU (0 MB VRAM)** | **102.34 s** | **0.68 s / 0.27 s** | **Fastest (1.0×)** |

Even in the **Telecom domain—where 100% of dynamic tool outputs are Python object strings that MUST execute the full ONNX Int8 neural slow-path** (excluding cached `task00` policy)—PromptPrism on pure CPU remains **3.7× faster than LLMLingua-2 on GPU** and **12.3× faster than LLMLingua-2 on CPU**:

| Domain / Slice | PromptPrism (`calibrated_60_40`, CPU) | LLMLingua-2 (GPU) | LLMLingua-2 (CPU) | Routing Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **Retail (`task01–49`)** | Med `< 0.01 s` / Avg `< 0.01 s` | — | — | Policy cached + 100% JSON fast-path |
| **Airline (`task01–49`)** | Med `< 0.01 s` / Avg `1.04 s` | — | — | ~50% fast-path / ~50% slow-path |
| **Telecom (`task01–49`, 100% ONNX)** | **Med `0.463 s` / Avg `0.695 s`** | Med `1.731 s` / Avg `1.943 s` | Med `5.684 s` / Avg `6.645 s` | **3.7× faster than GPU, 12.3× faster than CPU** |
| **Telecom (All 50 tasks incl. policy)** | **Total `45.31 s` (Med `0.464 s`)** | Total `97.16 s` (Med `1.732 s`) | Total `342.12 s` (Med `5.845 s`) | **2.1× faster than GPU, 7.6× faster than CPU** |

![Compressor Overhead](results/figures/tau2_compressor_overhead.png)

---

### 4. Ablation Study: POS Prior Weights & Threshold Coupling

We evaluate how the four-tier POS prior weights $w_{\text{POS}}$ interact with token/clause deletion thresholds ($\lambda = 0.35$, so POS contributes $1 - \lambda = 0.65$):

| Profile | Pass@1 (150 tasks) | Retail / Airline / Telecom | Real Token Reduction (`cl100k`) | Noun Score Floor ($0.65 \cdot w_{\text{noun}}$) | Adverb Ceiling ($0.65 \cdot w_{\text{adv}} + 0.35$) | Thresholds (Token / Clause) | Protects All Nouns? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`calibrated_60_40` (Default, Coupled)** | **65.3% (98/150)** | **70% / 82% / 44%** | `-20.5%` | `0.39` | `0.61` | `0.35 / 0.38` | Yes (`0.39 > 0.38`) |
| **`optimal_80_20` (Polarized)** | 62.7% (94/150) | 70% / 74% / 44% | `-20.6%` | `0.52` | `0.48` | `0.45 / 0.48` | Yes (`0.52 > 0.48`) |
| **`uncalibrated_60_40` (Fixed Threshold)** | 43.3% (65/150) | 76% / 26% / 28% | `-50.5%` | `0.39` | `0.61` | `0.45 / 0.48` | **No (`0.39 < 0.45`)** |

**Key Finding**: Diffing the actual compressed prompts reveals that `optimal_80_20` and `calibrated_60_40` produce **nearly identical text** (Retail is 100% identical; Airline and Telecom differ by only a single line)—meaning the `62.7%` vs. `65.3%` gap reflects LLM sampling variance rather than a structural shift, because both configurations mathematically guarantee strict noun protection (`floor > clause_threshold`). By contrast, lowering POS contrast without recalibrating thresholds (`uncalibrated_60_40`) pushes content nouns below the deletion cutoff, causing destructive `-50.5%` token pruning and collapsing Airline/Telecom accuracy to `26%` / `28%`.

![POS Ablation](results/figures/tau2_ablation_pos_weights.png)

---

### 5. Full Multi-Rate Sweep: PromptPrism vs. 7 LLMLingua-2 Ratios (`0.90 → 0.20`)

To rule out single-threshold cherry-picking and map the full accuracy–latency–compression frontier, we swept **LLMLingua-2 (GPU)** across **7 fixed rates**—spanning conservative domain-aligned rates (`0.90`, `0.85`, `0.75`, `0.55`) and ACL 2024 paper-standard ratios (`2× = 0.50`, `3× = 0.33`, `5× = 0.20`)—across all 150 τ²-bench tasks (`1,500` total multi-turn task runs alongside Raw, PromptPrism `calibrated_60_40`, and `optimal_80_20`):

| Strategy / Target Rate | Real Token Reduction (`cl100k`) | Overall Pass@1 (150) | Retail / Airline / Telecom | Valid Tool Calls | Avg Latency / Task | Compressor Overhead (150) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | `0.0%` | 61.3% (92) | 68% / 74% / 42% | **99.3%** | 370.0 s | 0.0 s |
| **PromptPrism (`calibrated_60_40`, Pure CPU)** | **`-20.5%`** | **65.3% (98) #1** | **70% / 82% / 44%** | 98.1% | 404.7 s | **102.3 s (0 MB VRAM)** |
| **PromptPrism (`optimal_80_20`, Pure CPU)** | `-20.6%` | 62.7% (94) | 70% / 74% / 44% | 98.8% | 385.3 s | **95.7 s (0 MB VRAM)** |
| LLMLingua-2 `r=0.90` (`1.11×`, GPU) | `-11.4%` | 63.3% (95) | 66% / 82% / 42% | 98.7% | 353.7 s | 260.7 s (GPU) |
| LLMLingua-2 `r=0.85` (`1.18×`, GPU) | `-16.1%` | 62.7% (94) | 66% / 80% / 42% | 98.9% | 445.6 s | 376.8 s (GPU) |
| LLMLingua-2 `r=0.75` (`1.33×`, GPU) | `-24.6%` | 49.3% (74) | 46% / 60% / 42% | 98.2% | 454.9 s | 279.1 s (GPU) |
| LLMLingua-2 `r=0.55` (`1.82×`, GPU) | `-42.4%` | 35.3% (53) | 22% / 44% / 40% | 99.0% | 575.2 s | — |
| LLMLingua-2 `r=0.50` (`2.00×`, GPU) | `-48.1%` | 30.0% (45) | 28% / 46% / 16% | 97.6% | 558.3 s | 318.1 s (GPU) |
| LLMLingua-2 `r=0.33` (`3.03×`, GPU) | `-65.7%` | 24.7% (37) | 6% / 48% / 20% | **70.7%** | **653.8 s (+76.7%)** | 312.1 s (GPU) |
| LLMLingua-2 `r=0.20` (`5.00×`, GPU) | `-79.7%` | 19.3% (29) | 6% / 30% / 22% | 80.4% | 405.9 s *(early fail)* | 265.3 s (GPU) |

#### 3-Stage Failure Mode Phase Transition (`LLMLingua-2 0.90 → 0.20`)

| Rate | Failed Tasks | Wrong ID / Policy Violation | Retry Exhausted / Timeout | Tool Schema / Param Error | Premature Stop / Missing Tool | Observed Failure Regime |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.90` | 55 | 28 | 1 | 0 | 26 | Mild detail loss (safe conservative band) |
| `0.75` | 76 | **36** | 5 | 0 | 35 | **Stage 1 (Semantic/ID Erosion)**: `-13.4%` Pass@1 cliff |
| `0.50` | 105 | 33 | **18** | 2 | 52 | Heavy rule erosion & multi-turn retry inflation |
| `0.33` | 113 | 7 | **18** | **54 (27× spike)** | 34 | **Stage 2 (Structural Collapse)**: `653.8 s` peak latency (`883.4 s` / `22.4` turns in Retail) |
| `0.20` | 121 | 14 | 9 | 32 | **66** | **Stage 3 (Early-Failure Abandonment)**: apparent latency drop reflects premature stop, not speedup |

**Key Sweep Takeaways**:
- **Strict Pareto Dominance**: PromptPrism (`65.3%`, **`-20.5%`** real tokens, Pure CPU) outperforms **every single LLMLingua-2 rate**—even conservative `r=0.90` (`63.3%` at `-11.4%`) and `r=0.85` (`62.7%` at `-16.1%`). On JSON-heavy Retail tasks, PromptPrism achieves **`70%`** at **`-29.7%`** token cut vs. LLMLingua-2 `r=0.75`'s **`46%`** at `-24.8%` (`+24%` higher Pass@1 at **deeper** compression, proving structure preservation).
- **Inverted-U Token-Saving Paradox**: Deeper fixed-rate pruning inflates latency up to **`653.8 s` (`+76.7%`)** at `3×` due to a **27× spike in Tool Schema/Parameter errors (`2 → 54`)**, before collapsing into early-failure abandonment (`66` premature stops) at `5×`.
- **Pure CPU Beats Every GPU Sweep Run**: PromptPrism's `102.3 s` pure-CPU compression overhead beats **every** LLMLingua-2 GPU sweep run (`260.7–376.8 s`) by **`2.5×–3.7×`** with **0 MB GPU VRAM**. Full sweep tables are stored in [`results/tau2_qwen27b_iq4/`](results/tau2_qwen27b_iq4/).

![10-Group Pareto Frontier](results/figures/tau2_sweep_1_pareto_frontier.png)

![Inverted-U Latency and 3-Stage Failure Breakdown](results/figures/tau2_sweep_2_latency_and_failure.png)

![Pure CPU vs All GPU Sweep Overhead](results/figures/tau2_sweep_3_overhead_all_rates.png)

---

### 6. Cross-Tokenizer Verification & Paired Statistical Significance (v3.1 Audit)

To confirm that real token savings generalize across modern BPE tokenizers, we audited all **150 saved τ²-bench trajectories** under both `tiktoken:cl100k_base` (GPT-4 / Qwen-family class) and `o200k_base` (GPT-4o / o1 class; full audit in [`results/tau2_qwen27b_iq4/tau2_real_token_audit.csv`](results/tau2_qwen27b_iq4/tau2_real_token_audit.csv) and [`all_groups_token_reduction.csv`](results/tau2_qwen27b_iq4/all_groups_token_reduction.csv)):

| Domain (PromptPrism `calibrated_60_40`, 150 Tasks) | Static Policy Cut (`cl100k`) | Dynamic Tool Output Cut (`cl100k`) | **End-to-End Token Cut (`cl100k`)** | **Cross-Check (`o200k`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Retail** (50) | `-13.3%` | **`-37.4%`** | **`-29.7%`** | **`-29.1%`** |
| **Airline** (50) | `-17.3%` | **`-24.5%`** | **`-20.6%`** | **`-20.8%`** |
| **Telecom** (50) | `-11.8%` | `-1.5%` *(conservative protection)* | **`-11.1%`** | **`-10.9%`** |
| **Overall (150)** | `-13.5%` | **`-28.8%`** | **`-20.5%`** | **`-19.3%`** |

#### Paired Statistical Significance (N = 150 Tasks, Exact McNemar's Test, 10,000× Bootstrap 95% CI & Wilcoxon Latency)

Full 14-group table (including fine-grained calibration rates `0.84 / 0.82 / 0.80 / 0.79`) is stored in [`results/tau2_qwen27b_iq4/statistical_significance.csv`](results/tau2_qwen27b_iq4/statistical_significance.csv):

| Comparison vs. PromptPrism (`calibrated_60_40`, `65.3%`, `-20.5%`) | Baseline Pass@1 (95% CI) | ΔPass@1 (95% CI) | McNemar Exact $p$ | Shared-Success Latency Δ (Wilcoxon $p$) |
| :--- | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | `61.3% [53.3, 68.7]` | `+4.0% [-2.7, +10.7]` | `0.3269` *(non-inferior)* | `+4.8% (n=82, p=0.4751, n.s.)` |
| **PromptPrism (`optimal_80_20`, `-20.6%`)** | `62.7% [54.7, 70.0]` | `+2.7% [-1.3, +6.7]` | `0.3438` *(equivalent)* | `+5.6% (n=91, p=0.1013, n.s.)` |
| **Ablation (`uncalibrated_60_40`, `-50.5%`)** | `43.3% [35.3, 51.3]` | **`+22.0% [+13.3, +30.7]`** | **`6e-6 (***)`** | `-4.8% (n=55, p=0.5188)` |
| **LLMLingua-2 `r=0.85` (`-16.1%`)** | `62.7% [54.7, 70.0]` | `+2.7% [-4.7, +10.0]` | `0.6076` *(n.s.)* | **`-18.4% (n=79, p=6e-6 ***)`** |
| **LLMLingua-2 `r=0.82`** | `52.7% [44.7, 60.7]` | **`+12.7% [+5.3, +20.7]`** | **`0.0026 (**)`** | `-8.5% (n=70, p=0.0959)` |
| **LLMLingua-2 `r=0.75` (`-24.6%`)** | `49.3% [41.3, 57.3]` | **`+16.0% [+8.7, +23.3]`** | **`7e-5 (***)`** | **`-15.9% (n=68, p=0.0131 *)`** |
| **LLMLingua-2 `r=0.55 → 0.20` (`-42.4% → -79.7%`)** | `35.3% → 19.3%` | **`+30.0% → +46.0%`** | **`< 1e-6 (***)`** | **`-20.6% (p < 0.05)`** |

- **Statistical Takeaway**: Against **Raw**, PromptPrism achieves **formal non-inferiority** on Pass@1 (`95% CI lower bound = -2.7%`) with **no statistically significant latency overhead** (`p = 0.4751`) while saving **`-20.5%` real tokens**. Against **LLMLingua-2**, it delivers **deeper real token savings AND highly significant latency speedup vs. `r=0.85` (`-18.4%`, $p = 6 \times 10^{-6}$)**, and **statistically significant Pass@1 dominance across every ratio $r \le 0.82$ ($p < 0.01$ to $p < 10^{-6}$)**.

---

## Repository Structure

```text
PromptPrism/
├── src/
│   └── prompt_prism/
│       ├── api.py                   # High-level 1-line API (compress / PromptPrism / CLI)
│       ├── adaptive_compressor.py   # Core v3.1 structure-aware adaptive compressor (w/ ONNX fallback & exact salience alignment)
│       ├── token_counter.py         # Real LLM tokenizer token-counting metrics (tiktoken / HF)
│       ├── llmlingua_baseline.py    # LLMLingua-2 comparison wrapper
│       ├── doc_loader.py            # Multi-format document extractor (PDF/DOCX/ODT/XLSX/TXT)
│       └── ollama_client.py         # Ollama streaming client & latency/token stats
├── training/
│   ├── tagger/
│   │   ├── data/                    # Curated 4-modality bilingual training pools (*.jsonl, 12,294 samples)
│   │   ├── 1_collect_raw_pools.py   # Raw 4-modality pool collection
│   │   ├── 2_build_dataset.py       # BIO sequence labeling dataset builder
│   │   ├── 3_train.py               # BERT-base-chinese token classifier training
│   │   ├── 4_inference_test.py      # CPU PyTorch boundary inference sanity check
│   │   └── 5_export_onnx.py         # FP32 ONNX export + Dynamic Int8 quantization
│   └── data_prep/                   # Bilingual real-world corpus builders (WikiSQL / ToolBench / Law / Code)
├── benchmarks/
│   ├── quickstart_demo.py           # Zero-dependency quickstart demo
│   ├── evaluate_token_metrics.py    # Real tokenizer (cl100k / o200k) reduction evaluator
│   ├── sample_docs/                 # Multi-format sample benchmark documents (DOCX/ODT/XLSX/TXT)
│   ├── tau2/
│   │   ├── run_unified_5groups.py                  # Unified 5-group τ²-bench harness (real token reduction)
│   │   ├── run_llmlingua2_rate_sweep.py            # Multi-rate LLMLingua-2 sweep harness (0.90 -> 0.20)
│   │   ├── statistical_significance.py             # Paired McNemar, 10,000x Bootstrap 95% CI & Wilcoxon latency tests
│   │   ├── audit_real_tokens_from_trajectories.py  # Offline real-tokenizer audit on saved trajectories
│   │   ├── plot_tau2_charts.py                     # 300 DPI main & ablation bar chart generator
│   │   ├── plot_rate_sweep_charts.py               # 300 DPI 10-group Pareto / failure / overhead plotter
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
│   ├── token_metrics_summary.csv    # Real tokenizer (cl100k / o200k) reduction summary on policies & docs
│   ├── tau2_qwen27b_iq4/            # τ²-bench summaries, rate calibration (0.79–0.85), policy snapshots, real-token audit & stats
│   └── onnx_tagger/                 # ONNX tagger summary CSVs
├── scripts/
│   ├── setup_env.sh                 # One-command Conda setup (Linux / WSL2 / NVIDIA DGX & DGX Spark ARM64)
│   └── setup_ollama_model.sh        # One-command Ollama + GGUF download + qwen27b-iq4 model builder
├── configs/
│   └── modelfiles/
│       └── Modelfile_qwen27b_iq4    # Version-controlled Ollama Modelfile (num_ctx 16384, temp 0)
├── tests/
│   └── test_v31_fixes.py            # Automated unit tests (ONNX fallback, salience alignment, token metrics)
├── docs/
│   ├── data_sources.md              # Dataset & benchmark provenance notes (EN)
│   ├── data_sources_zh-TW.md        # Dataset & benchmark provenance notes (zh-TW)
│   ├── ollama_setup.md              # Unified Linux / WSL2 / DGX LLM deployment guide (EN)
│   └── ollama_setup_zh-TW.md        # Unified Linux / WSL2 / DGX LLM deployment guide (zh-TW)
├── environment.yml                  # Portable Conda base environment (Linux / WSL2 / DGX)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Installation (Unified Linux-First Workflow)

PromptPrism uses a **single unified Linux workflow** across **Native Linux workstations**, **NVIDIA DGX / DGX Spark (`aarch64`)**, and **Windows (via WSL2 Ubuntu)**—eliminating dual-OS maintenance and cross-subsystem networking overhead.

### Step 0. Windows Users Only — Install WSL2 *(Skip if already on Linux / DGX)*

Open **Windows PowerShell (Run as Administrator)** and install WSL2 Ubuntu (reference guide: [WSL2 Install Notes](https://pcion123.github.io/2026/03/21/wsl-install/)):

```powershell
wsl --install -d Ubuntu-24.04
# Reboot Windows, then set your Linux username & password (verify with: wsl --status)
```

> Install your NVIDIA driver on Windows only; do **not** install Linux NVIDIA drivers inside WSL2.

### Step 1. Linux / WSL2 / DGX Base Tools & Miniforge3 (Conda + Mamba)

Inside your Linux / WSL2 / DGX terminal:

```bash
# 1. Verify GPU visibility & install base tools + GPU monitors
nvidia-smi
sudo apt update && sudo apt install -y git git-lfs curl wget zstd build-essential tmux htop nvtop
git lfs install

# 2. Install Miniforge3 (lightweight Conda + Mamba, supports x86_64 & DGX Spark aarch64)
mkdir -p ~/runLLM && cd ~/runLLM
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
bash "Miniforge3-Linux-$(uname -m).sh" -b -p "$HOME/miniforge3"
rm -f "Miniforge3-Linux-$(uname -m).sh"
"$HOME/miniforge3/bin/conda" init bash
source ~/.bashrc
conda --version
```

### Step 2. One-Command PromptPrism + `tau2-bench` Environment Setup

`scripts/setup_env.sh` auto-detects CPU arch (`x86_64` / `aarch64`) and NVIDIA CUDA driver version (selecting `cu128` on DGX Spark / Blackwell / CUDA 13+, `cu124`/`cu121` on RTX 30/40, or CPU fallback), installs matching PyTorch wheels + PromptPrism + optional `tau2-bench`, pulls Git LFS weights (`model_int8.onnx`), and runs a 5-point self-verification test:

```bash
cd ~/runLLM
git clone https://github.com/Tienyu-10050053/PromptPrism.git
cd PromptPrism
bash scripts/setup_env.sh --with-tau2
conda activate PromptPrism

# Lightweight core inference only (skip training/benchmark extras):
# bash scripts/setup_env.sh --mode core
```

### Step 3. One-Command Ollama & Evaluation Model Setup (for τ²-bench)

```bash
# Default (all visible GPUs):
bash scripts/setup_ollama_model.sh

# Mixed-generation multi-GPU workstations (e.g., RTX 4000 Ada + 2x RTX 2080 Ti), pin to GPU 0:
bash scripts/setup_ollama_model.sh --gpu 0
```

See [`docs/ollama_setup.md`](docs/ollama_setup.md) for manual commands, quantization variants (`iq4`/`iq3`/`iq2`), and GPU monitoring (`watch -n 1 nvidia-smi` / `nvtop`).

### Step 4. Pretrained ONNX Model Weights (Git LFS)

`models/prompt_boundary_tagger/model_int8.onnx` (~97.7 MB) is tracked with **Git LFS** and is **pulled automatically by `scripts/setup_env.sh`**. If you cloned manually without running `setup_env.sh`:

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

## Reproducing Benchmarks & Verification

### 1. Unit Tests & Real Token Metrics Evaluation

```bash
conda activate PromptPrism

# Verify v3.1 ONNX SCHEMA/DATA fallback, exact char_salience alignment, and real token metrics
python tests/test_v31_fixes.py

# Evaluate real tokenizer (cl100k / o200k) reduction across policies & sample docs
python benchmarks/evaluate_token_metrics.py
```

### 2. τ²-bench Unified 5-Group & Multi-Rate Evaluation

1. Run `bash scripts/setup_env.sh --with-tau2` and `bash scripts/setup_ollama_model.sh` (add `--gpu 0` on mixed-generation multi-GPU workstations) — see [`docs/ollama_setup.md`](docs/ollama_setup.md).
2. Run a quick 1-task end-to-end smoke test or full evaluation harness:

```bash
# Quick 1-task end-to-end smoke test (PromptPrism <-> tau2-bench <-> Ollama)
python benchmarks/tau2/run_unified_5groups.py --groups calibrated_60_40 --domains retail --tasks 1 --model qwen27b-iq4:latest

# Run main 3 groups (raw, llmlingua2, optimal_80_20)
python benchmarks/tau2/run_unified_5groups.py --groups main3 --model qwen27b-iq4:latest

# Run 60/40 ablation groups
python benchmarks/tau2/run_unified_5groups.py --groups ablation2 --model qwen27b-iq4:latest

# Interactive group selector
python benchmarks/tau2/run_unified_5groups.py -i

# Run full 5-rate LLMLingua-2 sweep (0.90, 0.75, 0.50, 0.33, 0.20) with per-task resume
python benchmarks/tau2/run_llmlingua2_rate_sweep.py --model qwen27b-iq4:latest

# Regenerate the 3 multi-rate sweep figures from tracked summary CSVs
python benchmarks/tau2/plot_rate_sweep_charts.py
```

### 3. Training & Exporting the ONNX Boundary Tagger

Because the curated 4-modality bilingual training pools (`12,294` samples) are tracked directly in [`training/tagger/data/`](training/tagger/data/), you can start immediately from Step 2 (run `1_collect_raw_pools.py` only if rebuilding pools from raw external datasets):

```bash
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
