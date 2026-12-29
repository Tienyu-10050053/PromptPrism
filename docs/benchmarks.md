# PromptPrism — Full Benchmark Results & Experimental Analysis

[English](benchmarks.md) | [繁體中文](benchmarks_zh-TW.md) | [← Back to README](../README.md)

> **Evaluation Environment & Unified Metric**: Local Ollama `qwen27b-iq4:latest` on RTX 4000 (20 GB) + RTX 2080 Ti (12 GB), 96 GB RAM. PromptPrism runs **100% on CPU (0 MB VRAM)**; LLMLingua-2 runs on GPU. **All compression ratios across this repository are reported strictly in real LLM BPE tokens (`tiktoken:cl100k_base`)**, rather than raw character counts.

## Table of Contents
1. [ONNX Int8 Boundary Tagger: Training Corpus & 3,700 Isolated Benchmarks](#1-onnx-int8-boundary-tagger-training-corpus--isolated-4-modality-benchmarks-3700-samples)
2. [τ²-bench Multi-Turn Agent Evaluation & 71-Task Shared Intersection](#2-multi-turn-agent-evaluation-on-τ²-bench-150-tasks-real-token-metric)
3. [Compression Overhead: Fast-Path + ONNX Int8 Slow-Path](#3-compression-overhead-pure-cpu-fast-path--onnx-int8-slow-path)
4. [Ablation Study: POS Prior Weights & Threshold Coupling](#4-ablation-study-pos-prior-weights--threshold-coupling)
5. [Full 10-Group Multi-Rate Sweep (0.90 → 0.20) & 3-Stage Failure Diagnostics](#5-full-multi-rate-sweep-promptprism-vs-7-llmlingua-2-ratios-090--020)
6. [Cross-Tokenizer Verification (cl100k vs. o200k) & Paired Statistical Significance](#6-cross-tokenizer-verification--paired-statistical-significance-v31-audit)
7. [Multi-Tool Schema Compression End-to-End Benchmark (UC Berkeley BFCL v3, 200 Tasks)](#7-multi-tool-schema-compression-end-to-end-benchmark-uc-berkeley-bfcl-v3-200-tasks)
8. [Reproducing Benchmarks & Training](#8-reproducing-benchmarks-verification--training)

---

### 1. ONNX Int8 Boundary Tagger: Training Corpus & Isolated 4-Modality Benchmarks (3,700 Samples)

The CPU ONNX Int8 boundary tagger (`bert-base-chinese` BIO token classifier) is trained on **~12,500 real-world open-source bilingual samples** (`12,294` deduplicated samples tracked directly in [`training/tagger/data/`](../training/tagger/data/)):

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
| ![CODE Benchmark](../results/figures/onnx_1_code_benchmark.png) | ![SCHEMA Benchmark](../results/figures/onnx_2_schema_benchmark.png) |

| DATA (Stanford WTQ) | NARRATIVE (MeetingBank + VCSUM) |
| :---: | :---: |
| ![DATA Benchmark](../results/figures/onnx_3_data_benchmark.png) | ![NARRATIVE Benchmark](../results/figures/onnx_4_narrative_benchmark.png) |

---

### 2. Multi-Turn Agent Evaluation on τ²-bench (150 Tasks, Real Token Metric)

Our primary evaluation compares **PromptPrism's default zero-tuning configuration** (`calibrated_60_40`, pure CPU, **`-20.5%`** real tokens) against **Raw** and **LLMLingua-2's tuned conservative baseline** (`rate=0.85`, GPU, **`-16.1%`** real tokens) across all 150 τ²-bench tasks (50 Retail / 50 Airline / 50 Telecom, scored strictly by final database state):

| Strategy | Overall Pass@1 | Retail / Airline / Telecom | Tool Hit Rate | Valid Tool Calls | Real Token Reduction (`cl100k`) | Avg Latency / Task | Compressor Overhead (150 tasks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | 61.3% (92/150) | 68% / 74% / 42% | 82.9% | **99.3%** | `0.0%` | 370.0 s | 0.0 s |
| **LLMLingua-2 (`rate=0.85`, GPU)** | 62.7% (94/150) | 66% / 80% / 42% | **85.4%** | 98.9% | `-16.1%` | 445.6 s (+20.4%) | 376.8 s (GPU) |
| **PromptPrism (`calibrated_60_40`, Pure CPU)** | **65.3% (98/150)** | **70% / 82% / 44%** | 83.3% | 98.1% | **`-20.5%`** | **404.7 s (-9.2% vs LLMLingua-2)** | **102.3 s (0 MB VRAM)** |

#### Common-Success Intersection Analysis (71 Shared Tasks)

To eliminate bias from early task failures or trivial tool loops, we isolate the **71 tasks solved successfully by all three methods** (`Raw ∩ LLMLingua-2 r=0.85 ∩ PromptPrism calibrated_60_40`: 19 Retail, 32 Airline, 20 Telecom), measuring real `cl100k_base` tokens directly on the saved LLM `messages`:

| Strategy (71 Shared Tasks) | Retail Latency | Airline Latency | Telecom Latency | Overall Avg Latency | Shared `Sys+Tool` Token Cut | Cumulative Uncached Token Cut | Win Rate vs. LLMLingua-2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | 259.8 s | 350.7 s | 288.3 s | 308.8 s | `0.0%` (`4,272.5`) | `0.0%` (`45,646.1`) | — |
| **LLMLingua-2 (`rate=0.85`, GPU)** | 333.7 s | 472.0 s (+34.6%) | 369.9 s (+28.3%) | 406.2 s (+31.5%) | `-15.1%` (`3,627.2`) | `-6.9%` (`42,521.2`) | — |
| **PromptPrism (`calibrated_60_40`, Pure CPU)** | **280.4 s** | **377.8 s** | **293.6 s** | **328.0 s (-19.3% / -78.2 s)** | **`-19.1%` (`3,457.2`)** | **`-9.5%` (`41,323.4`)** | **74.6% (53/71)** |

| Multi-Turn Pass@1 Success Rate | Domain-Adaptive Real Token Reduction |
| :---: | :---: |
| ![Success Rate](../results/figures/tau2_equal_1_success_rate.png) | ![Compression Ratio](../results/figures/tau2_equal_2_compression_ratio.png) |

| Full 150-Task End-to-End Latency | 71-Task Common-Success Intersection Latency |
| :---: | :---: |
| ![End-to-End Latency](../results/figures/tau2_equal_3_latency.png) | ![Intersection Latency](../results/figures/tau2_equal_4_intersection_latency.png) |

#### Why PromptPrism's Real Token Reduction Adapts Across Domains
- **Retail (`-29.7%` real tokens)**: Static policy compresses `-13.3%`, while multi-indented product/order JSON tool outputs compact losslessly by **`-37.4%`**, beating both LLMLingua-2 `r=0.85` (`-17.4%`) and `r=0.75` (`-24.8%`) with 100% valid JSON.
- **Airline (`-20.6%` real tokens)**: Static fare/baggage policy compresses `-17.3%` alongside **`-24.5%`** lossless flight/reservation JSON compaction, boosting Airline Pass@1 to **`82.0%` (41/50)**.
- **Telecom (`-11.1%` real tokens)**: A dense troubleshooting manual (`-11.8%` static) paired with already-compact Python object strings (`-1.5%` dynamic). PromptPrism recognizes high information density and avoids damaging diagnostic fields—whereas fixed-rate `r=0.85` cuts `-14.3%` and inflates shared-task latency to `369.9 s` (`+28.3%`).

> **Note on Default-Rate Sensitivity (`LLMLingua-2 rate=0.55`, `-42.4%` tokens)**: Running LLMLingua-2 at an uncalibrated default `rate=0.55` collapses Pass@1 to **`35.3%` (53/150)** (Retail `22.0%`), spikes average latency to **`575.2 s`** (Retail `+108.8%` due to broken JSON retry loops averaging 18.3 turns), and on the 46-task shared intersection still takes **`417.1 s`** vs. PromptPrism's **`330.8 s`** (`-20.7%`). Full CSV tables are available in [`results/tau2_qwen27b_iq4/`](../results/tau2_qwen27b_iq4/).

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

![Compressor Overhead](../results/figures/tau2_compressor_overhead.png)

---

### 4. Ablation Studies: POS Weights, Threshold Coupling & Neural Component Necessity

#### 4.1 POS Prior Weights & Threshold Coupling

We evaluate how the four-tier POS prior weights $w_{\text{POS}}$ interact with token/clause deletion thresholds ($\lambda = 0.35$, so POS contributes $1 - \lambda = 0.65$):

| Profile | Pass@1 (150 tasks) | Retail / Airline / Telecom | Real Token Reduction (`cl100k`) | Noun Score Floor ($0.65 \cdot w_{\text{noun}}$) | Adverb Ceiling ($0.65 \cdot w_{\text{adv}} + 0.35$) | Thresholds (Token / Clause) | Protects All Nouns? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`calibrated_60_40` (Default, Coupled)** | **65.3% (98/150)** | **70% / 82% / 44%** | `-20.5%` | `0.39` | `0.61` | `0.35 / 0.38` | Yes (`0.39 > 0.38`) |
| **`optimal_80_20` (Polarized)** | 62.7% (94/150) | 70% / 74% / 44% | `-20.6%` | `0.52` | `0.48` | `0.45 / 0.48` | Yes (`0.52 > 0.48`) |
| **`uncalibrated_60_40` (Fixed Threshold)** | 43.3% (65/150) | 76% / 26% / 28% | `-50.5%` | `0.39` | `0.61` | `0.45 / 0.48` | **No (`0.39 < 0.45`)** |

**Key Finding**: Diffing the actual compressed prompts reveals that `optimal_80_20` and `calibrated_60_40` produce **nearly identical text** (Retail is 100% identical; Airline and Telecom differ by only a single line)—meaning the `62.7%` vs. `65.3%` gap reflects LLM sampling variance rather than a structural shift, because both configurations mathematically guarantee strict noun protection (`floor > clause_threshold`). By contrast, lowering POS contrast without recalibrating thresholds (`uncalibrated_60_40`) pushes content nouns below the deletion cutoff, causing destructive `-50.5%` token pruning and collapsing Airline/Telecom accuracy to `26%` / `28%`.

![POS Ablation](../results/figures/tau2_ablation_pos_weights.png)

#### 4.2 Neural Component Necessity: `Rule-Only` (`use_neural=False`) vs. `Rule + ONNX Int8`

To verify why the `~97.7 MB` CPU ONNX Int8 boundary tagger is necessary beyond deterministic regex/JSON parsers, we ran a two-level ablation on the RTX 4000 workstation:

**(a) End-to-End τ²-bench Ablation (150 Tasks, `calibrated_60_40` Profile)** — full report in [`ablation_rule_only_report.txt`](../results/tau2_qwen27b_iq4/ablation_rule_only_report.txt) and [`ablation_rule_only.csv`](../results/tau2_qwen27b_iq4/ablation_rule_only.csv):

| Domain | Raw | `Rule-Only` (`use_neural=False`) | **`Rule + ONNX` (`calibrated_60_40`)** | Δ (`Rule+ONNX` vs. `Rule-Only`) |
| :--- | :---: | :---: | :---: | :---: |
| **Retail (50)** *(100% standard JSON)* | 68.0% (34) | 70.0% (35) \| `-28.7%` \| `259.9 s` | **70.0% (35)** \| `-29.7%` \| `304.5 s` | `0.0%` *(Fast-Path handles cleanly)* |
| **Airline (50)** *(Mixed policy + JSON)* | 74.0% (37) | 78.0% (39) \| `-20.9%` \| `550.5 s` | **82.0% (41)** \| `-20.6%` \| `543.2 s` | **`+4.0%` (+2 tasks, `-7.3 s` faster)** |
| **Telecom (50)** *(Dense manual + Python objs)* | 42.0% (21) | 40.0% (20) \| `-11.3%` \| `342.1 s` | **44.0% (22)** \| `-11.1%` \| `366.4 s` | **`+4.0%` (`2-0` head-to-head, 0 regressions)** |
| **Overall (150 Tasks)** | 61.3% (92) | 62.7% (94) \| `-20.3%` \| `384.2 s` | **65.3% (98)** \| `-20.5%` \| `404.7 s` | **`+2.6%` (+4 tasks)** |
| **150-Task Compression Overhead** | `0.0 s` | **`1.76 s`** (`0 MB` model) | `102.3 s` (`97.7 MB`, `0 MB VRAM`) | Still `2.5×–3.7×` faster than GPU LLMLingua-2 |

**(b) Non-Standard Structured Payload Stress-Test (Pure CPU, N=60)** — full report in [`results/ablation_rule_vs_onnx/ablation_report.txt`](../results/ablation_rule_vs_onnx/ablation_report.txt):

| Non-Standard Payload Subtype (N=20 each) | Mode | Exact Structure Intact | ONNX Fallback Hit | Real Token Reduction (`cl100k`) | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Single-Quoted Python Dict Schema (`py_dict_schema`) | `Rule-Only` | `100.0%` | `0.0%` | `7.18%` *(missed)* | `3.6 ms` |
| Single-Quoted Python Dict Schema (`py_dict_schema`) | **`Rule + ONNX`** | **`100.0%`** | **`100.0%`** | **`41.98%` (+34.8 pp)** | `204.2 ms` |
| Single-Quoted Python Record List (`py_list_data`) | `Rule-Only` | `100.0%` | `0.0%` | `5.17%` *(missed)* | `3.1 ms` |
| Single-Quoted Python Record List (`py_list_data`) | **`Rule + ONNX`** | **`100.0%`** | **`100.0%`** | **`37.93%` (+32.8 pp)** | `122.1 ms` |
| Telecom-Style Custom Python Object Repr (`custom_obj_repr`) | `Rule-Only` | **`0.0%`** *(corrupted as prose)* | `0.0%` | `7.23%` *(destructive)* | `2.3 ms` |
| Telecom-Style Custom Python Object Repr (`custom_obj_repr`) | **`Rule + ONNX`** | **`100.0%`** *(verbatim protected)* | — *(protected)* | **`2.41%`** *(prose only)* | `112.9 ms` |

- **Dual-Mode Engineering Takeaway**: On clean JSON workloads (Retail), the deterministic Fast-Path alone matches full accuracy (`70.0%`) in `0.52 s` total—and even `Rule-Only` globally beats GPU LLMLingua-2 `r=0.85` latency by **`-25.1%`** (`320.9 s` vs. `428.3 s`, Wilcoxon $p = 5\times10^{-6}$). Adding the `0 MB VRAM` ONNX Int8 slow-path pushes **Airline and Telecom up `+4.0%` each** (`2-0` with zero regressions in Telecom, beating Raw `42% → 44%`) and raises non-standard payload integrity from **`0.0% → 100.0%`**.

**(c) 4-Modality Isolated `Rule-Only` vs. `Rule + ONNX` Ablation (N=200 per modality)** — full report in [`results/onnx_tagger/rule_vs_onnx_4modalities_report.txt`](../results/onnx_tagger/rule_vs_onnx_4modalities_report.txt):

| Isolated Dataset (N=200 each) | Mode | Structure Detected % | Required Keys / Headers Intact | Real Token Cut (`cl100k`) | Avg CPU ms |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `SCHEMA_BFCL_JSON` (Standard JSON) | `Rule-Only` / `Rule+ONNX` | `100.0%` / `100.0%` | `100.0%` / `100.0%` | `-49.41%` / `-49.41%` | `1.1` / `1.2` |
| `SCHEMA_BFCL_PyRepr` (Python `repr`) | `Rule-Only` → **`Rule+ONNX`** | `0.0%` → **`100.0%`** | `55.5%` → **`100.0%`** | `-8.42%` → **`-38.11%`** | `3.1` → `90.1` |
| `DATA_WTQ_JSON` (Standard JSON) | `Rule-Only` / `Rule+ONNX` | `100.0%` / `100.0%` | `100.0%` / `100.0%` | `-51.85%` / `-51.85%` | `1.4` / `1.4` |
| `DATA_WTQ_PyRepr` (Python `repr`) | `Rule-Only` → **`Rule+ONNX`** | `0.0%` → **`99.5%`** | `85.5%` → **`99.5%`** | `-2.09%` → **`-43.68%`** | `4.7` → `126.9` |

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

![10-Group Pareto Frontier](../results/figures/tau2_sweep_1_pareto_frontier.png)

![Inverted-U Latency and 3-Stage Failure Breakdown](../results/figures/tau2_sweep_2_latency_and_failure.png)

![Pure CPU vs All GPU Sweep Overhead](../results/figures/tau2_sweep_3_overhead_all_rates.png)

---

### 6. Cross-Tokenizer Verification & Paired Statistical Significance (v3.1 Audit)

To confirm that real token savings generalize across modern BPE tokenizers, we audited all **150 saved τ²-bench trajectories** under both `tiktoken:cl100k_base` (GPT-4 / Qwen-family class) and `o200k_base` (GPT-4o / o1 class; full audit in [`results/tau2_qwen27b_iq4/tau2_real_token_audit.csv`](../results/tau2_qwen27b_iq4/tau2_real_token_audit.csv) and [`all_groups_token_reduction.csv`](../results/tau2_qwen27b_iq4/all_groups_token_reduction.csv)):

| Domain (PromptPrism `calibrated_60_40`, 150 Tasks) | Static Policy Cut (`cl100k`) | Dynamic Tool Output Cut (`cl100k`) | **End-to-End Token Cut (`cl100k`)** | **Cross-Check (`o200k`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Retail** (50) | `-13.3%` | **`-37.4%`** | **`-29.7%`** | **`-29.1%`** |
| **Airline** (50) | `-17.3%` | **`-24.5%`** | **`-20.6%`** | **`-20.8%`** |
| **Telecom** (50) | `-11.8%` | `-1.5%` *(conservative protection)* | **`-11.1%`** | **`-10.9%`** |
| **Overall (150)** | `-13.5%` | **`-28.8%`** | **`-20.5%`** | **`-19.3%`** |

#### Paired Statistical Significance (N = 150 Tasks, Exact McNemar's Test, 10,000× Bootstrap 95% CI & Wilcoxon Latency)

Full 14-group table (including fine-grained calibration rates `0.84 / 0.82 / 0.80 / 0.79`) is stored in [`results/tau2_qwen27b_iq4/statistical_significance.csv`](../results/tau2_qwen27b_iq4/statistical_significance.csv):

| Comparison vs. PromptPrism (`calibrated_60_40`, `65.3%`, `-20.5%`) | Baseline Pass@1 (95% CI) | ΔPass@1 (95% CI) | McNemar Exact $p$ | Shared-Success Latency Δ (Wilcoxon $p$) |
| :--- | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | `61.3% [53.3, 68.7]` | `+4.0% [-2.7, +10.7]` | `0.3269` *(non-inferior)* | `+4.8% (n=82, p=0.4751, n.s.)` |
| **PromptPrism (`optimal_80_20`, `-20.6%`)** | `62.7% [54.7, 70.0]` | `+2.7% [-1.3, +6.7]` | `0.3438` *(equivalent)* | `+5.6% (n=91, p=0.1013, n.s.)` |
| **Ablation (`uncalibrated_60_40`, `-50.5%`)** | `43.3% [35.3, 51.3]` | **`+22.0% [+13.3, +30.7]`** | **`6e-6 (***)`** | `-4.8% (n=55, p=0.5188)` |
| **Ablation (`rule_only`, `-20.3%`, `0 MB`)** | `62.7% [54.7, 70.0]` | `+2.7% [-4.7, +10.0]` | `0.5847` *(Telecom `2-0`)* | `+4.9% (n=81, p=0.1018, n.s.)` |
| **LLMLingua-2 `r=0.85` (`-16.1%`)** | `62.7% [54.7, 70.0]` | `+2.7% [-4.7, +10.0]` | `0.6076` *(n.s.)* | **`-18.4% (n=79, p=6e-6 ***)`** |
| **LLMLingua-2 `r=0.82`** | `52.7% [44.7, 60.7]` | **`+12.7% [+5.3, +20.7]`** | **`0.0026 (**)`** | `-8.5% (n=70, p=0.0959)` |
| **LLMLingua-2 `r=0.75` (`-24.6%`)** | `49.3% [41.3, 57.3]` | **`+16.0% [+8.7, +23.3]`** | **`7e-5 (***)`** | **`-15.9% (n=68, p=0.0131 *)`** |
| **LLMLingua-2 `r=0.55 → 0.20` (`-42.4% → -79.7%`)** | `35.3% → 19.3%` | **`+30.0% → +46.0%`** | **`< 1e-6 (***)`** | **`-20.6% (p < 0.05)`** |

- **Statistical Takeaway**: Against **Raw**, PromptPrism achieves **formal non-inferiority** on Pass@1 (`95% CI lower bound = -2.7%`) with **no statistically significant latency overhead** (`p = 0.4751`) while saving **`-20.5%` real tokens**. Against **LLMLingua-2**, it delivers **deeper real token savings AND highly significant latency speedup vs. `r=0.85` (`-18.4%`, $p = 6 \times 10^{-6}$)**, and **statistically significant Pass@1 dominance across every ratio $r \le 0.82$ ($p < 0.01$ to $p < 10^{-6}$)**.

---

### 7. Multi-Tool Schema Compression End-to-End Benchmark (UC Berkeley BFCL v3, 200 Tasks)

To evaluate PromptPrism's **`SCHEMA → TypeScript DSL`** compiler and **ONNX Int8 neural fallback** under schema-heavy multi-tool disambiguation, we benchmarked all **200 official UC Berkeley `BFCL_v3_multiple` tasks** on `qwen27b-iq4:latest` (`temperature=0`, `think=False`), graded strictly against official BFCL `possible_answer` AST specifications (full CSVs in [`results/bfcl_qwen27b-iq4_latest/`](../results/bfcl_qwen27b-iq4_latest/)):

| Strategy (BFCL v3 `multiple`, N=200) | Valid JSON | FuncName Acc | **Strict AST Acc** | **Schema Token Cut (`cl100k` / `o200k`)** | **Total Prompt Cut** | Comp Overhead | **Avg E2E Latency** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`raw` (Verbose JSON)** | `100.0%` | `99.0%` | `95.0%` | `0.0%` / `0.0%` | `0.0%` | `0.0 ms` | `3.21 s` |
| **`json_minify` (Whitespace Only)** | `98.5%` | `97.5%` | `93.0%` | `-37.2%` / `-37.0%` | `-29.5%` | `0.1 ms` | `2.77 s` |
| **`llmlingua2_r085` (GPU)** | `100.0%` | `48.0%` | **`45.5%`** | `-22.6%` / `-22.7%` | `-18.1%` | `980.4 ms` | `4.04 s` |
| **`llmlingua2_r055` (GPU)** | `100.0%` | `45.5%` | **`40.0%`** | `-43.8%` / `-43.8%` | `-35.0%` | `68.5 ms` | `3.18 s` |
| **`promptprism` (Pure CPU → TS DSL)** | **`100.0%`** | **`98.5%`** | **`94.5%`** | **`-56.2%` / `-56.1%`** | **`-44.4%`** | **`9.6 ms`** | **`2.97 s` (-7.4% vs Raw)** |
| **`rule_only_pyrepr` (`use_neural=False`)** | `99.5%` | `79.5%` | **`74.5%`** | `-6.8%` / `-6.6%` | `-4.8%` | `8.8 ms` | `3.00 s` |
| **`promptprism_pyrepr` (`Rule + ONNX`)** | **`100.0%`** | **`98.5%`** | **`94.5%`** | **`-44.1%` / `-44.1%`** | **`-32.9%`** | `644.9 ms` | `3.61 s` |

#### Paired Statistical Significance on BFCL v3 (N = 200, [`bfcl_statistical_significance.csv`](../results/bfcl_qwen27b-iq4_latest/bfcl_statistical_significance.csv))

| Comparison | ΔStrict AST (95% CI) | Head-to-Head (`n10` / `n01`) | McNemar Exact $p$ | E2E Latency Δ (Wilcoxon $p$) |
| :--- | :---: | :---: | :---: | :---: |
| **`promptprism` vs. `raw`** | `-0.5% [-1.5, +0.0]` | `0 / 1` *(only 1 diff!)* | `1.000` *(lossless)* | **`-7.4% (p = 1.03e-16 ***)`** |
| **`promptprism` vs. `json_minify`** | `+1.5% [-0.5, +4.0]` | `4 / 1` | `0.375` *(+19.0 pp deeper cut)* | `+7.4% (p = 2.48e-14)` |
| **`promptprism` vs. `llmlingua2_r085`** | **`+49.0% [+42.0, +56.0]`** | **`99 / 1`** | **`1.59e-28 (***)`** | **`-26.5% (p = 3.75e-10 ***)`** |
| **`promptprism` vs. `llmlingua2_r055`** | **`+54.5% [+47.5, +61.5]`** | **`110 / 1`** | **`8.63e-32 (***)`** | **`-6.6% (p = 3.71e-4 ***)`** |
| **`promptprism_pyrepr` vs. `rule_only_pyrepr`** | **`+20.0% [+14.0, +26.0]`** | **`42 / 2`** | **`1.13e-10 (***)`** | `+20.3% (+37.4 pp deeper cut)` |

![BFCL v3 Multi-Tool Schema Compression & ONNX Ablation](../results/figures/bfcl_schema_compression_benchmark.png)

---

### 8. Reproducing Benchmarks, Verification & Training

```bash
conda activate PromptPrism

# 1. Unit tests, real tokenizer evaluation & Rule-Only vs. Rule+ONNX CPU ablations
python tests/test_v31_fixes.py
python benchmarks/evaluate_token_metrics.py
python benchmarks/ablation_rule_vs_onnx.py
python benchmarks/onnx_tagger/compare_rule_vs_onnx_4modalities.py --max-per-mod 200

# 2. BFCL v3 multi-tool schema benchmark (200 tasks) & figure generation
python benchmarks/bfcl/run_bfcl_schema_benchmark.py --groups raw json_minify llmlingua2_r085 llmlingua2_r055 promptprism rule_only_pyrepr promptprism_pyrepr --categories multiple --tasks 200 --model qwen27b-iq4:latest
python benchmarks/bfcl/plot_bfcl_charts.py

# 3. τ²-bench smoke test & full evaluation harnesses
python benchmarks/tau2/run_unified_5groups.py --groups calibrated_60_40 --domains retail --tasks 1 --model qwen27b-iq4:latest
python benchmarks/tau2/run_unified_5groups.py --groups main3 --model qwen27b-iq4:latest
python benchmarks/tau2/run_unified_5groups.py --groups ablation2 --model qwen27b-iq4:latest
python benchmarks/tau2/run_unified_5groups.py --groups rule_only --model qwen27b-iq4:latest
python benchmarks/tau2/run_llmlingua2_rate_sweep.py --model qwen27b-iq4:latest

# 4. Regenerate all 8 τ²-bench publication figures from tracked summary CSVs
python benchmarks/tau2/plot_rate_sweep_charts.py

# 5. Retrain & export ONNX Int8 boundary tagger from tracked training pools (12,294 samples)
python training/tagger/2_build_dataset.py
python training/tagger/3_train.py
python training/tagger/5_export_onnx.py
```
