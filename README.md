# PromptPrism

**Structure-Aware Adaptive Prompt Compression for LLM Agents — Zero VRAM, Zero Tuning**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | [繁體中文](README_zh-TW.md) | [Full Benchmark Data](docs/benchmarks.md)

---

## Why PromptPrism?

Multi-turn Tool-Use Agents mix **natural-language policies (`NARRATIVE`)**, **API schemas (`SCHEMA`)**, **JSON tool outputs (`DATA_INSTANCE`)**, and **code (`CODE`)**. General-purpose token pruners (e.g., **LLMLingua-2**) treat prompts as flat text—breaking JSON/schema syntax, requiring manual per-domain `rate` tuning, inflating end-to-end latency via retry loops, and consuming GPU VRAM.

**PromptPrism** refracts mixed prompts into four semantic bands and compresses each modality safely on **pure CPU (`0 MB VRAM`)** with **zero manual ratio tuning**:

- **Higher Accuracy at Deeper Token Cuts (τ²-bench)**: **`65.3%` Pass@1 (#1)** on 150-task multi-turn τ²-bench while cutting **`-20.5%` real BPE tokens** (`cl100k_base`)—outperforming Raw (`61.3%`) and **every LLMLingua-2 rate (`0.90 → 0.20`)**.
- **-56.2% Schema Tokens & 7.4% Faster E2E (BFCL v3)**: On 200 UC Berkeley BFCL multi-tool tasks, compiling JSON Schemas to TypeScript DSL cuts **`-56.2%` schema tokens** (`+19.0 pp` deeper than `JSON Minify`) with **lossless `94.5%` Strict AST accuracy** (`95.0%` Raw, $p = 1.00$; vs. LLMLingua-2's `45.5%`, $p < 10^{-27}$) and **`-7.4%` faster E2E latency** ($p < 10^{-15}$). On non-standard Python `repr()` schemas, ONNX Int8 recovers **`+20.0%` Strict AST accuracy** (`94.5%` vs. `Rule-Only` `74.5%`, $p = 1.13\times 10^{-10}$) and **`+37.4 pp` deeper token savings**.
- **2.5×–3.7× Faster Than GPU Baselines on Pure CPU**: `102.3 s` total compression overhead across 150 τ²-bench tasks (`0 MB VRAM`) vs. `260.7–376.8 s` on GPU (`1,705.3 s` on CPU, **`16.7×` faster**).

---

## Headline Results (τ²-bench, 150 Multi-Turn Tasks)

> Evaluated with local Ollama `qwen27b-iq4:latest` across Retail (50), Airline (50), and Telecom (50). All compression ratios use real BPE tokens (`tiktoken:cl100k_base`).

| Strategy | Hardware | Real Token Cut (`cl100k`) | Overall Pass@1 | Retail / Airline / Telecom | Avg Latency / Task | Compressor Overhead (150) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw (Uncompressed)** | — | `0.0%` | 61.3% (92/150) | 68% / 74% / 42% | 370.0 s | 0.0 s |
| **PromptPrism (Default, Zero-Tuning)** | **Pure CPU (0 MB VRAM)** | **`-20.5%`** | **65.3% (98/150) #1** | **70% / 82% / 44%** | **404.7 s** *(71-shared: 328.0 s)* | **102.3 s** |
| LLMLingua-2 `r=0.90` (`1.11×`) | GPU | `-11.4%` | 63.3% (95/150) | 66% / 82% / 42% | 353.7 s | 260.7 s (`2.5×` slower) |
| LLMLingua-2 `r=0.85` (`1.18×`) | GPU | `-16.1%` | 62.7% (94/150) | 66% / 80% / 42% | 445.6 s *(71-shared: 406.2 s)* | 376.8 s (`3.7×` slower) |
| LLMLingua-2 `r=0.75` (`1.33×`) | GPU | `-24.6%` | 49.3% (74/150) | 46% / 60% / 42% | 454.9 s | 279.1 s (`2.7×` slower) |
| LLMLingua-2 `r=0.33` (`3.03×`) | GPU | `-65.7%` | 24.7% (37/150) | 6% / 48% / 20% | **653.8 s (+76.7%)** | 312.1 s (`3.1×` slower) |

![10-Group Pareto Frontier](results/figures/tau2_sweep_1_pareto_frontier.png)

![Pure CPU vs All GPU Sweep Overhead](results/figures/tau2_sweep_3_overhead_all_rates.png)

### Multi-Tool Schema Compression (UC Berkeley BFCL v3, 200 Tasks)

| Strategy | Strict AST Acc | FuncName Acc | Schema Token Cut (`cl100k`) | Total Prompt Cut | Avg E2E Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw (Verbose JSON)** | `95.0%` | `99.0%` | `0.0%` | `0.0%` | `3.21 s` |
| **JSON Minify (Whitespace Only)** | `93.0%` | `97.5%` | `-37.2%` | `-29.5%` | `2.77 s` |
| **LLMLingua-2 `r=0.85` / `r=0.55` (GPU)** | **`45.5%` / `40.0%`** | `48.0%` / `45.5%` | `-22.6%` / `-43.8%` | `-18.1%` / `-35.0%` | `4.04 s` / `3.18 s` |
| **PromptPrism (Pure CPU → TypeScript DSL)** | **`94.5%` ($p=1.00$ vs Raw)** | **`98.5%`** | **`-56.2%` (+19.0 pp vs Minify)** | **`-44.4%`** | **`2.97 s` (-7.4% vs Raw)** |
| `Rule-Only` (`use_neural=False`, Python `repr`) | **`74.5%`** | `79.5%` | `-6.8%` | `-4.8%` | `3.00 s` |
| **PromptPrism (`Rule+ONNX`, Python `repr`)** | **`94.5%` (+20.0%, $p=1.1\times 10^{-10}$)** | **`98.5%`** | **`-44.1%` (+37.4 pp)** | **`-32.9%`** | `3.61 s` |

![BFCL v3 Multi-Tool Schema Compression & ONNX Ablation](results/figures/bfcl_schema_compression_benchmark.png)

> **Want the complete experimental breakdown?** See **[`docs/benchmarks.md`](docs/benchmarks.md)** for:
> - Full **BFCL v3 (200 tasks)** + **τ²-bench 10-group sweep (`0.90 → 0.20`)** & **3-stage failure diagnostics**
> - **71-task common-success intersection** (`-19.3%` latency, `74.6%` win rate vs. `r=0.85`)
> - **Isolated 4-modality ONNX benchmarks** (`Rule-Only` vs. `Rule + ONNX` on MBPP, BFCL, WTQ, MeetingBank/VCSUM)
> - **POS weight & neural ablation studies**, **cross-tokenizer verification (`o200k_base`)**, and **paired statistical significance** (`McNemar`, `Bootstrap 95% CI`, `Wilcoxon`)

---

## How It Works

PromptPrism combines a **millisecond Rule Fast-Path** (for clean JSON/table tool outputs) with a **~97.7 MB CPU ONNX Int8 boundary tagger** (`bert-base-chinese` BIO classifier, `0 MB VRAM`) for heterogeneous text:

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

- **`CODE`** → 100% lossless preservation (protects AST syntax, indentation, and identifiers).
- **`SCHEMA`** → Lossless JSON/YAML Schema → compact **TypeScript DSL** signatures (with neural fallback recovery).
- **`DATA_INSTANCE`** → Flat 1NF record lists → compact **CSV**; nested objects → minimal valid JSON.
- **`NARRATIVE`** → Pruned via four-tier POS prior fused with structural boundary salience ($I = \lambda S_{\text{neural}} + (1 - \lambda) w_{\text{POS}}$).

---

## Quickstart

```python
import prompt_prism

prompt = """Please inspect the sensor payload and call the tool if needed.
{"name": "alert_node", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}
[{"id": "N1", "temp": -4.2}, {"id": "N2", "temp": -18.5}]
"""

# 1. One-line compression
compact = prompt_prism.compress(prompt)

# 2. Inspect real token savings & latency
res = prompt_prism.compress(prompt, return_stats=True)
print(res.summary())

# 3. Multi-turn OpenAI / Ollama messages & files
prism = prompt_prism.PromptPrism()
compact_messages = prism.compress_messages(messages)
compact_doc = prism.compress_file("benchmarks/sample_docs/ToolBench_真實API契約與調度基準.txt")
```

CLI usage (after `pip install -e .`):

```bash
prompt-prism "Your long prompt..." --stats
prompt-prism --file benchmarks/sample_docs/ToolBench_真實API契約與調度基準.txt --stats
python benchmarks/quickstart_demo.py
```

---

## Installation (Unified Linux / WSL2 / DGX Workflow)

PromptPrism uses a single unified Linux setup across **Native Linux**, **NVIDIA DGX / DGX Spark (`aarch64`)**, and **Windows (via WSL2 Ubuntu)**.

> **Windows users**: Install WSL2 first in Administrator PowerShell (`wsl --install -d Ubuntu-24.04`, reboot, then run the Linux steps below inside Ubuntu; keep NVIDIA driver on Windows only).

```bash
# 1. Base tools + Miniforge3 (auto-detects x86_64 / aarch64)
sudo apt update && sudo apt install -y git git-lfs curl wget zstd build-essential tmux htop nvtop
git lfs install
mkdir -p ~/runLLM && cd ~/runLLM
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
bash "Miniforge3-Linux-$(uname -m).sh" -b -p "$HOME/miniforge3"
rm -f "Miniforge3-Linux-$(uname -m).sh"
"$HOME/miniforge3/bin/conda" init bash && source ~/.bashrc

# 2. Clone & one-command environment + Git LFS ONNX weights setup
git clone https://github.com/Tienyu-10050053/PromptPrism.git
cd PromptPrism
bash scripts/setup_env.sh --with-tau2   # or --mode core for lightweight inference only
conda activate PromptPrism

# 3. (Optional, for τ²-bench) One-command Ollama + qwen27b-iq4 setup
bash scripts/setup_ollama_model.sh      # add --gpu 0 on mixed-generation multi-GPU workstations
```

---

## Documentation & Project Structure

| Resource | Description |
| :--- | :--- |
| [`docs/benchmarks.md`](docs/benchmarks.md) / [`繁體中文`](docs/benchmarks_zh-TW.md) | Complete experimental data, all 8+ figures, ONNX 3,700-sample tests, ablation, failure breakdown & statistical significance |
| [`docs/ollama_setup.md`](docs/ollama_setup.md) / [`繁體中文`](docs/ollama_setup_zh-TW.md) | Unified Linux / WSL2 / DGX Ollama deployment, GGUF quantization & GPU monitoring guide |
| [`docs/data_sources.md`](docs/data_sources.md) / [`繁體中文`](docs/data_sources_zh-TW.md) | Training corpus & isolated evaluation benchmark provenance |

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
│   ├── ablation_rule_vs_onnx.py     # Pure-CPU Rule-Only vs. Rule+ONNX ablation suite
│   ├── sample_docs/                 # Multi-format sample benchmark documents (DOCX/ODT/XLSX/TXT)
│   ├── bfcl/
│   │   ├── run_bfcl_schema_benchmark.py            # UC Berkeley BFCL v3 multi-tool end-to-end benchmark
│   │   └── plot_bfcl_charts.py                     # BFCL 300 DPI figure & paired statistical significance
│   ├── tau2/
│   │   ├── run_unified_5groups.py                  # Unified 5-group τ²-bench harness (real token reduction)
│   │   ├── run_llmlingua2_rate_sweep.py            # Multi-rate LLMLingua-2 sweep harness (0.90 -> 0.20)
│   │   ├── statistical_significance.py             # Paired McNemar, 10,000x Bootstrap 95% CI & Wilcoxon latency tests
│   │   ├── audit_real_tokens_from_trajectories.py  # Offline real-tokenizer audit on saved trajectories
│   │   ├── plot_tau2_charts.py                     # 300 DPI main & ablation bar chart generator
│   │   ├── plot_rate_sweep_charts.py               # 300 DPI publication figure generator (all 8 figures)
│   │   └── analyze_success_metrics.py
│   ├── onnx_tagger/
│   │   ├── compare_code_onnx.py                  # HumanEval + MBPP benchmark
│   │   ├── compare_schema_onnx.py                # Berkeley BFCL benchmark
│   │   ├── compare_data_onnx.py                  # Stanford WTQ benchmark
│   │   ├── compare_narrative_onnx.py             # MeetingBank + VCSUM benchmark
│   │   ├── compare_rule_vs_onnx_4modalities.py   # 4-modality Rule-Only vs. Rule+ONNX ablation
│   │   └── plot_onnx_benchmarks.py
├── models/
│   └── prompt_boundary_tagger/      # Pretrained ONNX Int8 weights (tracked via Git LFS)
├── results/
│   ├── figures/                     # Publication-grade 300 DPI benchmark figures
│   ├── token_metrics_summary.csv    # Real tokenizer (cl100k / o200k) reduction summary on policies & docs
│   ├── bfcl_qwen27b-iq4_latest/     # BFCL v3 200-task multi-tool results & paired stats
│   ├── tau2_qwen27b_iq4/            # τ²-bench summaries, rule_only ablation, real-token audit & stats
│   ├── ablation_rule_vs_onnx/       # Pure-CPU non-standard payload ablation reports
│   └── onnx_tagger/                 # ONNX tagger & 4-modality ablation summary CSVs
├── scripts/
│   ├── setup_env.sh                 # One-command Conda setup (Linux / WSL2 / NVIDIA DGX & DGX Spark ARM64)
│   └── setup_ollama_model.sh        # One-command Ollama + GGUF download + qwen27b-iq4 model builder
├── configs/
│   └── modelfiles/
│       └── Modelfile_qwen27b_iq4    # Version-controlled Ollama Modelfile (num_ctx 16384, temp 0)
├── tests/
│   └── test_v31_fixes.py            # Automated unit tests (ONNX fallback, salience alignment, token metrics)
├── docs/
│   ├── benchmarks.md                # Full experimental results, ablation, failure breakdown & stats (EN)
│   ├── benchmarks_zh-TW.md          # Full experimental results, ablation, failure breakdown & stats (zh-TW)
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

## License

Released under the [MIT License](LICENSE). Third-party benchmark datasets and evaluation frameworks remain subject to their respective licenses.
