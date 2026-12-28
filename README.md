# PromptPrism

**Structure-Aware Adaptive Prompt Compression for LLM Agents — Zero VRAM, Zero Tuning**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | [繁體中文](README_zh-TW.md) | [Full Benchmark Data](docs/benchmarks.md)

---

## Why PromptPrism?

Multi-turn Tool-Use Agents mix **natural-language policies (`NARRATIVE`)**, **API schemas (`SCHEMA`)**, **JSON tool outputs (`DATA_INSTANCE`)**, and **code (`CODE`)**. General-purpose token pruners (e.g., **LLMLingua-2**) treat prompts as flat text—breaking JSON/schema syntax, requiring manual per-domain `rate` tuning, inflating end-to-end latency via retry loops, and consuming GPU VRAM.

**PromptPrism** refracts mixed prompts into four semantic bands and compresses each modality safely on **pure CPU (`0 MB VRAM`)** with **zero manual ratio tuning**:

- **Higher Accuracy at Deeper Token Cuts**: **`65.3%` Pass@1 (#1)** on 150-task τ²-bench while cutting **`-20.5%` real BPE tokens** (`cl100k_base`)—outperforming uncompressed Raw (`61.3%`) and **every single LLMLingua-2 rate (`0.90 → 0.20`)**.
- **Domain-Adaptive Automatically**: Compresses JSON-heavy **Retail** by **`-29.7%`** (`70%` Pass@1 vs. LLMLingua-2 `r=0.75`'s `46%` at `-24.8%`) while conservatively protecting dense **Telecom** manuals (`-11.1%`).
- **2.5×–3.7× Faster Than GPU Baselines on Pure CPU**: `102.3 s` total compression overhead across 150 tasks (`0 MB VRAM`) vs. `260.7–376.8 s` on GPU (`1,705.3 s` on CPU, **`16.7×` faster**).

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

> **Want the complete experimental breakdown?** See **[`docs/benchmarks.md`](docs/benchmarks.md)** for:
> - All **10-group sweep results** (`0.90 → 0.20`) & **3-stage failure diagnostics**
> - **71-task common-success intersection** (`-19.3%` latency, `74.6%` win rate vs. `r=0.85`)
> - **3,700-sample isolated 4-modality ONNX benchmarks** (HumanEval/MBPP, BFCL, WTQ, MeetingBank/VCSUM)
> - **POS weight & threshold ablation study**, **cross-tokenizer verification (`o200k_base`)**, and **paired statistical significance** (`McNemar`, `Bootstrap 95% CI`, `Wilcoxon`)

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
├── src/prompt_prism/    # Core v3.1 compressor, API, real token counter & loaders
├── models/              # Pretrained CPU ONNX Int8 boundary tagger (~97.7 MB, Git LFS)
├── benchmarks/          # Quickstart demo, token evaluator, τ²-bench & ONNX benchmark harnesses
├── training/            # Curated 12,294-sample bilingual pools & BERT -> ONNX Int8 pipeline
├── results/             # Publication figures (300 DPI) & tracked CSV summaries / statistical audits
├── scripts/             # One-command Conda/Mamba & Ollama setup scripts (Linux / WSL2 / DGX)
├── tests/               # Automated v3.1 unit tests (ONNX fallback, salience alignment, token metrics)
└── docs/                # Detailed benchmarks, deployment guide & dataset provenance (EN / zh-TW)
```

---

## License

Released under the [MIT License](LICENSE). Third-party benchmark datasets and evaluation frameworks remain subject to their respective licenses.
