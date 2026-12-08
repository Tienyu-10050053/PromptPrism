# Local LLM Model Setup (`qwen27b-iq4:latest` via Ollama)

[English](ollama_setup.md) | [繁體中文](ollama_setup_zh-TW.md)

The τ²-bench experiments in PromptPrism use a custom local Ollama model (`qwen27b-iq4:latest`) built from the Unsloth GGUF quantization of **Qwen3.8-27B** with a 16K context window and deterministic decoding (`temperature 0`). Because `qwen27b-iq4` is a locally created Ollama model rather than a public Ollama Hub tag, follow the steps below to reproduce the exact evaluation setup.

---

## 1. Windows Native vs. WSL2 — Which Should You Use?

- **Windows Native Ollama (Recommended if only using Ollama)**: Lowest overhead, native multi-GPU CUDA support, no cross-subsystem networking required.
- **WSL2 + Ollama (Optional)**: Useful if you also run Linux-only serving engines such as **vLLM** alongside Ollama, or prefer managing models in Ubuntu while running PromptPrism in Windows Anaconda.
  - Reference WSL2 installation guide: https://pcion123.github.io/2026/03/21/wsl-install/

---

## 2. Download the GGUF Weights

Download `Qwen3.8-27B-UD-IQ4_XS.gguf` (used in the main τ²-bench benchmark) from Hugging Face (`unsloth/Qwen3.8-27B-GGUF`):

```bash
mkdir -p ~/runLLM && cd ~/runLLM

# Main benchmark model (IQ4_XS, recommended)
wget -c https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ4_XS.gguf

# Optional lighter quantizations (for lower-VRAM GPUs)
# wget -c https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ3_XXS.gguf
# wget -c https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ2_XXS.gguf
```

> On Windows PowerShell without `wget`, you can download the file directly in a browser or via `curl.exe -L -C - -O <URL>`.

---

## 3. Create the `qwen27b-iq4` Ollama Model

Create a `Modelfile_iq4` in the same directory as the `.gguf` file (`num_ctx 16384` prevents context truncation during multi-turn τ²-bench dialogues; `temperature 0` ensures reproducible tool calling):

```bash
cat << 'EOF' > Modelfile_iq4
FROM ./Qwen3.8-27B-UD-IQ4_XS.gguf
PARAMETER num_ctx 16384
PARAMETER temperature 0
EOF

ollama create qwen27b-iq4 -f Modelfile_iq4
```

Verify the model runs and inspect token generation speed:

```bash
ollama run qwen27b-iq4:latest --verbose
# Unload from VRAM when finished:
ollama stop qwen27b-iq4
```

*(For optional lighter variants `qwen27b-iq3` / `qwen27b-iq2`, replace the `FROM` filename and adjust `PARAMETER num_ctx` as needed, e.g. `4096` or `16384`.)*

---

## 4. Serving Ollama from WSL2 to Windows

If Ollama runs inside **WSL2 Ubuntu** while PromptPrism runs in **Windows Anaconda**, bind Ollama to `0.0.0.0` so Windows can connect via `http://localhost:11434`:

```bash
# Inside WSL2 Ubuntu:
OLLAMA_HOST=0.0.0.0 ollama serve
```

Monitor GPU utilization & VRAM inside WSL2:

```bash
watch -n 1 nvidia-smi
```

Then on Windows Anaconda, run the benchmark against `http://localhost:11434` (the default `OLLAMA_HOST`):

```powershell
conda activate PromptPrism
python benchmarks/tau2/run_unified_5groups.py --groups main3 --model qwen27b-iq4:latest
```
