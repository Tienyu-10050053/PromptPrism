# Pretrained ONNX Boundary Tagger (`prompt_boundary_tagger`)

This directory contains the dynamically quantized CPU Int8 boundary tagger (`bert-base-chinese` 7-class BIO token classifier: `O`, `B/I-CODE`, `B/I-SCHEMA`, `B/I-DATA`) used by **PromptPrism (`v3.1`)**.

In the `v3.1` compression pipeline, this single shared backbone (~97.7 MB, **0 MB GPU VRAM**) serves two roles:
1. **Four-Modality Boundary Routing & Fallback**: Protects unfenced `CODE` blocks and rescues non-standard / semi-structured `SCHEMA` & `DATA` spans (via lightweight recovery or verbatim lossless protection) when deterministic parsers skip them.
2. **Per-Character Structural Boundary Salience**: Computes $S_{\text{neural}} = 1 - P(O)$ with exact character-level alignment preserved through narrative pre-cleaning, protecting code/key/parameter-like tokens embedded inside prose.

Because `model_int8.onnx` is ~97.7 MB, it is tracked via **Git LFS** and is pulled automatically by `bash scripts/setup_env.sh`.

## Included Files

```text
models/prompt_boundary_tagger/
├── config.json
├── model_int8.onnx        (~97.7 MB, tracked via Git LFS)
├── tokenizer.json
└── tokenizer_config.json
```

> **Note:** Override the model directory at runtime via `PROMPT_TAGGER_MODEL_DIR=/path/to/prompt_boundary_tagger`.

## Fetching Model Weights Manually

If you cloned the repository without running `bash scripts/setup_env.sh`:

```bash
git lfs install
git lfs pull
```

## Retraining and Re-exporting Locally

The curated bilingual training pools (`12,294` samples) are tracked directly in [`training/tagger/data/`](../../training/tagger/data/), so you can retrain and re-quantize immediately on any Linux / WSL2 / NVIDIA DGX machine:

```bash
conda activate PromptPrism
python training/tagger/2_build_dataset.py
python training/tagger/3_train.py
python training/tagger/5_export_onnx.py
```

*(Run `python training/tagger/1_collect_raw_pools.py` only if rebuilding raw pools from external datasets.)*

If `model_int8.onnx` is absent (e.g., cloned without Git LFS), `compress_prompt_adaptive()` automatically falls back to its built-in **Heuristic Fallback** mode without crashing.
