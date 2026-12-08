# Pretrained ONNX Boundary Tagger (`prompt_boundary_tagger`)

This directory contains the quantized CPU Int8 boundary tagger (`bert-base-chinese` BIO token classifier) used by `PromptPrism`.

Because `model_int8.onnx` is ~97.7 MB, it is tracked via **Git LFS** so cloning this repository pulls the ready-to-run inference weights automatically.

## Included Files

```text
models/prompt_boundary_tagger/
├── config.json
├── model_int8.onnx        (~97.7 MB, tracked via Git LFS)
├── tokenizer.json
└── tokenizer_config.json
```

> **Note:** You can override the model location at runtime by setting `PROMPT_TAGGER_MODEL_DIR=/path/to/prompt_boundary_tagger`.

## Fetching Model Weights After Clone

Make sure [Git LFS](https://git-lfs.com/) is installed before cloning (or pull weights afterwards):

```bash
git lfs install
git lfs pull
```

## Retraining and Re-exporting Locally

To retrain and re-quantize the ONNX tagger from scratch using the pipeline in [`training/tagger/`](../../training/tagger/):

```bash
conda activate PromptPrism
python training/tagger/1_collect_raw_pools.py
python training/tagger/2_build_dataset.py
python training/tagger/3_train.py
python training/tagger/5_export_onnx.py
```

If `model_int8.onnx` is absent (for example, if cloned without Git LFS), `compress_prompt_adaptive()` automatically falls back to its built-in **Heuristic Fallback** mode without crashing.
