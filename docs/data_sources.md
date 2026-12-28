# Data Sources & Benchmark Provenance

[English](data_sources.md) | [繁體中文](data_sources_zh-TW.md)

This document records the external open-source corpora used to construct the four-modality boundary tagging pools (`CODE`, `SCHEMA`, `DATA_INSTANCE`, `NARRATIVE`) and the strictly isolated evaluation benchmarks (zero source overlap between training and testing).

---

## 1. Training Data Pools (`training/tagger/data/` & `training/data_prep/`)

The curated, deduplicated bilingual pools (**12,294 samples total**, ~5.5 MB) are tracked directly in [`training/tagger/data/`](../training/tagger/data/) so the ONNX boundary tagger can be retrained immediately via `python training/tagger/2_build_dataset.py` without re-downloading raw archives:

| Pool File | Curated Samples | Source Corpora | URL | Prep Scripts |
| :--- | :---: | :--- | :--- | :--- |
| `CODE.jsonl` | 2,794 | CodeAlpaca-20k + CPython Standard Library | https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k | `build_code_dataset.py` |
| `SCHEMA.jsonl` | 2,500 | OpenBMB ToolBench (bilingual augmented) | https://github.com/OpenBMB/ToolBench/blob/master/README_ZH.md | `extract_toolbench_schema.py`, `inject_chinese_to_schema.py` |
| `DATA.jsonl` | 3,000 | Salesforce WikiSQL (Markdown / CSV / TSV / JSON) | https://github.com/salesforce/WikiSQL | `extract_wikisql_data.py`, `build_data_dataset.py` |
| `NARRATIVE.jsonl` | 4,000 | Taiwan Civil & Criminal Law (1,000) + ToolBench (1,000) + Awesome ChatGPT Prompts (2,000) | https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=C0000001 <br> https://github.com/f/prompts.chat | `extract_law_pdf_to_narrative.py`, `build_narrative_dataset.py`, `translate_narrative_pool.py`, `convert_s2t_narrative.py` |

---

## 2. Isolated Evaluation Benchmarks (`benchmarks/`)

All evaluation benchmarks below are strictly isolated from the training pools:

- **Multi-Turn Tool-Use Agent Benchmark (150 tasks)**: [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) (50 Retail / 50 Airline / 50 Telecom, scored by final database state)
- **CODE Tagger (1,000 tasks)**: OpenAI HumanEval (164) + Google MBPP (836)
- **SCHEMA Tagger (1,000 tasks)**: UC Berkeley Function Calling Leaderboard (BFCL)
- **DATA Tagger (1,000 tasks)**: Stanford WikiTableQuestions (WTQ)
- **NARRATIVE Tagger (700 tasks)**: Microsoft MeetingBank (500 EN) + Tsinghua LongBench-VCSUM (200 ZH)
