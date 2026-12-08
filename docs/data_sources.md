# Data Sources & Benchmark Provenance

This document records the external data sources used to construct the four-modality boundary tagging pools (`CODE`, `SCHEMA`, `DATA_INSTANCE`, `NARRATIVE`) and evaluation benchmarks.

## Training Data Pools (`training/data_prep/` & `training/tagger/`)

| Modality | Source | URL | Notes |
| :--- | :--- | :--- | :--- |
| **NARRATIVE (Law / zh-TW)** | 全國法規資料庫（刑法等實務條文） | https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=C0000001 | Extracted via `training/data_prep/extract_law_pdf_to_narrative.py` |
| **NARRATIVE (Agent Prompts)** | Awesome ChatGPT Prompts (`prompts.chat`) | https://github.com/f/prompts.chat | Agent task instructions & system prompts |
| **SCHEMA & NARRATIVE** | OpenBMB ToolBench | https://github.com/OpenBMB/ToolBench/blob/master/README_ZH.md | Tool API schemas & multi-turn instructions (`extract_toolbench_schema.py`, `inject_chinese_to_schema.py`) |
| **DATA_INSTANCE** | Salesforce WikiSQL | https://github.com/salesforce/WikiSQL | Tabular records converted to Markdown / CSV / TSV / JSON (`extract_wikisql_data.py`, `build_data_dataset.py`) |
| **CODE** | Python standard library / CodeAlpaca / CPython & NL2Bash | https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k | Multi-syntax code snippets (`build_code_dataset.py`, `1_collect_raw_pools.py`) |

## Evaluation Benchmarks (`benchmarks/`)

- **Multi-Turn Agent Benchmark**: [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench) (Retail / Airline / Telecom)
- **CODE Tagger**: HumanEval + MBPP
- **SCHEMA Tagger**: Berkeley Function Calling Leaderboard (BFCL)
- **DATA Tagger**: Stanford WikiTableQuestions (WTQ)
- **NARRATIVE Tagger**: MeetingBank + VCSUM
