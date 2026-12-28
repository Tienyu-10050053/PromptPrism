# 資料集來源與評測基準溯源說明

[English](data_sources.md) | [繁體中文](data_sources_zh-TW.md)

本文件記錄 PromptPrism 四大模態邊界分類器（`CODE`、`SCHEMA`、`DATA_INSTANCE`、`NARRATIVE`）所使用之開源訓練語料來源，以及完全隔離（訓練與測試來源零重疊）之公開評測基準。

---

## 1. 訓練資料特徵池（`training/tagger/data/` 與 `training/data_prep/`）

清洗去重後的雙語精選訓練池（共 **12,294 筆**，約 5.5 MB）已直接收錄於 [`training/tagger/data/`](../training/tagger/data/)，Clone 專案後即可直接從 `python training/tagger/2_build_dataset.py` 開始重訓，無須重新下載數 GB 原始資料包：

| 特徵池檔案 | 精選樣本數 | 公開資料來源 | 來源網址 | 前處理腳本 |
| :--- | :---: | :--- | :--- | :--- |
| `CODE.jsonl` | 2,794 筆 | CodeAlpaca-20k ＋ CPython 官方標準庫 | https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k | `build_code_dataset.py` |
| `SCHEMA.jsonl` | 2,500 筆 | OpenBMB ToolBench（含雙語描述增強） | https://github.com/OpenBMB/ToolBench/blob/master/README_ZH.md | `extract_toolbench_schema.py`、`inject_chinese_to_schema.py` |
| `DATA.jsonl` | 3,000 筆 | Salesforce WikiSQL（轉為 Markdown / CSV / TSV / JSON） | https://github.com/salesforce/WikiSQL | `extract_wikisql_data.py`、`build_data_dataset.py` |
| `NARRATIVE.jsonl` | 4,000 筆 | 全國法規資料庫民法/刑法（1,000）＋ ToolBench（1,000）＋ Awesome ChatGPT Prompts（2,000） | https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=C0000001 <br> https://github.com/f/prompts.chat | `extract_law_pdf_to_narrative.py`、`build_narrative_dataset.py`、`translate_narrative_pool.py`、`convert_s2t_narrative.py` |

---

## 2. 完全隔離之公開評測基準（`benchmarks/`）

以下所有評測基準皆與訓練資料來源 100% 隔離：

- **多輪 Tool-Use Agent 基準（150 題）**：[sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)（電商 Retail 50 題 / 航空 Airline 50 題 / 電信 Telecom 50 題，嚴格比對最終資料庫狀態）
- **CODE 程式碼標註基準（1,000 題）**：OpenAI HumanEval（164 題）＋ Google MBPP（836 題）
- **SCHEMA 工具規格基準（1,000 題）**：UC Berkeley Function Calling Leaderboard（BFCL）
- **DATA 數據表格基準（1,000 題）**：Stanford WikiTableQuestions（WTQ）
- **NARRATIVE 純散文基準（700 題）**：Microsoft MeetingBank（英文 500 題）＋ 清華 LongBench-VCSUM（中文 200 題）
