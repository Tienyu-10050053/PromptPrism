# PromptPrism — 完整實驗數據與詳細分析

[English](benchmarks.md) | [繁體中文](benchmarks_zh-TW.md) | [← 返回主頁 README](../README_zh-TW.md)

> **實驗環境與統一指標口徑**：本地 Ollama `qwen27b-iq4:latest`；硬體為 RTX 4000 (20 GB) + RTX 2080 Ti (12 GB) + 96 GB RAM。PromptPrism 全程於 **純 CPU（0 MB VRAM）** 執行；LLMLingua-2 於 GPU 執行。**本專案全數壓縮率皆統一以真實 LLM BPE Tokenizer（`tiktoken:cl100k_base`）計數為準**，不再採用無計費意義之字元長度（`len()`）。

## 目錄
1. [ONNX Int8 邊界分類器：訓練語料與 3,700 題隔離評測](#1-onnx-int8-邊界分類器訓練語料與四大模態隔離評測3700-題)
2. [τ²-bench 端到端評測與 71 題共同成功交集分析](#2-τ²-bench-多輪-agent-端到端評測150-題真實-token-統一口徑)
3. [壓縮器計算開銷拆解（快慢路徑與 100% ONNX 電信場域）](#3-壓縮器計算成本對比時間與顯存)
4. [消融實驗：詞性先驗權重（POS）與門檻連動驗證](#4-消融實驗詞性先驗權重pos-weights與門檻連動驗證)
5. [LLMLingua-2 全倍率掃描（0.90 → 0.20）與三階段失敗診斷](#5-llmlingua-2-全倍率掃描對比090--020共-10-組策略)
6. [跨 Tokenizer 覆核（cl100k vs. o200k）與配對統計顯著性檢定](#6-跨-tokenizer-驗證與配對統計顯著性檢定v31-嚴謹驗證)
7. [多工具 Schema 壓縮端到端評測（UC Berkeley BFCL v3，200 題）](#7-多工具-schema-壓縮端到端評測uc-berkeley-bfcl-v3200-題)
8. [完整評測與訓練重現指令](#8-重現評測驗證與訓練)

---

### 1. ONNX Int8 邊界分類器：訓練語料與四大模態隔離評測（3,700 題）

純 CPU ONNX Int8 邊界標註器（微調 `bert-base-chinese` BIO Token 分類模型）由 **約 12,500 筆真實開源雙語語料** 訓練而成（去重後共 `12,294` 筆精選池已直接收錄於 [`training/tagger/data/`](../training/tagger/data/)）：

| 模態類別 | 訓練樣本數 | 公開資料來源 | 中英比例 (ZH : EN) |
| :--- | :---: | :--- | :---: |
| **CODE（程式碼）** | 3,000 筆 | CodeAlpaca-20k (1,500) + CPython 官方標準庫 (1,500) | 15 : 85 |
| **SCHEMA（工具規格）** | 2,500 筆 | OpenBMB ToolBench (2,500) | 45 : 55 |
| **DATA（數據表格）** | 3,000 筆 | Salesforce WikiSQL (3,000) | 10 : 90 |
| **NARRATIVE（散文）** | 4,000 筆 | 全國法規資料庫民法/刑法 (1,000) + ToolBench (1,000) + Awesome ChatGPT Prompts (2,000) | 55 : 45 |

在保證與訓練資料來源**完全隔離**的前提下，於四大領域共 **3,700 題** 公開基準題庫進行英文原生與雙語對抗評測：

| 模態與評測基準 | 裸切直接合法率 / 純散文放行率 (英 / 雙語) | 容錯修復合法率 / 背景純度 (英 / 雙語) | 關鍵結構保留 / 假程式碼抵抗 (英 / 雙語) | CPU P50 延遲 (英 / 雙語) |
| :--- | :---: | :---: | :---: | :---: |
| **CODE** (HumanEval 164 + MBPP 836) | 86% / 85% | 95% / 96% | 95% / 96%（函式 AST） | 27.1 / 31.3 ms |
| **SCHEMA** (UC Berkeley BFCL, 1,000) | 88% / 92% | **99% / 98%** | **99% / 98%**（必填參數） | 57.5 / 76.7 ms |
| **DATA** (Stanford WTQ, 1,000) | 82% / 89% | 97% / 98% | 91% / 92%（表頭欄位） | 39.9 / 42.3 ms |
| **NARRATIVE** (MeetingBank 500 + VCSUM 200) | **95.2% / 95.0%**（零誤切放行） | **99.4% / 99.7%**（背景純度） | **100% / 100%**（抗偽關鍵字） | 48.3 / 261.3 ms |

- **指標定義**：*裸切合法率* 直接驗證模型原始輸出能否通過 `ast.parse()` / `json.loads()` / `pd.read_csv(sep="|")`；*容錯修復合法率* 加上輕量括號、縮排或分隔符正規化修補；*純散文放行率* 檢驗無結構純文字是否 100% 零誤切放行；*假程式碼抵抗率* 檢驗散文中出現 `class`、`import`、`return`、`for` 等詞時是否不被誤判為程式碼。

| CODE (HumanEval + MBPP) | SCHEMA (Berkeley BFCL) |
| :---: | :---: |
| ![CODE Benchmark](../results/figures/onnx_1_code_benchmark.png) | ![SCHEMA Benchmark](../results/figures/onnx_2_schema_benchmark.png) |

| DATA (Stanford WTQ) | NARRATIVE (MeetingBank + VCSUM) |
| :---: | :---: |
| ![DATA Benchmark](../results/figures/onnx_3_data_benchmark.png) | ![NARRATIVE Benchmark](../results/figures/onnx_4_narrative_benchmark.png) |

---

### 2. τ²-bench 多輪 Agent 端到端評測（150 題，真實 Token 統一口徑）

主實驗以 **免人工調參的 PromptPrism 預設組態（`calibrated_60_40`，純 CPU，真實 Token `-20.5%`）** 與 **Raw（未壓縮）** 及 **LLMLingua-2 溫和對照組（`rate=0.85`，GPU，真實 Token `-16.1%`）** 橫跨 Retail / Airline / Telecom 共 150 題進行評測（評分嚴格比對最終資料庫狀態）：

| 實驗策略 | 綜合成功率 (Pass@1) | 電商 / 航空 / 電信 | 關鍵工具命中率 | 工具調用合法率 | 真實 Token 壓縮率 (`cl100k`) | 平均單題耗時 | 150 題壓縮開銷 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **未壓縮基準 (Raw)** | 61.3% (92/150) | 68% / 74% / 42% | 82.9% | **99.3%** | `0.0%` | 370.0 秒 | 0.0 秒 |
| **LLMLingua-2 (`rate=0.85`, GPU)** | 62.7% (94/150) | 66% / 80% / 42% | **85.4%** | 98.9% | `-16.1%` | 445.6 秒 (+20.4%) | 376.8 秒 (GPU) |
| **PromptPrism (`calibrated_60_40`, 純 CPU)** | **65.3% (98/150)** | **70% / 82% / 44%** | 83.3% | 98.1% | **`-20.5%`** | **404.7 秒（較微軟快 -9.2%）** | **102.3 秒（0 MB 顯存）** |

#### 三者共同成功交集對比（71 題同題耗時與真實 Token 削減）

為排除「提早失敗結束」或「無效工具調用」造成的平均值偏差，進一步抽取 **三者皆成功解題的 71 題交集**（`Raw ∩ LLMLingua-2 r=0.85 ∩ PromptPrism calibrated_60_40`：電商 19 題、航空 32 題、電信 20 題），並直接對送入 LLM 之實際 `messages` 進行 `cl100k_base` 真實 Token 計數：

| 策略（71 題共同成功交集） | 電商均時 | 航空均時 | 電信均時 | 綜合交集均時 | `Sys+Tool` 真實 Token 削減 | 多輪無快取累積 Token 削減 | 同題勝率 vs. LLMLingua-2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **未壓縮基準 (Raw)** | 259.8 秒 | 350.7 秒 | 288.3 秒 | 308.8 秒 | `0.0%`（`4,272.5`） | `0.0%`（`45,646.1`） | — |
| **LLMLingua-2 (`rate=0.85`, GPU)** | 333.7 秒 | 472.0 秒 (+34.6%) | 369.9 秒 (+28.3%) | 406.2 秒 (+31.5%) | `-15.1%`（`3,627.2`） | `-6.9%`（`42,521.2`） | — |
| **PromptPrism (`calibrated_60_40`, 純 CPU)** | **280.4 秒** | **377.8 秒** | **293.6 秒** | **328.0 秒（快 -19.3% / -78.2 秒）** | **`-19.1%`（`3,457.2`）** | **`-9.5%`（`41,323.4`）** | **74.6% (53/71)** |

| 跨領域任務成功率 (Pass@1) | 各領域自適應真實 Token 壓縮率 |
| :---: | :---: |
| ![Success Rate](../results/figures/tau2_equal_1_success_rate.png) | ![Compression Ratio](../results/figures/tau2_equal_2_compression_ratio.png) |

| 全量 150 題平均單題推論耗時 | 71 題共同成功交集同題推論耗時 |
| :---: | :---: |
| ![End-to-End Latency](../results/figures/tau2_equal_3_latency.png) | ![Intersection Latency](../results/figures/tau2_equal_4_intersection_latency.png) |

#### 各領域自適應真實 Token 壓縮機制解析
- **電商零售（真實 Token `-29.7%`）**：靜態政策精簡 `-13.3%`，換貨與查單過程回傳之縮排 JSON 工具輸出經無損結構壓縮達 **`-37.4%`**，真實 Token 削減深度反超 LLMLingua-2 `r=0.85`（`-17.4%`）與 `r=0.75`（`-24.8%`），且 100% 維持合法 JSON。
- **航空訂票（真實 Token `-20.6%`）**：靜態艙等與退改簽政策精簡 `-17.3%`，搭配航班與訂位 JSON 無損壓縮 **`-24.5%`**，航空任務成功率躍升至 **`82.0%`（41/50）**。
- **電信客服（真實 Token `-11.1%`）**：靜態排障手冊精簡 `-11.8%`，動態回傳為高密度 Python 物件字串（自動保守護航僅壓 `-1.5%`）——反觀固定比例 `r=0.85` 在電信強砍 `-14.3%`，導致同題推理均時反增至 `369.9 秒`（`+28.3%`）。

> **補充觀察：預設壓縮率之固定比例脆弱性（`LLMLingua-2 rate=0.55`, 真實 Token `-42.4%`）**：若不經人工逐領域反覆調參，直接採用 `rate=0.55`，綜合 Pass@1 會暴跌至 **`35.3%`（53/150）**（電商更崩潰至 `22.0%`），平均單題耗時暴增至 **`575.2 秒`**（電商因 JSON 遭破壞引發平均 18.3 輪重試，耗時 `+108.8%`）；即便在 46 題共同成功交集上，其均時仍達 `417.1 秒`（PromptPrism 為 `330.8 秒`，快 `-20.7%`）。完整總表 CSV 與分項報告請見 [`results/tau2_qwen27b_iq4/`](../results/tau2_qwen27b_iq4/)。

---

### 3. 壓縮器計算成本對比（時間與顯存）

| 壓縮方法 | 執行硬體 | 150 題總壓縮開銷 | 單題平均 / 中位數 | 速度比較 |
| :--- | :---: | :---: | :---: | :---: |
| **LLMLingua-2 (CPU)** | CPU | 1,705.33 秒 | 11.37 秒 / 8.00 秒 | 慢 16.7× |
| **LLMLingua-2 (GPU)** | GPU（佔 VRAM） | 376.79 秒 | 2.51 秒 / 1.95 秒 | 慢 3.7× |
| **PromptPrism (`calibrated_60_40`)** | **純 CPU（0 MB VRAM）** | **102.34 秒** | **0.68 秒 / 0.27 秒** | **基準（最快）** |

即便單獨觀察 **100% 必須進入 ONNX Int8 神經慢路徑的電信客服領域**（工具回傳為 Python 物件字串、無法走規則快路徑），PromptPrism 在純 CPU 上的壓縮速度依然大幅領先 LLMLingua-2 GPU 與 CPU 版本：

| 領域 / 統計範圍 | PromptPrism（`calibrated_60_40`, 純 CPU） | LLMLingua-2（GPU） | LLMLingua-2（CPU） | 路徑與速度倍率 |
| :--- | :---: | :---: | :---: | :--- |
| **電商（`task01–49`）** | 中位數 `< 0.01 秒` / 平均 `< 0.01 秒` | — | — | 政策快取後 100% 走 JSON 快路徑 |
| **航空（`task01–49`）** | 中位數 `< 0.01 秒` / 平均 `1.04 秒` | — | — | 快路徑與慢路徑約各半 |
| **電信（`task01–49`, 100% ONNX）** | **中位數 `0.463 秒` / 平均 `0.695 秒`** | 中位數 `1.731 秒` / 平均 `1.943 秒` | 中位數 `5.684 秒` / 平均 `6.645 秒` | **中位數比 GPU 快 3.7×、比 CPU 快 12.3×** |
| **電信（全 50 題含靜態手冊）** | **總計 `45.31 秒`（中位數 `0.464 秒`）** | 總計 `97.16 秒`（中位數 `1.732 秒`） | 總計 `342.12 秒`（中位數 `5.845 秒`） | **總計比 GPU 快 2.1×、比 CPU 快 7.6×** |

![Compressor Overhead](../results/figures/tau2_compressor_overhead.png)

---

### 4. 消融實驗：POS 權重門檻連動與神經元件必要性驗證

#### 4.1 詞性先驗權重（POS Weights）與門檻連動驗證

針對 `NARRATIVE` 模組中 $I = 0.35 \cdot S_{\text{neural}} + 0.65 \cdot w_{\text{POS}}$ 的詞性權重與刪除門檻進行消融測試：

| 實驗組別 | 綜合成功率 (150 題) | 電商 / 航空 / 電信 | 真實 Token 壓縮率 (`cl100k`) | 名詞最低分 ($0.65 \cdot w_{\text{名詞}}$) | 副詞最高分 ($0.65 \cdot w_{\text{副詞}} + 0.35$) | 刪除門檻 (字 / 句) | 名詞是否受絕對保護？ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`calibrated_60_40`（預設，0.6/0.4 門檻連動）** | **65.3% (98/150)** | **70% / 82% / 44%** | `-20.5%` | `0.39` | `0.61` | `0.35 / 0.38` | 是（`0.39 > 0.38`） |
| **`optimal_80_20`（0.8/0.2 強極化）** | 62.7% (94/150) | 70% / 74% / 44% | `-20.6%` | `0.52` | `0.48` | `0.45 / 0.48` | 是（`0.52 > 0.48`） |
| **`uncalibrated_60_40`（0.6/0.4 固定門檻）** | 43.3% (65/150) | 76% / 26% / 28% | `-50.5%` | `0.39` | `0.61` | `0.45 / 0.48` | **否（`0.39 < 0.45`）** |

**關鍵數學驗證與誠實分析**：實際比對壓縮後文本發現，`0.8/0.2 強極化` 與 `0.6/0.4 門檻連動` 兩組在電商領域產出 **100% 完全相同**，航空與電信亦僅相差 **1 行**（因為兩組在數學邊界上皆嚴格滿足「名詞最低分 > 刪除門檻」，62.7% 與 65.3% 的差異主要反映模型採樣波動）。然而一旦降低詞性權重對比卻未同步連動門檻（`uncalibrated_60_40`），實詞名詞最低分（`0.39`）即跌破刪除線（`0.45`），導致破壞性剪枝至 `-50.5%` Token，航空與電信成功率驟降至 `26%` / `28%`。

![POS Ablation](../results/figures/tau2_ablation_pos_weights.png)

#### 4.2 神經元件必要性消融：`Rule-Only`（`use_neural=False`）vs. `Rule + ONNX Int8`

為驗證在確定性規則快路徑之外，部署 `~97.7 MB` 純 CPU ONNX Int8 邊界標註器的實質貢獻，我們於 RTX 4000 工作站執行雙層消融實測：

**（a）τ²-bench 150 題端到端消融（`calibrated_60_40` 組態）**——完整報表見 [`ablation_rule_only_report.txt`](../results/tau2_qwen27b_iq4/ablation_rule_only_report.txt) 與 [`ablation_rule_only.csv`](../results/tau2_qwen27b_iq4/ablation_rule_only.csv)：

| 測試領域 | Raw（未壓縮） | `Rule-Only`（`use_neural=False`） | **`Rule + ONNX`（`calibrated_60_40`）** | 差異（`Rule+ONNX` vs. `Rule-Only`） |
| :--- | :---: | :---: | :---: | :---: |
| **電商 Retail（50 題）** *(100% 標準 JSON)* | 68.0% (34) | 70.0% (35) \| `-28.7%` \| `259.9 秒` | **70.0% (35)** \| `-29.7%` \| `304.5 秒` | `0.0%` *(快路徑完全接管)* |
| **航空 Airline（50 題）** *(混合政策＋JSON)* | 74.0% (37) | 78.0% (39) \| `-20.9%` \| `550.5 秒` | **82.0% (41)** \| `-20.6%` \| `543.2 秒` | **`+4.0%`（+2 題，均時反快 -7.3 秒）** |
| **電信 Telecom（50 題）** *(手冊＋Python 物件)* | 42.0% (21) | 40.0% (20) \| `-11.3%` \| `342.1 秒` | **44.0% (22)** \| `-11.1%` \| `366.4 秒` | **`+4.0%`（單挑 `2-0`，零退化！）** |
| **全域綜合（150 題）** | 61.3% (92) | 62.7% (94) \| `-20.3%` \| `384.2 秒` | **65.3% (98)** \| `-20.5%` \| `404.7 秒` | **`+2.6%`（+4 題）** |
| **150 題純壓縮開銷** | `0.0 秒` | **`1.76 秒`**（`0 MB` 模型） | `102.3 秒`（`97.7 MB`, `0 MB VRAM`） | 仍比 GPU 版 LLMLingua-2 快 `2.5×–3.7×` |

**（b）非標準結構化 Payload 壓力測試（純 CPU，N=60）**——完整報表見 [`results/ablation_rule_vs_onnx/ablation_report.txt`](../results/ablation_rule_vs_onnx/ablation_report.txt)：

| 非標準結構類型（各 20 題） | 模式 | 結構完整無損率 | ONNX Fallback 命中率 | 真實 Token 壓縮率 (`cl100k`) | 平均延遲 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 單引號 Python Dict Schema（`py_dict_schema`） | `Rule-Only` | `100.0%` | `0.0%` | `7.18%` *(無法辨識)* | `3.6 ms` |
| 單引號 Python Dict Schema（`py_dict_schema`） | **`Rule + ONNX`** | **`100.0%`** | **`100.0%`** | **`41.98%`（+34.8 pp）** | `204.2 ms` |
| 單引號 Python 紀錄陣列（`py_list_data`） | `Rule-Only` | `100.0%` | `0.0%` | `5.17%` *(無法辨識)* | `3.1 ms` |
| 單引號 Python 紀錄陣列（`py_list_data`） | **`Rule + ONNX`** | **`100.0%`** | **`100.0%`** | **`37.93%`（+32.8 pp）** | `122.1 ms` |
| 電信風格自訂 Python 物件（`custom_obj_repr`） | `Rule-Only` | **`0.0%`** *(誤當散文砍爛)* | `0.0%` | `7.23%` *(破壞性刪字)* | `2.3 ms` |
| 電信風格自訂 Python 物件（`custom_obj_repr`） | **`Rule + ONNX`** | **`100.0%`** *(原文無損保護)* | — *(精準保護)* | **`2.41%`** *(只壓散文)* | `112.9 ms` |

- **雙模式工程部署洞察**：於標準 JSON 為主的電商場域，純規則快路徑即能以 `0.52 秒` 總開銷打平最高準確率（`70.0%`），且全域 `Rule-Only` 同題延遲已顯著快於 GPU 版 LLMLingua-2 `r=0.85` 達 **`-25.1%`**（`320.9 秒` vs. `428.3 秒`，Wilcoxon $p = 5 \times 10^{-6}$）。開啟純 CPU ONNX Int8 後，進一步將 **航空與電信成功率各推升 `+4.0%`**（電信單挑 `2 勝 0 敗` 零退化並反超 Raw），同時將非標準自訂物件保護率由 **`0.0%` 拉升至 `100.0%`**。

**（c）四模態公開資料集 `Rule-Only` vs. `Rule + ONNX` 隔離消融（各 N=200）**——完整報表見 [`results/onnx_tagger/rule_vs_onnx_4modalities_report.txt`](../results/onnx_tagger/rule_vs_onnx_4modalities_report.txt)：

| 公開隔離資料集（各 N=200） | 模式 | 結構識別率 | 必填鍵／表頭完整率 | 真實 Token 削減 (`cl100k`) | 平均 CPU ms |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `SCHEMA_BFCL_JSON`（標準 JSON） | `Rule-Only` / `Rule+ONNX` | `100.0%` / `100.0%` | `100.0%` / `100.0%` | `-49.41%` / `-49.41%` | `1.1` / `1.2` |
| `SCHEMA_BFCL_PyRepr`（Python `repr`） | `Rule-Only` → **`Rule+ONNX`** | `0.0%` → **`100.0%`** | `55.5%` → **`100.0%`** | `-8.42%` → **`-38.11%`** | `3.1` → `90.1` |
| `DATA_WTQ_JSON`（標準 JSON） | `Rule-Only` / `Rule+ONNX` | `100.0%` / `100.0%` | `100.0%` / `100.0%` | `-51.85%` / `-51.85%` | `1.4` / `1.4` |
| `DATA_WTQ_PyRepr`（Python `repr`） | `Rule-Only` → **`Rule+ONNX`** | `0.0%` → **`99.5%`** | `85.5%` → **`99.5%`** | `-2.09%` → **`-43.68%`** | `4.7` → `126.9` |

---

### 5. LLMLingua-2 全倍率掃描對比（`0.90 → 0.20`，共 10 組策略）

為排除單一壓縮率取巧疑慮並完整描繪「準確率—耗時—壓縮率」權衡邊界，本研究針對 **LLMLingua-2（GPU）** 執行跨 **7 組固定壓縮率**之完整掃描——涵蓋保守領域對齊區間（`0.90 / 0.85 / 0.75 / 0.55`）與 ACL 2024 原論文標準倍率（`2× = 0.50`、`3× = 0.33`、`5× = 0.20`），結合 Raw、PromptPrism `calibrated_60_40` 與 `optimal_80_20` 共計 **10 組策略 × 150 題（1,500 次多輪評測）**：

| 策略 / 設定倍率 | 真實 Token 壓縮率 (`cl100k`) | 整體 Pass@1 (150 題) | 電商 / 航空 / 電信 | 工具合法率 | 平均單題耗時 | 壓縮開銷 (150 題) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw（未壓縮基準）** | `0.0%` | 61.3% (92) | 68% / 74% / 42% | **99.3%** | 370.0 秒 | 0.0 秒 |
| **PromptPrism（`calibrated_60_40`, 純 CPU）** | **`-20.5%`** | **65.3% (98) #1** | **70% / 82% / 44%** | 98.1% | 404.7 秒 | **102.3 秒（0 MB VRAM）** |
| **PromptPrism（`optimal_80_20`, 純 CPU）** | `-20.6%` | 62.7% (94) | 70% / 74% / 44% | 98.8% | 385.3 秒 | **95.7 秒（0 MB VRAM）** |
| LLMLingua-2 `r=0.90`（`1.11×`, GPU） | `-11.4%` | 63.3% (95) | 66% / 82% / 42% | 98.7% | 353.7 秒 | 260.7 秒 (GPU) |
| LLMLingua-2 `r=0.85`（`1.18×`, GPU） | `-16.1%` | 62.7% (94) | 66% / 80% / 42% | 98.9% | 445.6 秒 | 376.8 秒 (GPU) |
| LLMLingua-2 `r=0.75`（`1.33×`, GPU） | `-24.6%` | 49.3% (74) | 46% / 60% / 42% | 98.2% | 454.9 秒 | 279.1 秒 (GPU) |
| LLMLingua-2 `r=0.55`（`1.82×`, GPU） | `-42.4%` | 35.3% (53) | 22% / 44% / 40% | 99.0% | 575.2 秒 | — |
| LLMLingua-2 `r=0.50`（`2.00×`, GPU） | `-48.1%` | 30.0% (45) | 28% / 46% / 16% | 97.6% | 558.3 秒 | 318.1 秒 (GPU) |
| LLMLingua-2 `r=0.33`（`3.03×`, GPU） | `-65.7%` | 24.7% (37) | 6% / 48% / 20% | **70.7%** | **653.8 秒（+76.7%）** | 312.1 秒 (GPU) |
| LLMLingua-2 `r=0.20`（`5.00×`, GPU） | `-79.7%` | 19.3% (29) | 6% / 30% / 22% | 80.4% | 405.9 秒 *(棄權早停)* | 265.3 秒 (GPU) |

#### 三階段失敗機制演變（`LLMLingua-2 0.90 → 0.20`）

| 壓縮率 | 失敗題數 | 傳錯規格 ID / 違反政策 | 鬼打牆上限 / 逾時 | 工具 Schema / 參數錯誤 | 漏叫工具提早放棄 | 崩壞階段解讀 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.90` | 55 | 28 | 1 | 0 | 26 | 輕微細節遺失（保守安全帶） |
| `0.75` | 76 | **36** | 5 | 0 | 35 | **階段一（語意／ID 侵蝕）**：Pass@1 斷崖崩跌 `-13.4%` |
| `0.50` | 105 | 33 | **18** | 2 | 52 | 政策條件大量流失、重試輪數暴增 |
| `0.33` | 113 | 7 | **18** | **54（27× 暴衝）** | 34 | **階段二（結構語法崩壞）**：平均耗時飆上 `653.8 秒` 高峰（電商達 `883.4 秒` / `22.4` 輪） |
| `0.20` | 121 | 14 | 9 | 32 | **66** | **階段三（資訊歸零棄權）**：耗時表面回落實為無法呼叫工具而提早放棄 |

![10-Group Pareto Frontier](../results/figures/tau2_sweep_1_pareto_frontier.png)

![Inverted-U Latency and 3-Stage Failure Breakdown](../results/figures/tau2_sweep_2_latency_and_failure.png)

![Pure CPU vs All GPU Sweep Overhead](../results/figures/tau2_sweep_3_overhead_all_rates.png)

---

### 6. 跨 Tokenizer 驗證與配對統計顯著性檢定（v3.1 嚴謹驗證）

為驗證真實 Token 節省效益跨不同主流 BPE Tokenizer 之一致性，我們同時以 `tiktoken:cl100k_base`（GPT-4 / Qwen 系列同級）與 `o200k_base`（GPT-4o / o1 系列）離線精算全部 **150 題 τ²-bench 軌跡**（完整報表見 [`results/tau2_qwen27b_iq4/tau2_real_token_audit.csv`](../results/tau2_qwen27b_iq4/tau2_real_token_audit.csv) 與 [`all_groups_token_reduction.csv`](../results/tau2_qwen27b_iq4/all_groups_token_reduction.csv)）：

| 領域（PromptPrism `calibrated_60_40`, 150 題） | 靜態政策削減 (`cl100k`) | 動態工具輸出削減 (`cl100k`) | **全鏈路 Token 削減 (`cl100k`)** | **跨 Tokenizer 覆核 (`o200k`)** |
| :--- | :---: | :---: | :---: | :---: |
| **電商 Retail**（50 題） | `-13.3%` | **`-37.4%`** | **`-29.7%`** | **`-29.1%`** |
| **航空 Airline**（50 題） | `-17.3%` | **`-24.5%`** | **`-20.6%`** | **`-20.8%`** |
| **電信 Telecom**（50 題） | `-11.8%` | `-1.5%` *(高密度保守保護)* | **`-11.1%`** | **`-10.9%`** |
| **全域 150 題平均** | `-13.5%` | **`-28.8%`** | **`-20.5%`** | **`-19.3%`** |

#### 配對統計顯著性檢定（N = 150 題：McNemar 精確檢定、10,000× Bootstrap 95% CI 與 Wilcoxon 延遲檢定）

完整 14 組檢定報表（含 `0.84 / 0.82 / 0.80 / 0.79` 精細校準倍率）見 [`results/tau2_qwen27b_iq4/statistical_significance.csv`](../results/tau2_qwen27b_iq4/statistical_significance.csv)：

| 對照組別 vs. PromptPrism（`calibrated_60_40`, `65.3%`, `-20.5%`） | 對照 Pass@1 (95% CI) | ΔPass@1 (95% CI) | McNemar 精確 $p$ | 共同成功題延遲差（Wilcoxon $p$） |
| :--- | :---: | :---: | :---: | :---: |
| **Raw（未壓縮原版）** | `61.3% [53.3, 68.7]` | `+4.0% [-2.7, +10.7]` | `0.3269` *(無顯著退化)* | `+4.8% (n=82, p=0.4751, n.s.)` |
| **PromptPrism（`optimal_80_20`, `-20.6%`）** | `62.7% [54.7, 70.0]` | `+2.7% [-1.3, +6.7]` | `0.3438` *(統計等價)* | `+5.6% (n=91, p=0.1013, n.s.)` |
| **消融組（`uncalibrated_60_40`, `-50.5%`）** | `43.3% [35.3, 51.3]` | **`+22.0% [+13.3, +30.7]`** | **`6e-6 (***)`** | `-4.8% (n=55, p=0.5188)` |
| **消融組（`rule_only`, `-20.3%`, `0 MB`）** | `62.7% [54.7, 70.0]` | `+2.7% [-4.7, +10.0]` | `0.5847` *(電信 `2-0`)* | `+4.9% (n=81, p=0.1018, n.s.)` |
| **LLMLingua-2 `r=0.85`（`-16.1%`）** | `62.7% [54.7, 70.0]` | `+2.7% [-4.7, +10.0]` | `0.6076` *(n.s.)* | **`-18.4% (n=79, p=6e-6 ***)`** |
| **LLMLingua-2 `r=0.82`** | `52.7% [44.7, 60.7]` | **`+12.7% [+5.3, +20.7]`** | **`0.0026 (**)`** | `-8.5% (n=70, p=0.0959)` |
| **LLMLingua-2 `r=0.75`（`-24.6%`）** | `49.3% [41.3, 57.3]` | **`+16.0% [+8.7, +23.3]`** | **`7e-5 (***)`** | **`-15.9% (n=68, p=0.0131 *)`** |
| **LLMLingua-2 `r=0.55 → 0.20`（`-42.4% → -79.7%`）** | `35.3% → 19.3%` | **`+30.0% → +46.0%`** | **`< 1e-6 (***)`** | **`-20.6% (p < 0.05)`** |

- **統計結論**：相較 **Raw**，PromptPrism 在節省 **`-20.5%` 真實 Token** 下正式證明 Pass@1 **無顯著退化（Non-inferiority，95% CI 下界 `-2.7%`）** 且端到端延遲**無顯著變慢（$p = 0.4751$）**；相較 **LLMLingua-2**，在壓縮更深的前提下對 `r=0.85` 達成**極顯著延遲領先（`-18.4%`，$p = 6 \times 10^{-6}$）**，並於所有 $r \le 0.82$ 倍率取得**統計顯著之 Pass@1 全面壓制（$p < 0.01$ 至 $p < 10^{-6}$）**。

---

### 7. 多工具 Schema 壓縮端到端評測（UC Berkeley BFCL v3，200 題）

為驗證 PromptPrism 之 **`SCHEMA → TypeScript DSL`** 編譯器與 **ONNX Int8 非標準容錯機制** 在重度多工具規格場景下的端到端效益，我們於 `qwen27b-iq4:latest`（`temperature=0`, `think=False`）實測全部 **200 題 UC Berkeley 官方 `BFCL_v3_multiple` 多工具評測**，嚴格依據官方 `possible_answer` AST 參數規範計分（完整報表見 [`results/bfcl_qwen27b-iq4_latest/`](../results/bfcl_qwen27b-iq4_latest/)）：

| 實驗策略（BFCL v3 `multiple`, N=200） | Valid JSON | FuncName | **Strict AST 準確率** | **Schema Token 削減 (`cl100k` / `o200k`)** | **總 Prompt 削減** | 壓縮開銷 | **平均端到端耗時** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`raw`（原始冗長 JSON）** | `100.0%` | `99.0%` | `95.0%` | `0.0%` / `0.0%` | `0.0%` | `0.0 ms` | `3.21 秒` |
| **`json_minify`（僅去空白）** | `98.5%` | `97.5%` | `93.0%` | `-37.2%` / `-37.0%` | `-29.5%` | `0.1 ms` | `2.77 秒` |
| **`llmlingua2_r085`（GPU）** | `100.0%` | `48.0%` | **`45.5%`** | `-22.6%` / `-22.7%` | `-18.1%` | `980.4 ms` | `4.04 秒` |
| **`llmlingua2_r055`（GPU）** | `100.0%` | `45.5%` | **`40.0%`** | `-43.8%` / `-43.8%` | `-35.0%` | `68.5 ms` | `3.18 秒` |
| **`promptprism`（純 CPU → TS DSL）** | **`100.0%`** | **`98.5%`** | **`94.5%`** | **`-56.2%` / `-56.1%`** | **`-44.4%`** | **`9.6 ms`** | **`2.97 秒`（快 -7.4%）** |
| **`rule_only_pyrepr`（無 ONNX）** | `99.5%` | `79.5%` | **`74.5%`** | `-6.8%` / `-6.6%` | `-4.8%` | `8.8 ms` | `3.00 秒` |
| **`promptprism_pyrepr`（含 ONNX）** | **`100.0%`** | **`98.5%`** | **`94.5%`** | **`-44.1%` / `-44.1%`** | **`-32.9%`** | `644.9 ms` | `3.61 秒` |

#### BFCL v3 配對統計顯著性檢定（N = 200，[`bfcl_statistical_significance.csv`](../results/bfcl_qwen27b-iq4_latest/bfcl_statistical_significance.csv)）

| 配對比較 | ΔStrict AST (95% CI) | 逐題單挑（`n10` / `n01`） | McNemar 精確 $p$ | 端到端延遲差（Wilcoxon $p$） |
| :--- | :---: | :---: | :---: | :---: |
| **`promptprism` vs. `raw`** | `-0.5% [-1.5, +0.0]` | `0 / 1` *(僅差 1 題)* | `1.000` *(無損)* | **`-7.4% (p = 1.03e-16 ***)`** |
| **`promptprism` vs. `json_minify`** | `+1.5% [-0.5, +4.0]` | `4 / 1` | `0.375` *(多省 +19.0 pp)* | `+7.4% (p = 2.48e-14)` |
| **`promptprism` vs. `llmlingua2_r085`** | **`+49.0% [+42.0, +56.0]`** | **`99 / 1`** | **`1.59e-28 (***)`** | **`-26.5% (p = 3.75e-10 ***)`** |
| **`promptprism` vs. `llmlingua2_r055`** | **`+54.5% [+47.5, +61.5]`** | **`110 / 1`** | **`8.63e-32 (***)`** | **`-6.6% (p = 3.71e-4 ***)`** |
| **`promptprism_pyrepr` vs. `rule_only_pyrepr`** | **`+20.0% [+14.0, +26.0]`** | **`42 / 2`** | **`1.13e-10 (***)`** | `+20.3% (多省 +37.4 pp)` |

![BFCL v3 Multi-Tool Schema Compression & ONNX Ablation](../results/figures/bfcl_schema_compression_benchmark.png)

---

### 8. 重現評測、驗證與訓練

```bash
conda activate PromptPrism

# 1. 單元測試、真實 Token 節省率驗證與 Rule-Only vs. Rule+ONNX 純 CPU 消融
python tests/test_v31_fixes.py
python benchmarks/evaluate_token_metrics.py
python benchmarks/ablation_rule_vs_onnx.py
python benchmarks/onnx_tagger/compare_rule_vs_onnx_4modalities.py --max-per-mod 200

# 2. BFCL v3 多工具 Schema 端到端評測（200 題）與繪圖
python benchmarks/bfcl/run_bfcl_schema_benchmark.py --groups raw json_minify llmlingua2_r085 llmlingua2_r055 promptprism rule_only_pyrepr promptprism_pyrepr --categories multiple --tasks 200 --model qwen27b-iq4:latest
python benchmarks/bfcl/plot_bfcl_charts.py

# 3. τ²-bench 1 題冒煙測試與完整評測腳本
python benchmarks/tau2/run_unified_5groups.py --groups calibrated_60_40 --domains retail --tasks 1 --model qwen27b-iq4:latest
python benchmarks/tau2/run_unified_5groups.py --groups main3 --model qwen27b-iq4:latest
python benchmarks/tau2/run_unified_5groups.py --groups ablation2 --model qwen27b-iq4:latest
python benchmarks/tau2/run_unified_5groups.py --groups rule_only --model qwen27b-iq4:latest
python benchmarks/tau2/run_llmlingua2_rate_sweep.py --model qwen27b-iq4:latest

# 4. 由結果摘要 CSV 一鍵重繪全部 8 張 τ²-bench 正式圖表
python benchmarks/tau2/plot_rate_sweep_charts.py

# 5. 由內建精選訓練池（12,294 筆）重新訓練並匯出 ONNX Int8 模型
python training/tagger/2_build_dataset.py
python training/tagger/3_train.py
python training/tagger/5_export_onnx.py
```
