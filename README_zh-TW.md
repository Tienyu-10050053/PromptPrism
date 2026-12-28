# PromptPrism

**面向 LLM Agent 的結構感知自適應提示詞壓縮框架**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | [繁體中文](README_zh-TW.md)

---

## 研究動機與現有方法痛點

多輪對話 LLM Agent 的上下文通常同時混雜了 **自然語言規範（`NARRATIVE`）**、**工具與 API 定義（`SCHEMA`）**、**結構化工具回傳資料（`DATA_INSTANCE`）** 與 **可執行程式碼（`CODE`）**。

### 現有通用型提示詞壓縮器（以 LLMLingua-2 為代表）的五大痛點

通用型語意剪枝方法（如 **LLMLingua-2**）具備模型無關與長文本高壓縮率優勢，但在導入多輪 Tool-Use Agent 實務場景時，暴露出以下關鍵缺陷：

| 現有方法痛點 | 在多輪 Tool-Use Agent 場景中的實際問題 |
| :--- | :--- |
| **1. 無視結構、語法破壞** | 將整段 Prompt 視為扁平純文字統一刪字，容易破壞 JSON 括號與引號、誤刪 Schema 必填參數或損毀程式碼識別碼。 |
| **2. 固定壓縮率、人工試錯成本極高** | 必須人工為不同領域猜測固定 `rate`：預設值過激（如 `rate=0.55`）會導致任務成功率崩跌至 `35.3%`，逐領域微調又耗費極高試錯成本。 |
| **3. 省 Token 卻更耗時（推論膨脹悖論）** | 語法與條件被誤剪後，Agent 被迫拉長思考鏈並反覆重試工具呼叫——即便在溫和壓縮 `-16.1%` Token（`r=0.85`）下，端到端平均耗時仍反較未壓縮基準暴增（`445.6 秒` vs. 原版 `370.0 秒`）。 |
| **4. 無 GPU 環境延遲嚴重、搶佔顯存** | 實測壓縮 1,513 → 755 tokens 在 CPU 上需耗時 `5.153 秒`（GPU 為 `0.312 秒`）。在本地端執行時，放 GPU 會與主 LLM 搶佔 VRAM，放 CPU 則在 150 題中累積高達 `1,705.3 秒` 的驚人延遲。 |
| **5. 特殊符號切分瑕疵** | 扁平子詞切分與剪枝容易在括號、冒號、縮排與表格分隔符處產生殘缺瑕疵。 |

---

## 核心方法：快慢雙路徑＋零顯存 ONNX Int8 分流壓縮

**PromptPrism**（`v3.1_structural_fallback_and_token_metrics`）如稜鏡般將混雜輸入拆解為四大語意光譜，以 **純 CPU 零顯存（0 MB VRAM）** 與 **免人工調參** 的方式進行分流處理：

1. **規則快路徑 ＋ 神經慢路徑（Hybrid Fast/Slow Path）**：
   - **規則快路徑**：針對可明確解析的純結構物件（如標準 JSON 工具回傳），直接繞過神經網路進行毫秒級無損結構精簡。
   - **神經慢路徑（CPU ONNX Int8）**：僅異質混合或非標準文本才交由微調之 `bert-base-chinese` BIO 標註模型（動態 Int8 量化，約 `97.7 MB`，**0 MB GPU VRAM**）即時切分四大模態邊界（含 `SCHEMA` / `DATA` 非標準結構容錯修復與無損保護 Fallback），並輸出逐字對齊之**結構邊界顯著度**（$S_{\text{neural}} = 1 - P(O)$）。
2. **結構感知分流壓縮**：
   - **`CODE`**：**100% 無損完整保留**（保護 AST 語法、縮排階層與識別碼）。
   - **`SCHEMA`**：將冗長 JSON / YAML Schema 無損轉換為精簡 **TypeScript DSL** 介面簽章。
   - **`DATA_INSTANCE`**：一階正規化（1NF）同構紀錄陣列自動轉為扁平 **CSV 矩陣**；巢狀物件輸出標準最小化緊湊 JSON。
   - **`NARRATIVE`**：結合四級詞性先驗權重與**結構邊界顯著度**（$S_{\text{neural}} = 1 - P(O)$）進行字句級剪枝：
     $$I = \lambda \cdot S_{\text{neural}} + (1 - \lambda) \cdot w_{\text{POS}}$$
     預設組態 `calibrated_60_40`（0.6/0.4 門檻連動）採用 $\lambda = 0.35$、$w_{\text{POS}} = (1.00, 0.60, 0.40, 0.00)$、廢字門檻 $= 0.35$、廢句門檻 $= 0.38$。

```mermaid
flowchart LR
    P["混合模態 Agent Prompt"] --> R{"標準純 JSON / 表格?"}
    R -- "是 (規則快路徑)" --> D["DATA_INSTANCE\n1NF -> CSV / 緊湊 JSON"]
    R -- "否 (神經慢路徑)" --> T["ONNX Int8 邊界標註器\n(純 CPU, 0 MB VRAM)"]
    T --> C["CODE\n100% 無損保留"]
    T --> S["SCHEMA\nJSON Schema -> TypeScript DSL\n(含神經 Fallback 容錯保護)"]
    T --> D
    T --> N["NARRATIVE\n詞性先驗 + 結構顯著度剪枝"]
    C --> O["結構重組精簡 Prompt"]
    S --> O
    D --> O
    N --> O
```

---

## 核心實驗成果

> **實驗環境與統一指標口徑**：本地 Ollama `qwen27b-iq4:latest`；硬體為 RTX 4000 (20 GB) + RTX 2080 Ti (12 GB) + 96 GB RAM。PromptPrism 全程於 **純 CPU（0 MB VRAM）** 執行；LLMLingua-2 於 GPU 執行。**本專案全數壓縮率皆統一以真實 LLM BPE Tokenizer（`tiktoken:cl100k_base`）計數為準**，不再採用無計費意義之字元長度（`len()`）。

### 1. ONNX Int8 邊界分類器：訓練語料與四大模態隔離評測（3,700 題）

純 CPU ONNX Int8 邊界標註器（微調 `bert-base-chinese` BIO Token 分類模型）由 **約 12,500 筆真實開源雙語語料** 訓練而成（去重後共 `12,294` 筆精選池已直接收錄於 [`training/tagger/data/`](training/tagger/data/)）：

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
| ![CODE Benchmark](results/figures/onnx_1_code_benchmark.png) | ![SCHEMA Benchmark](results/figures/onnx_2_schema_benchmark.png) |

| DATA (Stanford WTQ) | NARRATIVE (MeetingBank + VCSUM) |
| :---: | :---: |
| ![DATA Benchmark](results/figures/onnx_3_data_benchmark.png) | ![NARRATIVE Benchmark](results/figures/onnx_4_narrative_benchmark.png) |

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
| ![Success Rate](results/figures/tau2_equal_1_success_rate.png) | ![Compression Ratio](results/figures/tau2_equal_2_compression_ratio.png) |

| 全量 150 題平均單題推論耗時 | 71 題共同成功交集同題推論耗時 |
| :---: | :---: |
| ![End-to-End Latency](results/figures/tau2_equal_3_latency.png) | ![Intersection Latency](results/figures/tau2_equal_4_intersection_latency.png) |

#### 各領域自適應真實 Token 壓縮機制解析
- **電商零售（真實 Token `-29.7%`）**：靜態政策精簡 `-13.3%`，換貨與查單過程回傳之縮排 JSON 工具輸出經無損結構壓縮達 **`-37.4%`**，真實 Token 削減深度反超 LLMLingua-2 `r=0.85`（`-17.4%`）與 `r=0.75`（`-24.8%`），且 100% 維持合法 JSON。
- **航空訂票（真實 Token `-20.6%`）**：靜態艙等與退改簽政策精簡 `-17.3%`，搭配航班與訂位 JSON 無損壓縮 **`-24.5%`**，航空任務成功率躍升至 **`82.0%`（41/50）**。
- **電信客服（真實 Token `-11.1%`）**：靜態排障手冊精簡 `-11.8%`，動態回傳為高密度 Python 物件字串（自動保守護航僅壓 `-1.5%`）——反觀固定比例 `r=0.85` 在電信強砍 `-14.3%`，導致同題推理均時反增至 `369.9 秒`（`+28.3%`）。

> **補充觀察：預設壓縮率之固定比例脆弱性（`LLMLingua-2 rate=0.55`, 真實 Token `-42.4%`）**：若不經人工逐領域反覆調參，直接採用 `rate=0.55`，綜合 Pass@1 會暴跌至 **`35.3%`（53/150）**（電商更崩潰至 `22.0%`），平均單題耗時暴增至 **`575.2 秒`**（電商因 JSON 遭破壞引發平均 18.3 輪重試，耗時 `+108.8%`）；即便在 46 題共同成功交集上，其均時仍達 `417.1 秒`（PromptPrism 為 `330.8 秒`，快 `-20.7%`）。完整總表 CSV 與分項報告請見 [`results/tau2_qwen27b_iq4/`](results/tau2_qwen27b_iq4/)。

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

![Compressor Overhead](results/figures/tau2_compressor_overhead.png)

---

### 4. 消融實驗：詞性先驗權重（POS Weights）與門檻連動驗證

針對 `NARRATIVE` 模組中 $I = 0.35 \cdot S_{\text{neural}} + 0.65 \cdot w_{\text{POS}}$ 的詞性權重與刪除門檻進行消融測試：

| 實驗組別 | 綜合成功率 (150 題) | 電商 / 航空 / 電信 | 真實 Token 壓縮率 (`cl100k`) | 名詞最低分 ($0.65 \cdot w_{\text{名詞}}$) | 副詞最高分 ($0.65 \cdot w_{\text{副詞}} + 0.35$) | 刪除門檻 (字 / 句) | 名詞是否受絕對保護？ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`calibrated_60_40`（預設，0.6/0.4 門檻連動）** | **65.3% (98/150)** | **70% / 82% / 44%** | `-20.5%` | `0.39` | `0.61` | `0.35 / 0.38` | 是（`0.39 > 0.38`） |
| **`optimal_80_20`（0.8/0.2 強極化）** | 62.7% (94/150) | 70% / 74% / 44% | `-20.6%` | `0.52` | `0.48` | `0.45 / 0.48` | 是（`0.52 > 0.48`） |
| **`uncalibrated_60_40`（0.6/0.4 固定門檻）** | 43.3% (65/150) | 76% / 26% / 28% | `-50.5%` | `0.39` | `0.61` | `0.45 / 0.48` | **否（`0.39 < 0.45`）** |

**關鍵數學驗證與誠實分析**：實際比對壓縮後文本發現，`0.8/0.2 強極化` 與 `0.6/0.4 門檻連動` 兩組在電商領域產出 **100% 完全相同**，航空與電信亦僅相差 **1 行**（因為兩組在數學邊界上皆嚴格滿足「名詞最低分 > 刪除門檻」，62.7% 與 65.3% 的差異主要反映模型採樣波動）。然而一旦降低詞性權重對比卻未同步連動門檻（`uncalibrated_60_40`），實詞名詞最低分（`0.39`）即跌破刪除線（`0.45`），導致破壞性剪枝至 `-50.5%` Token，航空與電信成功率驟降至 `26%` / `28%`。

![POS Ablation](results/figures/tau2_ablation_pos_weights.png)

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

**核心掃描結論**：
- **全面 Pareto 支配**：PromptPrism（`65.3%`, **`-20.5%`** 真實 Token, 純 CPU）勝過 **全部 7 組 LLMLingua-2 倍率**——即使退守到極保守的 `r=0.90`（`-11.4%`）與 `r=0.85`（`-16.1%`），最高也僅達 `63.3%` / `62.7%`。在 JSON 密集的電商領域，PromptPrism 壓 **`-29.7%`** 真實 Token 仍達 **`70%`**，遠超壓縮量更淺的 LLMLingua-2 `r=0.75`（`-24.8%`, 僅 **`46%`**），以 `+24%` 差距證實結構保護之關鍵價值。
- **倒 U 型省 Token 悖論**：壓縮率加深使 LLMLingua-2 耗時一路膨脹至 `3× (0.33)` 的 **`653.8 秒`（`+76.7%`）**（工具 Schema／參數錯誤從 `2` 暴衝 27 倍至 `54` 題），而 `5× (0.20)` 看似縮短實為 `66` 題提早棄權失敗。
- **純 CPU 壓縮完勝所有 GPU 掃描組**：PromptPrism 純 CPU 總開銷 `102.3 秒`（`0 MB VRAM`），比全倍率掃描中**每一組** GPU 版 LLMLingua-2（`260.7–376.8 秒`）皆快 **`2.5×–3.7×`**。完整掃描報表與 CSV 請見 [`results/tau2_qwen27b_iq4/`](results/tau2_qwen27b_iq4/)。

![10-Group Pareto Frontier](results/figures/tau2_sweep_1_pareto_frontier.png)

![Inverted-U Latency and 3-Stage Failure Breakdown](results/figures/tau2_sweep_2_latency_and_failure.png)

![Pure CPU vs All GPU Sweep Overhead](results/figures/tau2_sweep_3_overhead_all_rates.png)

---

### 6. 跨 Tokenizer 驗證與配對統計顯著性檢定（v3.1 嚴謹驗證）

為驗證真實 Token 節省效益跨不同主流 BPE Tokenizer 之一致性，我們同時以 `tiktoken:cl100k_base`（GPT-4 / Qwen 系列同級）與 `o200k_base`（GPT-4o / o1 系列）離線精算全部 **150 題 τ²-bench 軌跡**（完整報表見 [`results/tau2_qwen27b_iq4/tau2_real_token_audit.csv`](results/tau2_qwen27b_iq4/tau2_real_token_audit.csv) 與 [`all_groups_token_reduction.csv`](results/tau2_qwen27b_iq4/all_groups_token_reduction.csv)）：

| 領域（PromptPrism `calibrated_60_40`, 150 題） | 靜態政策削減 (`cl100k`) | 動態工具輸出削減 (`cl100k`) | **全鏈路 Token 削減 (`cl100k`)** | **跨 Tokenizer 覆核 (`o200k`)** |
| :--- | :---: | :---: | :---: | :---: |
| **電商 Retail**（50 題） | `-13.3%` | **`-37.4%`** | **`-29.7%`** | **`-29.1%`** |
| **航空 Airline**（50 題） | `-17.3%` | **`-24.5%`** | **`-20.6%`** | **`-20.8%`** |
| **電信 Telecom**（50 題） | `-11.8%` | `-1.5%` *(高密度保守保護)* | **`-11.1%`** | **`-10.9%`** |
| **全域 150 題平均** | `-13.5%` | **`-28.8%`** | **`-20.5%`** | **`-19.3%`** |

#### 配對統計顯著性檢定（N = 150 題：McNemar 精確檢定、10,000× Bootstrap 95% CI 與 Wilcoxon 延遲檢定）

完整 14 組檢定報表（含 `0.84 / 0.82 / 0.80 / 0.79` 精細校準倍率）見 [`results/tau2_qwen27b_iq4/statistical_significance.csv`](results/tau2_qwen27b_iq4/statistical_significance.csv)：

| 對照組別 vs. PromptPrism（`calibrated_60_40`, `65.3%`, `-20.5%`） | 對照 Pass@1 (95% CI) | ΔPass@1 (95% CI) | McNemar 精確 $p$ | 共同成功題延遲差（Wilcoxon $p$） |
| :--- | :---: | :---: | :---: | :---: |
| **Raw（未壓縮原版）** | `61.3% [53.3, 68.7]` | `+4.0% [-2.7, +10.7]` | `0.3269` *(無顯著退化)* | `+4.8% (n=82, p=0.4751, n.s.)` |
| **PromptPrism（`optimal_80_20`, `-20.6%`）** | `62.7% [54.7, 70.0]` | `+2.7% [-1.3, +6.7]` | `0.3438` *(統計等價)* | `+5.6% (n=91, p=0.1013, n.s.)` |
| **消融組（`uncalibrated_60_40`, `-50.5%`）** | `43.3% [35.3, 51.3]` | **`+22.0% [+13.3, +30.7]`** | **`6e-6 (***)`** | `-4.8% (n=55, p=0.5188)` |
| **LLMLingua-2 `r=0.85`（`-16.1%`）** | `62.7% [54.7, 70.0]` | `+2.7% [-4.7, +10.0]` | `0.6076` *(n.s.)* | **`-18.4% (n=79, p=6e-6 ***)`** |
| **LLMLingua-2 `r=0.82`** | `52.7% [44.7, 60.7]` | **`+12.7% [+5.3, +20.7]`** | **`0.0026 (**)`** | `-8.5% (n=70, p=0.0959)` |
| **LLMLingua-2 `r=0.75`（`-24.6%`）** | `49.3% [41.3, 57.3]` | **`+16.0% [+8.7, +23.3]`** | **`7e-5 (***)`** | **`-15.9% (n=68, p=0.0131 *)`** |
| **LLMLingua-2 `r=0.55 → 0.20`（`-42.4% → -79.7%`）** | `35.3% → 19.3%` | **`+30.0% → +46.0%`** | **`< 1e-6 (***)`** | **`-20.6% (p < 0.05)`** |

- **統計結論**：相較 **Raw**，PromptPrism 在節省 **`-20.5%` 真實 Token** 下正式證明 Pass@1 **無顯著退化（Non-inferiority，95% CI 下界 `-2.7%`）** 且端到端延遲**無顯著變慢（$p = 0.4751$）**；相較 **LLMLingua-2**，在壓縮更深的前提下對 `r=0.85` 達成**極顯著延遲領先（`-18.4%`，$p = 6 \times 10^{-6}$）**，並於所有 $r \le 0.82$ 倍率取得**統計顯著之 Pass@1 全面壓制（$p < 0.01$ 至 $p < 10^{-6}$）**。

---

## 目錄結構

```text
PromptPrism/
├── src/
│   └── prompt_prism/
│       ├── api.py                   # 極簡高階介面 (compress / PromptPrism / CLI)
│       ├── adaptive_compressor.py   # 核心 v3.1 結構感知自適應壓縮器（含 ONNX Fallback 與逐字顯著度精準對齊）
│       ├── token_counter.py         # 真實 LLM Tokenizer 計數模組 (tiktoken / HuggingFace)
│       ├── llmlingua_baseline.py    # LLMLingua-2 對照封裝模組
│       ├── doc_loader.py            # 多格式文件解析器 (PDF/DOCX/ODT/XLSX/TXT)
│       └── ollama_client.py         # Ollama 串流客戶端與效能統計
├── training/
│   ├── tagger/
│   │   ├── data/                    # 四大模態精選雙語訓練池 (*.jsonl, 共 12,294 筆)
│   │   ├── 1_collect_raw_pools.py   # 四大模態原始特徵池收集
│   │   ├── 2_build_dataset.py       # BIO 序列標註資料集建構
│   │   ├── 3_train.py               # BERT-base-chinese Token 分類微調
│   │   ├── 4_inference_test.py      # CPU 切分效果驗證
│   │   └── 5_export_onnx.py         # FP32 ONNX 匯出與動態 Int8 量化
│   └── data_prep/                   # 雙語真實語料前處理腳本 (WikiSQL / ToolBench / 法規 / 程式碼)
├── benchmarks/
│   ├── quickstart_demo.py           # 獨立快速體驗腳本
│   ├── evaluate_token_metrics.py    # 真實 Tokenizer (cl100k / o200k) 節省率評測腳本
│   ├── sample_docs/                 # 多格式基準測試樣本文件 (DOCX/ODT/XLSX/TXT)
│   ├── tau2/
│   │   ├── run_unified_5groups.py                  # τ²-bench 五組統一評測腳本（全面採真實 Token 壓縮率）
│   │   ├── run_llmlingua2_rate_sweep.py            # LLMLingua-2 多壓縮率掃描腳本 (0.90 -> 0.20)
│   │   ├── statistical_significance.py             # 配對 McNemar、10,000× Bootstrap 95% CI 與 Wilcoxon 延遲檢定
│   │   ├── audit_real_tokens_from_trajectories.py  # 歷史軌跡離線真實 Tokenizer 精算腳本
│   │   ├── plot_tau2_charts.py                     # 300 DPI 主實驗與消融圖表生成
│   │   ├── plot_rate_sweep_charts.py               # 300 DPI 10 組 Pareto / 失敗診斷 / 開銷圖表生成
│   │   └── analyze_success_metrics.py
│   └── onnx_tagger/
│       ├── compare_code_onnx.py     # HumanEval + MBPP 評測
│       ├── compare_schema_onnx.py   # Berkeley BFCL 評測
│       ├── compare_data_onnx.py     # Stanford WTQ 評測
│       ├── compare_narrative_onnx.py# MeetingBank + VCSUM 評測
│       └── plot_onnx_benchmarks.py
├── models/
│   └── prompt_boundary_tagger/      # 預訓練 ONNX Int8 推論權重（由 Git LFS 追蹤）
├── results/
│   ├── figures/                     # 300 DPI 正式實驗圖表
│   ├── token_metrics_summary.csv    # 靜態政策與樣本文件之真實 Token (cl100k / o200k) 節省率報表
│   ├── tau2_qwen27b_iq4/            # τ²-bench 摘要、倍率校準 (0.79–0.85)、政策快照、真實 Token 與統計檢定報表
│   └── onnx_tagger/                 # ONNX 標註器摘要 CSV
├── scripts/
│   ├── setup_env.sh                 # 一鍵 Conda 環境建置腳本 (Linux / WSL2 / NVIDIA DGX & DGX Spark ARM64)
│   └── setup_ollama_model.sh        # 一鍵安裝 Ollama、下載 GGUF 與建立 qwen27b-iq4 模型
├── configs/
│   └── modelfiles/
│       └── Modelfile_qwen27b_iq4    # 版控 Ollama Modelfile (num_ctx 16384, temperature 0)
├── tests/
│   └── test_v31_fixes.py            # 自動化單元測試 (ONNX Fallback、顯著度對齊、真實 Token 計數)
├── docs/
│   ├── data_sources.md              # 資料集與評測基準來源紀錄 (EN)
│   ├── data_sources_zh-TW.md        # 資料集與評測基準來源紀錄 (繁體中文)
│   ├── ollama_setup.md              # 統一 Linux / WSL2 / DGX 本地模型部署指南 (EN)
│   └── ollama_setup_zh-TW.md        # 統一 Linux / WSL2 / DGX 本地模型部署指南 (繁體中文)
├── environment.yml                  # 跨架構通用 Conda 基礎環境檔 (Linux / WSL2 / DGX)
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## 環境安裝（統一 Linux-First 單一系統架構）

本專案全面統一採 **單一 Linux 復現流程**，無縫適用 **原生 Linux 工作站**、**NVIDIA DGX／DGX Spark（ARM64 `aarch64`）** 與 **Windows（統一透過 WSL2 Ubuntu）**，避免跨系統維護與網路轉發問題。

### 步驟 0. 僅 Windows 使用者 — 安裝 WSL2 *（原生 Linux / DGX 直接跳過）*

以系統管理員開啟 **Windows PowerShell** 安裝 WSL2 Ubuntu（參考：[WSL2 安裝指南](https://pcion123.github.io/2026/03/21/wsl-install/)）：

```powershell
wsl --install -d Ubuntu-24.04
# 重啟電腦，重開後設定 Linux 帳密（可用 wsl --status 確認狀態）
```

> 只需在 Windows 端安裝 NVIDIA 驅動，**切勿**於 WSL2 內部另外安裝 Linux NVIDIA 驅動。

### 步驟 1. Linux / WSL2 / DGX 基礎套件與 Miniforge3（輕量化 Conda + Mamba）

進入 Linux / WSL2 / DGX 終端機：

```bash
# 1. 確認 GPU 直通並安裝基礎開發與監控工具
nvidia-smi
sudo apt update && sudo apt install -y git git-lfs curl wget zstd build-essential tmux htop nvtop
git lfs install

# 2. 安裝 Miniforge3（同時支援 x86_64 與 DGX Spark aarch64）
mkdir -p ~/runLLM && cd ~/runLLM
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
bash "Miniforge3-Linux-$(uname -m).sh" -b -p "$HOME/miniforge3"
rm -f "Miniforge3-Linux-$(uname -m).sh"
"$HOME/miniforge3/bin/conda" init bash
source ~/.bashrc
conda --version
```

### 步驟 2. 一鍵建置 PromptPrism + `tau2-bench` 環境

`scripts/setup_env.sh` 會自動偵測 CPU 架構（`x86_64` / `aarch64`）與 NVIDIA CUDA 驅動版本（於 DGX Spark／Blackwell／CUDA 13+ 自動安裝 `cu128`、於 RTX 30/40 選用對應版本，無 GPU 則降級 CPU），安裝對應 PyTorch、PromptPrism、選配 `tau2-bench`，並自動拉取 Git LFS 權重（`model_int8.onnx`）與執行 5 項自我驗證：

```bash
cd ~/runLLM
git clone https://github.com/Tienyu-10050053/PromptPrism.git
cd PromptPrism
bash scripts/setup_env.sh --with-tau2
conda activate PromptPrism

# 若只需輕量推論核心（不含訓練與基準評測套件）：
# bash scripts/setup_env.sh --mode core
```

### 步驟 3. 一鍵安裝 Ollama 與建立評測模型（執行 τ²-bench 時使用）

```bash
# 預設使用所有可見 GPU：
bash scripts/setup_ollama_model.sh

# 若為跨代多卡工作站（例如 RTX 4000 Ada + 2× RTX 2080 Ti），建議鎖定單卡 GPU 0：
bash scripts/setup_ollama_model.sh --gpu 0
```

手動逐行指令、量化版本（`iq4`/`iq3`/`iq2`）與 GPU 監控方式（`watch -n 1 nvidia-smi` / `nvtop`）請見 [`docs/ollama_setup_zh-TW.md`](docs/ollama_setup_zh-TW.md)。

### 步驟 4. 預訓練 ONNX 模型權重（Git LFS）

`models/prompt_boundary_tagger/model_int8.onnx`（約 97.7 MB）已透過 **Git LFS** 納入追蹤，**執行 `scripts/setup_env.sh` 時會自動拉取**。若為手動 clone 而未執行安裝腳本：

```bash
git lfs install
git lfs pull
```

亦可透過環境變數指定自訂模型目錄：`PROMPT_TAGGER_MODEL_DIR=/path/to/prompt_boundary_tagger`。
> 若本機尚未拉取 ONNX 模型，壓縮器會自動無縫切換至內建 **Heuristic Fallback** 模式運行。

---

## 快速開始

### 1. 一行呼叫（最簡用法）

```python
import prompt_prism

prompt = """請檢查以下感測器數據並在超標時呼叫告警工具。
{"name": "alert_node", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}
[{"id": "N1", "temp": -4.2}, {"id": "N2", "temp": -18.5}]
"""

# 直接回傳壓縮後的字串
compact = prompt_prism.compress(prompt)
print(compact)

# 若想查看壓縮率、耗時與模態偵測摘要：
res = prompt_prism.compress(prompt, return_stats=True)
print(res.summary())
```

### 2. 可呼叫物件、多輪 Agent 訊息與文件直接壓縮

```python
from prompt_prism import PromptPrism

prism = PromptPrism()  # 預設 calibrated_60_40（門檻連動），自動掛載純 CPU ONNX Int8 模型

# 像函式一樣直接呼叫
compact = prism("你的混合模態 Prompt...")

# 直接壓縮 OpenAI / Ollama 風格多輪對話 messages（預設壓縮 system 與 tool 角色）
compact_messages = prism.compress_messages(messages)

# 直接讀取並壓縮多格式文件 (PDF / DOCX / ODT / XLSX / TXT / JSON)
compact_doc = prism.compress_file("benchmarks/sample_docs/ToolBench_真實API契約與調度基準.txt")
```

### 3. 命令列工具（CLI）

執行 `pip install -e .` 後，可直接使用 `prompt-prism`（或 `python -m prompt_prism`）：

```bash
# 直接壓縮文字並輸出統計摘要
prompt-prism "你的長提示詞..." --stats

# 直接壓縮檔案
prompt-prism --file benchmarks/sample_docs/ToolBench_真實API契約與調度基準.txt --stats

# 執行內建完整範例
python benchmarks/quickstart_demo.py
```

---

## 重現評測、驗證與訓練

### 1. 單元測試與真實 Token 節省率驗證

```bash
conda activate PromptPrism

# 驗證 v3.1 ONNX SCHEMA/DATA Fallback、char_salience 精準對齊與真實 Token 計數
python tests/test_v31_fixes.py

# 評估三領域靜態政策與多格式樣本之真實 Token (cl100k / o200k) 削減率
python benchmarks/evaluate_token_metrics.py
```

### 2. τ²-bench 五組統一評測與全倍率掃描

1. 透過 `bash scripts/setup_env.sh --with-tau2` 與 `bash scripts/setup_ollama_model.sh`（跨代多卡工作站加 `--gpu 0`）完成環境與 `qwen27b-iq4:latest` 模型建置，詳見 [`docs/ollama_setup_zh-TW.md`](docs/ollama_setup_zh-TW.md)。
2. 執行 1 題端到端冒煙測試或完整評測腳本：

```bash
# 快速 1 題端到端冒煙測試（確認 PromptPrism ↔ tau2-bench ↔ Ollama 完整打通）
python benchmarks/tau2/run_unified_5groups.py --groups calibrated_60_40 --domains retail --tasks 1 --model qwen27b-iq4:latest

# 執行主實驗 3 組 (raw, llmlingua2, optimal_80_20)
python benchmarks/tau2/run_unified_5groups.py --groups main3 --model qwen27b-iq4:latest

# 執行 60/40 消融實驗 2 組
python benchmarks/tau2/run_unified_5groups.py --groups ablation2 --model qwen27b-iq4:latest

# 互動式選單
python benchmarks/tau2/run_unified_5groups.py -i

# 執行 LLMLingua-2 五組多倍率掃描 (0.90, 0.75, 0.50, 0.33, 0.20，支援單題斷點續跑)
python benchmarks/tau2/run_llmlingua2_rate_sweep.py --model qwen27b-iq4:latest

# 由結果摘要 CSV 一鍵重繪 3 張全倍率掃描圖表
python benchmarks/tau2/plot_rate_sweep_charts.py
```

### 3. 訓練與匯出 ONNX 邊界標註器

四大模態精選雙語訓練池（共 `12,294` 筆）已直接收錄於 [`training/tagger/data/`](training/tagger/data/)，clone 後可直接從第 2 步開跑（僅在需從外部原始語料重新蒐集時執行 `1_collect_raw_pools.py`）：

```bash
python training/tagger/2_build_dataset.py
python training/tagger/3_train.py
python training/tagger/5_export_onnx.py
```

---

## 研究定位與未來展望

本研究並非單純追求極限壓縮率或單次回應加速，而是針對現有通用型壓縮工具在純散文／長文本以外場域的缺陷，提出一套 **「免調參、結構零破壞、純 CPU 輕量分流壓縮」** 的整合架構。

**未來展望**：
- 擴展至更多不同規模與架構之開源／商用大型語言模型進行驗證。
- 與各單一領域（程式碼、Schema、表格）專屬壓縮 SOTA 方法進行細粒度對照。
- 尋求更大樣本基數之多輪 Agent 基準測試以進一步降低單題採樣波動。

---

## 授權條款

本專案採用 [MIT License](LICENSE) 釋出。專案中使用之第三方評測資料集與基準框架（如 τ²-bench、BFCL、HumanEval、MBPP、WikiTableQuestions、MeetingBank、LongBench-VCSUM、LLMLingua-2）均依循其各自原授權條款。
