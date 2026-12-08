import ast
import json
import os
import random
import re
from pathlib import Path

# =====================================================================
# 路徑配置（預設相對專案根目錄，可透過環境變數覆寫）
# =====================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", str(PROJECT_ROOT / "training" / "tagger" / "data" / "raw")))
POOL_DIR = Path(os.getenv("RAW_POOL_DIR", str(PROJECT_ROOT / "training" / "tagger" / "data")))

INPUT_TOOLBENCH_JSON = Path(
    os.getenv("TOOLBENCH_JSON", str(RAW_DATA_DIR / "toolbench" / "toolllama_G123_dfs_train.json"))
)
OUTPUT_SCHEMA_POOL = Path(
    os.getenv("OUTPUT_SCHEMA_POOL", str(POOL_DIR / "SCHEMA.jsonl"))
)

OUTPUT_SCHEMA_POOL.parent.mkdir(parents=True, exist_ok=True)

TARGET_SAMPLES = 2500
ZH_INJECT_RATIO = 0.40  # 40% 樣本注入繁體中文描述，60% 保持純英文
RANDOM_SEED = 42

# =====================================================================
# 繁體中文工程語境描述詞庫 (純 CPU 極速映射，免呼叫 LLM)
# =====================================================================
ZH_TOOL_TEMPLATES = [
    "調用 `{tool}` 服務之 `{func}` 端點，根據傳入之查詢參數檢索對應的結構化資料。",
    "執行 `{func}` 操作以從 `{tool}` 系統取得即時狀態、紀錄清單或詳細屬性。",
    "用於查詢 `{tool}` 模組下的 `{func}` 資源，支援依條件篩選並回傳 JSON 格式結果。",
    "向 `{tool}` 發送請求以執行 `{func}` 任務，請確保所有必填參數皆符合型別規範。",
    "此工具端點 `{func}` 提供 `{tool}` 相關之資料檢索、狀態驗證與批次查詢功能。",
    "透過 `{tool}` 介面存取 `{func}` 數據，回傳符合指定條件的紀錄與分頁資訊。",
]

# 常見 API 參數名稱 -> 繁體中文專業描述映射表
ZH_PARAM_EXACT_MAP = {
    "id": "目標資源或紀錄之唯一識別碼 (Unique ID)。",
    "is_id": "欲查詢之目標實體唯一識別碼 (ID)。",
    "user_id": "使用者的唯一帳號識別碼。",
    "userid": "目標使用者的唯一識別碼。",
    "username": "使用者登入帳號或公開顯示名稱。",
    "password": "使用者身分驗證密碼（明文或雜湊值）。",
    "email": "使用者的電子郵件地址，需符合標準電郵格式。",
    "query": "搜尋關鍵字或自然語言查詢字串。",
    "q": "檢索關鍵字、過濾條件或查詢片語。",
    "keyword": "用於匹配目標結果的搜尋關鍵字。",
    "search": "搜尋條件或目標網域/實體名稱。",
    "page": "分頁查詢之目標頁碼（從 1 開始起算）。",
    "limit": "單次請求回傳的最大紀錄筆數上限。",
    "offset": "分頁查詢時欲跳過的起始紀錄筆數。",
    "size": "每頁顯示或回傳的項目數量。",
    "per_page": "單頁回傳的資料筆數上限。",
    "date": "指定的查詢日期，標準格式為 YYYY-MM-DD。",
    "start_date": "查詢區間之起始日期（格式：YYYY-MM-DD）。",
    "end_date": "查詢區間之結束日期（格式：YYYY-MM-DD）。",
    "startdate": "查詢範圍的開始日期字串。",
    "enddate": "查詢範圍的結束日期字串。",
    "lat": "目標地理位置的緯度座標（十進位度數）。",
    "latitude": "地理緯度座標值（範圍 -90 至 90）。",
    "lon": "目標地理位置的經度座標（十進位度數）。",
    "lng": "目標地理位置的經度座標（十進位度數）。",
    "longitude": "地理經度座標值（範圍 -180 至 180）。",
    "country": "雙字母 ISO 國家代碼（如 TW, US, JP）或國家英文名稱。",
    "countrycode": "ISO 3166-1 標準雙字母國家代碼。",
    "lang": "回傳結果的語系代碼（例如：zh-TW, en-US）。",
    "language": "指定回應內容使用的語言或地區代碼。",
    "locale": "地區與語言環境設定（如 zh_TW, en_US）。",
    "currency": "三字母 ISO 貨幣代碼（例如：TWD, USD, EUR）。",
    "symbol": "股票代號、加密貨幣交易對或金融資產標的代碼。",
    "ticker": "目標公司之證券交易所股票代號（如 AAPL, NVDA, 2330）。",
    "url": "目標網頁或資源的完整 HTTP/HTTPS 網址。",
    "link": "目標內容的外部連結網址。",
    "domain": "欲查詢之網域名稱（不含 http/https 前綴）。",
    "ip": "目標主機之 IPv4 或 IPv6 網路位址。",
    "format": "指定 API 回應的資料格式（例如：json, xml, csv）。",
    "sort": "結果排序依據欄位或排序方向（asc 升冪 / desc 降冪）。",
    "order": "指定資料列表的排序方式（如 newest, popularity）。",
    "category": "篩選目標資料所屬的分類名稱或類別代碼。",
    "type": "指定查詢或處理的資源子類型。",
    "status": "篩選目標項目目前的狀態值（如 active, pending, completed）。",
    "token": "API 存取權杖、認證 Token 或分頁游標。",
    "apikey": "用於身分驗證的服務 API 金鑰。",
    "phone": "包含國碼之完整電話號碼字串。",
}

ZH_FALLBACK_BY_TYPE = {
    "string": "用於指定 `{k}` 的字串參數值。",
    "integer": "用於設定 `{k}` 的整數數值或編號。",
    "number": "用於設定 `{k}` 的浮點數或數值指標。",
    "boolean": "布林值開關，決定是否啟用 `{k}` 選項（true 或 false）。",
    "array": "包含多個 `{k}` 項目的陣列清單。",
    "object": "定義 `{k}` 詳細屬性結構的複合設定物件。",
}


def clean_toolbench_description(raw_desc: str, keep_boilerplate: bool = False) -> tuple[str, str]:
    """
    剝除 ToolBench 千篇一律的 'This is the subfunction for tool...' 廢話前綴，
    回傳 (tool_name, clean_description)
    """
    tool_name = "core_service"
    m_tool = re.search(r'subfunction for tool\s+\\?"([^"\\]+)\\?"', raw_desc)
    if m_tool:
        tool_name = m_tool.group(1).strip()

    if keep_boilerplate:
        return tool_name, raw_desc.strip()

    # 擷取 The description of this function is: "..." 之後的真正說明
    m_desc = re.search(
        r'The description of this function is:\s*\\?"(.*)\\?"\s*$',
        raw_desc,
        flags=re.DOTALL,
    )
    if m_desc:
        cleaned = m_desc.group(1).strip()
        if len(cleaned) >= 5:
            return tool_name, cleaned

    # 若只有前半句廢話，轉為簡潔英文描述
    cleaned = re.sub(
        r'^This is the subfunction for tool\s+\\?"[^"\\]+\\?",\s*you can use this tool\.?\s*',
        "",
        raw_desc,
    ).strip()
    return tool_name, cleaned if cleaned else f"Execute API endpoint for {tool_name}."


def localize_api_to_zh(api: dict, rng: random.Random) -> dict:
    """在純 CPU 上將單一 API Schema 的描述轉換為自然繁體中文語境"""
    new_api = json.loads(json.dumps(api))
    func_name = new_api.get("name", "query_endpoint")
    raw_desc = new_api.get("description", "")
    tool_name, clean_en_desc = clean_toolbench_description(raw_desc, keep_boilerplate=False)

    # 生成頂層繁中描述（50% 純中文模板，50% 中英夾雜真實工程風）
    tpl = rng.choice(ZH_TOOL_TEMPLATES)
    zh_main_desc = tpl.format(tool=tool_name, func=func_name)
    if clean_en_desc and len(clean_en_desc) < 120 and rng.random() < 0.45:
        zh_main_desc = f"{zh_main_desc} ({clean_en_desc})"
    new_api["description"] = zh_main_desc

    # 轉換內部參數描述
    params = new_api.get("parameters", {})
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
        for prop_key, prop_val in params["properties"].items():
            if not isinstance(prop_val, dict):
                continue
            k_lower = prop_key.lower().strip()
            p_type = prop_val.get("type", "string")

            if k_lower in ZH_PARAM_EXACT_MAP:
                prop_val["description"] = ZH_PARAM_EXACT_MAP[k_lower]
            elif any(sub in k_lower for sub in ("id", "uid", "code", "key")):
                prop_val["description"] = f"目標 `{prop_key}` 之識別代碼或索引鍵值。"
            elif any(sub in k_lower for sub in ("date", "time", "day", "year", "month")):
                prop_val["description"] = f"指定的時間或日期參數 (`{prop_key}`)。"
            elif any(sub in k_lower for sub in ("name", "title", "label", "slug")):
                prop_val["description"] = f"目標項目的名稱或標題字串 (`{prop_key}`)。"
            else:
                fb_tpl = ZH_FALLBACK_BY_TYPE.get(p_type, "指定 `{k}` 的參數值。")
                prop_val["description"] = fb_tpl.format(k=prop_key)

    return new_api


def normalize_en_api(api: dict, rng: random.Random) -> dict:
    """清理英文 API 的死板前綴（僅保留 10% 原生 ToolBench 前綴，90% 轉為乾淨通用格式）"""
    new_api = json.loads(json.dumps(api))
    raw_desc = new_api.get("description", "")
    keep_bp = rng.random() < 0.10
    _, cleaned_desc = clean_toolbench_description(raw_desc, keep_boilerplate=keep_bp)
    new_api["description"] = cleaned_desc
    return new_api


def format_schema_variant(api_obj: dict, rng: random.Random) -> dict:
    """
    將單一 API 轉換為不同主流框架之 Schema 結構，防止模型過擬合單一欄位名：
    - 50%: 標準 Tool 格式 (name, description, parameters)
    - 25%: OpenAI Function Calling 格式 (type: "function", function: {...})
    - 25%: MCP Tool 格式 (name, description, inputSchema: {...})
    """
    r = rng.random()
    # 隨機移除 ToolBench 獨有的空 optional 陣列，使其符合標準 JSON Schema
    params = json.loads(json.dumps(api_obj.get("parameters", {})))
    if isinstance(params, dict) and rng.random() < 0.65:
        params.pop("optional", None)

    if r < 0.50:
        return {
            "name": api_obj["name"],
            "description": api_obj.get("description", ""),
            "parameters": params,
        }
    elif r < 0.75:
        return {
            "type": "function",
            "function": {
                "name": api_obj["name"],
                "description": api_obj.get("description", ""),
                "parameters": params,
            },
        }
    else:
        return {
            "name": api_obj["name"],
            "description": api_obj.get("description", ""),
            "inputSchema": params,
        }


def extract_api_list_from_system(system_text: str) -> list[dict]:
    marker = "Specifically, you have access to the following APIs:"
    if marker not in system_text:
        return []
    substr = system_text.split(marker, 1)[1].strip()
    start_idx = substr.find("[")
    end_idx = substr.rfind("]")
    if start_idx == -1 or end_idx == -1 or start_idx >= end_idx:
        return []
    list_str = substr[start_idx : end_idx + 1]
    try:
        tools = ast.literal_eval(list_str)
        return tools if isinstance(tools, list) else []
    except Exception:
        try:
            cleaned = (
                list_str.replace("\\n", " ")
                .replace("\\xa0", " ")
                .replace("\r", "")
                .replace("\n", "")
            )
            tools = ast.literal_eval(cleaned)
            return tools if isinstance(tools, list) else []
        except Exception:
            return []


def main():
    # 先清理可能殘留的 .tmp 或 .bak 檔案
    for ext in (".tmp", ".jsonl.tmp", ".jsonl.bak"):
        p = OUTPUT_SCHEMA_POOL.with_name(OUTPUT_SCHEMA_POOL.stem + ext)
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass

    if not INPUT_TOOLBENCH_JSON.exists():
        print(f"[!] 找不到輸入檔案: {INPUT_TOOLBENCH_JSON}")
        return

    rng = random.Random(RANDOM_SEED)
    print(f"[*] 讀取 ToolBench 原始檔: {INPUT_TOOLBENCH_JSON} ...")
    with open(INPUT_TOOLBENCH_JSON, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)

    seen_names = set()
    raw_apis = []

    for item in data:
        convs = item.get("conversations", [])
        if not convs or convs[0].get("from") != "system":
            continue
        apis = extract_api_list_from_system(convs[0].get("value", ""))
        for api in apis:
            if not isinstance(api, dict):
                continue
            name = api.get("name", "").strip()
            if not name or name.lower() == "finish" or name in seen_names:
                continue
            params = api.get("parameters")
            if isinstance(params, dict) and "properties" in params:
                seen_names.add(name)
                raw_apis.append(api)
        if len(raw_apis) >= TARGET_SAMPLES * 2:
            break

    print(f"[+] 成功解析出 {len(raw_apis)} 個唯一 API 定義，開始進行雙語化與格式合成...")
    rng.shuffle(raw_apis)

    dataset = []
    seen_contents = set()
    zh_count = 0
    en_count = 0

    idx = 0
    while idx < len(raw_apis) and len(dataset) < TARGET_SAMPLES:
        api = raw_apis[idx]
        is_zh = rng.random() < ZH_INJECT_RATIO

        proc_api = localize_api_to_zh(api, rng) if is_zh else normalize_en_api(api, rng)
        mode = rng.random()

        # 模式 1: 雙工具陣列 (18%) -> 每次消耗 2 個工具，絕不與下一筆重複！
        if mode < 0.18 and (idx + 1) < len(raw_apis):
            next_api = raw_apis[idx + 1]
            proc_next = (
                localize_api_to_zh(next_api, rng)
                if is_zh
                else normalize_en_api(next_api, rng)
            )
            payload_obj = [
                format_schema_variant(proc_api, rng),
                format_schema_variant(proc_next, rng),
            ]
            idx += 2

        # 模式 2: 純 parameters 結構 (12%) -> 嚴格規定 properties 必須非空，杜絕空殼重複！
        elif (
            mode < 0.30
            and isinstance(proc_api.get("parameters", {}).get("properties"), dict)
            and len(proc_api["parameters"]["properties"]) >= 2
        ):
            payload_obj = proc_api["parameters"]
            idx += 1

        # 模式 3: 單一完整工具 Schema (70%) -> 涵蓋標準/OpenAI/MCP 三種外框
        else:
            payload_obj = format_schema_variant(proc_api, rng)
            idx += 1

        # 55% 機率輸出縮排多行版，45% 機率輸出單行緊湊版 (Minified)
        if rng.random() < 0.55:
            content_str = json.dumps(payload_obj, indent=2, ensure_ascii=False)
        else:
            content_str = json.dumps(
                payload_obj, separators=(",", ":"), ensure_ascii=False
            )

        # 嚴格去重與長度過濾
        if 65 <= len(content_str) <= 1800 and content_str not in seen_contents:
            seen_contents.add(content_str)
            dataset.append({"content": content_str})
            if is_zh:
                zh_count += 1
            else:
                en_count += 1

    # 寫入最終檔案
    with open(OUTPUT_SCHEMA_POOL, "w", encoding="utf-8") as f_out:
        for row in dataset:
            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n" + "=" * 70)
    print(f"[🎉] SCHEMA 雙語特徵池極速建構完成！(純 CPU 零顯存消耗)")
    print(f"  - 總輸出筆數       : {len(dataset)} 筆 (100% 唯一，已剔除所有空殼物件)")
    print(f"  - 英文 Schema 筆數 : {en_count} 筆 ({en_count / len(dataset) * 100:.1f}%)")
    print(f"  - 繁中 Schema 筆數 : {zh_count} 筆 ({zh_count / len(dataset) * 100:.1f}%)")
    print(f"  - 輸出檔案路徑     : {OUTPUT_SCHEMA_POOL.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()