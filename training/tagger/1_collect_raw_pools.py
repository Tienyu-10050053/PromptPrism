import json
import os
import random
import re
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("RAW_POOL_DIR", str(CURRENT_DIR / "data")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================================
# 1. 收集 Code Pool (具備 HF 正規路徑 + 本地環境秒級備援)
# =====================================================================
def collect_code_pool(target_count=1000):
    print("[*] 正在收集程式碼片段 (Code Pool)...")
    code_samples = []

    # 嘗試方法 A: 從 Hugging Face 標準命名空間資料集獲取
    try:
        from datasets import load_dataset
        print("    -> 嘗試從 sahil2801/CodeAlpaca-20k 串流抽取...")
        dataset = load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True)
        for item in dataset:
            code = item.get("output", "").strip()
            lines = code.splitlines()
            if 2 <= len(lines) <= 25 and ("def " in code or "=" in code or "print(" in code):
                if random.random() > 0.5:
                    code_samples.append(f"```python\n{code}\n```")
                else:
                    code_samples.append(code)
            if len(code_samples) >= target_count:
                break
    except Exception as e:
        print(f"    [!] HF 串流略過 ({e})，無縫切換至本地 Python 環境抽取...")

    # 備援方法 B: 若未達標，直接從本機 Anaconda Lib/ 抽取真實 Python 函式
    if len(code_samples) < target_count:
        lib_path = Path(sys.prefix) / "Lib"
        py_files = list(lib_path.glob("*.py"))
        random.shuffle(py_files)
        
        for py_file in py_files:
            try:
                content = py_file.read_text(encoding="utf-8", errors="ignore")
                # 以 def 切割出獨立函式
                functions = re.findall(r"(def\s+[a-zA-Z_]\w*\(.*?\):(?:\n(?:[ \t]+.*|\s*))+)", content)
                for fn in functions:
                    lines = fn.strip().splitlines()
                    if 3 <= len(lines) <= 20:
                        if random.random() > 0.5:
                            code_samples.append(f"```python\n{fn.strip()}\n```")
                        else:
                            code_samples.append(fn.strip())
                    if len(code_samples) >= target_count:
                        break
            except Exception:
                continue
            if len(code_samples) >= target_count:
                break

    # 補充高頻裸代碼特徵 (涵蓋 print("123")、import 等單行/多行)
    bare_snippets = [
        'print("123")',
        'import sys\nimport os',
        'x = 10\ny = 20\nprint(x + y)',
        'temp_limit = -15.0\nif temp_limit < 0:\n    print("冷庫警戒模式啟動")',
        'curl -X POST http://localhost:11434/api/generate -d \'{"model": "qwen"}\'',
        'pip install -r requirements.txt',
        'def test_ping():\n    assert 1 == 1'
    ]
    code_samples.extend(bare_snippets * 30)
    random.shuffle(code_samples)
    code_samples = code_samples[:target_count]

    with open(OUTPUT_DIR / "code_pool.jsonl", "w", encoding="utf-8") as f:
        for s in code_samples:
            f.write(json.dumps({"content": s}, ensure_ascii=False) + "\n")
    print(f"[+] Code Pool 完成: 收集到 {len(code_samples)} 筆樣本。")


# =====================================================================
# 2. 收集 Schema Pool (參數化高保真 Tool 規格生成引擎)
# =====================================================================
def collect_schema_pool(target_count=1000):
    print("[*] 正在生成標準 Tool JSON Schema 契約 (Schema Pool)...")
    schema_samples = []

    domain_tools = [
        ("dispatch_logistics_order", "調度物流配送訂單至外部車隊系統", [
            ("order_id", "string", "訂單唯一識別碼", True, None),
            ("priority_level", "integer", "急件優先等級", True, [1, 2, 3]),
            ("is_refrigerated", "boolean", "是否需要冷鏈", True, None),
            ("warehouse_code", "string", "目標卸貨倉", False, None)
        ]),
        ("adjust_chamber_temperature", "調節指定冷鏈庫房之溫控設備目標溫度", [
            ("chamber_id", "string", "庫房單元編號", True, None),
            ("target_temp_c", "number", "設定溫度數值", True, None),
            ("cooling_mode", "string", "製冷運作模式", False, ["ECO", "TURBO", "DEFROST"])
        ]),
        ("query_sensor_metrics", "檢索指定感測器之即時遙測指標數據", [
            ("sensor_id", "string", "感測器硬體序號", True, None),
            ("time_window_min", "integer", "查詢時間跨度(分鐘)", True, [5, 15, 30, 60]),
            ("include_anomaly", "boolean", "是否過濾異常特徵", False, None)
        ]),
        ("execute_agv_mission", "指派自主搬運自走車執行托盤移轉任務", [
            ("agv_id", "string", "車輛代號", True, None),
            ("source_bay", "string", "起始貨位", True, None),
            ("dest_bay", "string", "目的貨位", True, None),
            ("weight_limit_kg", "number", "最大承重限制", False, None)
        ])
    ]

    for _ in range(target_count):
        tool_name, desc, fields = random.choice(domain_tools)
        # 隨機抽樣部分欄位構造多樣性
        chosen_fields = random.sample(fields, k=random.randint(2, len(fields)))
        
        properties = {}
        required = []
        for f_name, f_type, f_desc, is_req, enum_vals in chosen_fields:
            prop_def = {"type": f_type, "description": f_desc}
            if enum_vals:
                prop_def["enum"] = enum_vals
            properties[f_name] = prop_def
            if is_req:
                required.append(f_name)

        schema_obj = {
            "name": f"{tool_name}_{random.randint(1, 99)}",
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }
        
        schema_json = json.dumps(schema_obj, ensure_ascii=False, indent=2)
        if random.random() > 0.5:
            schema_samples.append(f"```json\n{schema_json}\n```")
        else:
            schema_samples.append(schema_json)

    with open(OUTPUT_DIR / "schema_pool.jsonl", "w", encoding="utf-8") as f:
        for s in schema_samples:
            f.write(json.dumps({"content": s}, ensure_ascii=False) + "\n")
    print(f"[+] Schema Pool 完成: 收集到 {len(schema_samples)} 筆規格。")


# =====================================================================
# 3. 收集 Data Pool (多樣態結構化資料實例)
# =====================================================================
def collect_data_pool(target_count=1000):
    print("[*] 正在生成業務資料實例 (Data Pool)...")
    data_samples = []

    domain_fields = [
        ["order_id", "weight_kg", "amount", "properties"],
        ["node_id", "temp_c", "humidity_pct", "voltage"],
        ["sensor_id", "fan_speed_rpm", "pressure_kpa", "status"],
        ["device_id", "cpu_util", "mem_mb", "is_healthy"]
    ]

    for _ in range(target_count):
        fields = random.choice(domain_fields)
        row_count = random.randint(2, 6)
        rows = []
        for _ in range(row_count):
            row = {}
            for f in fields:
                if "id" in f:
                    row[f] = f"SN-{random.randint(100, 999)}"
                elif "temp" in f or "voltage" in f or "weight" in f:
                    row[f] = round(random.uniform(-20.0, 50.0), 1)
                elif "amount" in f or "rpm" in f or "mem" in f:
                    row[f] = random.randint(100, 3000)
                elif "is_" in f:
                    row[f] = random.choice([True, False])
                else:
                    row[f] = random.choice(["standard", "frozen", "fragile", "warning"])
            rows.append(row)

        json_str = json.dumps(rows, ensure_ascii=False, indent=2)
        if random.random() > 0.5:
            data_samples.append(f"```json\n{json_str}\n```")
        else:
            data_samples.append(json_str)

    with open(OUTPUT_DIR / "data_pool.jsonl", "w", encoding="utf-8") as f:
        for s in data_samples:
            f.write(json.dumps({"content": s}, ensure_ascii=False) + "\n")
    print(f"[+] Data Pool 完成: 收集到 {len(data_samples)} 筆資料實例。")


# =====================================================================
# 4. 收集 Narrative Pool (提示詞指令、日誌與巡檢散文)
# =====================================================================
def collect_narrative_pool(target_count=1000):
    print("[*] 正在收集自然語言任務指令與敘述 (Narrative Pool)...")
    narratives = [
        "系統排程與自動化配送任務清單已生成，請依據以下工具規格與即時庫存資料執行調度。",
        "今日上午 10:45 進行冷庫全面複檢，現場抽風機轉速下降 25%，請務必於 18:30 前完成調溫操作。",
        "請仔細審核以下各單元數據，切勿遺失任何警報指標，依任務指令執行回傳。",
        "所有即時盤點數值均已匯入，請針對需要冷凍的貨物進行特別標記處理。",
        "北區冷庫單元 SN-A05 發生溫控器偏移，目前室內溫度來到 -12.1 度，預計產生 45000 元庫損風險。",
        "東區危險品庫房現場抽風機異常，請調派維修人員在 30 分鐘內前往巡檢確認。",
        "請根據提供的即時資料矩陣，計算整體配送能耗並產生分析結論。"
    ]
    # 擴展合成多樣性
    expanded_samples = []
    while len(expanded_samples) < target_count:
        base = random.choice(narratives)
        expanded_samples.append(base)

    with open(OUTPUT_DIR / "narrative_pool.jsonl", "w", encoding="utf-8") as f:
        for s in expanded_samples:
            f.write(json.dumps({"content": s}, ensure_ascii=False) + "\n")
    print(f"[+] Narrative Pool 完成: 收集到 {len(expanded_samples)} 筆敘述。")


if __name__ == "__main__":
    collect_code_pool()
    collect_schema_pool()
    collect_data_pool()
    collect_narrative_pool()
    print("\n[🎉] 四大特徵池全部生成完畢，存放於 data/ 目錄下。")