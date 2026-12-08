import ast
import json
import os
from pathlib import Path
import random
import re

# =====================================================================
# 路徑配置：可透過環境變數 TOOLBENCH_JSON / OUTPUT_SCHEMA_POOL 指定
# =====================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", str(PROJECT_ROOT / "training" / "tagger" / "data" / "raw")))
POOL_DIR = Path(os.getenv("RAW_POOL_DIR", str(PROJECT_ROOT / "training" / "tagger" / "data")))

INPUT_TOOLBENCH_JSON = Path(
    os.getenv("TOOLBENCH_JSON", str(RAW_DATA_DIR / "toolbench" / "toolllama_G123_dfs_train.json"))
)
OUTPUT_SCHEMA_POOL = Path(
    os.getenv("OUTPUT_SCHEMA_POOL", str(POOL_DIR / "schema_pool_from_toolllama.jsonl"))
)

OUTPUT_SCHEMA_POOL.parent.mkdir(parents=True, exist_ok=True)

TARGET_SAMPLES = 2500
RANDOM_SEED = 42


def extract_api_list_from_system(system_text: str) -> list[dict]:
  """精準提取 Specifically, you have access to the following APIs: 後面的工具清單

  使用 ast.literal_eval 解決 Python 單引號、True/False/None 解析問題
  """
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
    # ToolBench 採用 Python 字面量字串，ast.literal_eval 最安全穩健
    tools = ast.literal_eval(list_str)
    if isinstance(tools, list):
      return tools
  except Exception:
    # 若字串中夾帶無效跳脫符號，進行輕量清理後重試
    try:
      cleaned_str = (
          list_str.replace("\\n", " ")
          .replace("\\xa0", " ")
          .replace("\r", "")
          .replace("\n", "")
      )
      tools = ast.literal_eval(cleaned_str)
      if isinstance(tools, list):
        return tools
    except Exception:
      pass

  return []


def build_schema_pool():
  if not INPUT_TOOLBENCH_JSON.exists():
    print(f"[!] 找不到檔案: {INPUT_TOOLBENCH_JSON}")
    print("    請修改腳本頂部的 INPUT_TOOLBENCH_JSON 路徑。")
    return

  random.seed(RANDOM_SEED)
  print(f"[*] 讀取 ToolBench 資料: {INPUT_TOOLBENCH_JSON} ...")

  with open(INPUT_TOOLBENCH_JSON, "r", encoding="utf-8", errors="ignore") as f:
    data = json.load(f)

  seen_api_names = set()
  unique_apis = []

  print("[*] 正在解析各輪對話中的 API Schema 定義...")
  for item in data:
    conversations = item.get("conversations", [])
    if not conversations:
      continue

    # 取得第一輪 system 提示詞
    first_turn = conversations[0]
    if first_turn.get("from") == "system":
      val = first_turn.get("value", "")
      apis = extract_api_list_from_system(val)

      for api in apis:
        if not isinstance(api, dict):
          continue
        name = api.get("name", "").strip()

        # 剔除空白、非工具或萬年固定的 Finish 偽工具
        if not name or name.lower() == "finish":
          continue

        if name not in seen_api_names:
          # 確保具備標準 Schema 結構
          if "parameters" in api and isinstance(api["parameters"], dict):
            seen_api_names.add(name)
            unique_apis.append(api)

    if len(unique_apis) >= TARGET_SAMPLES * 2:
      break

  print(
      f"[+] 成功萃取出 {len(unique_apis)} 筆完全不重複的真實 API Schema 定義！"
  )

  # -------------------------------------------------------------
  # 構造四種形態的多樣化特徵（增強標註模型的泛化能力）
  # -------------------------------------------------------------
  random.shuffle(unique_apis)
  dataset = []

  for idx, api in enumerate(unique_apis):
    choice = random.random()

    # 型態 1: 標準美麗縮排 JSON（40%）
    if choice < 0.40:
      content = json.dumps(api, indent=2, ensure_ascii=False)

    # 型態 2: 單行緊湊壓縮版 Minified JSON（30%）- 模擬工程壓縮狀態
    elif choice < 0.70:
      content = json.dumps(
          api, separators=(",", ":"), ensure_ascii=False
      ).strip()

    # 型態 3: 雙工具組合陣列 Tool Array（20%）- 模擬多工具調用清單
    elif choice < 0.90:
      if idx + 1 < len(unique_apis):
        pair = [api, unique_apis[idx + 1]]
        content = json.dumps(pair, indent=2, ensure_ascii=False)
      else:
        content = json.dumps(api, indent=2, ensure_ascii=False)

    # 型態 4: 純參數欄位契約 Parameters Only（10%）- 模擬巢狀結構
    else:
      content = json.dumps(api["parameters"], indent=2, ensure_ascii=False)

    # 長度控制：濾除過長或過短片段，保留 60 ~ 1800 字元（約 50 ~ 450 tokens）
    if 60 <= len(content) <= 1800:
      dataset.append({"content": content})

    if len(dataset) >= TARGET_SAMPLES:
      break

  # 寫出特徵池檔案
  with open(OUTPUT_SCHEMA_POOL, "w", encoding="utf-8") as f_out:
    for row in dataset:
      f_out.write(json.dumps(row, ensure_ascii=False) + "\n")

  print("\n" + "=" * 65)
  print(f"[🎉] SCHEMA 特徵池構建完成！")
  print(f"  - 輸出總筆數: {len(dataset)} 筆")
  print(f"  - 儲存位置: {OUTPUT_SCHEMA_POOL.resolve()}")
  print("=" * 65)


if __name__ == "__main__":
  build_schema_pool()