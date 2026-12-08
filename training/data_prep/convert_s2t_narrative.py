import json
import os
import shutil
from pathlib import Path
from opencc import OpenCC

# =====================================================================
# 路徑配置（預設相對專案根目錄，可透過環境變數覆寫）
# =====================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
POOL_DIR = Path(os.getenv("RAW_POOL_DIR", str(PROJECT_ROOT / "training" / "tagger" / "data")))

INPUT_FILE = Path(os.getenv("NARRATIVE_INPUT_FILE", str(POOL_DIR / "NARRATIVE.jsonl")))
BACKUP_FILE = INPUT_FILE.with_suffix(INPUT_FILE.suffix + ".bak")
OUTPUT_FILE = INPUT_FILE.with_name(INPUT_FILE.stem + "_converted.jsonl")

# 轉換模式說明：
# 's2t.json'   : 簡體轉純繁體（只轉字形，不替換詞彙，最安全，不影響專有名詞）
# 's2tw.json'  : 簡體轉台灣正體（只轉標準字形）
# 's2twp.json' : 簡體轉台灣繁體並替換慣用詞（如「軟件」變「軟體」）
CONVERSION_CONFIG = "s2tw"


def main():
    if not INPUT_FILE.exists():
        print(f"[!] 找不到輸入檔案: {INPUT_FILE}")
        return

    print(f"[*] 載入 OpenCC 轉換器 (設定檔: {CONVERSION_CONFIG})...")
    cc = OpenCC(CONVERSION_CONFIG)

    print(f"[*] 正在備份原檔案至: {BACKUP_FILE} ...")
    shutil.copyfile(INPUT_FILE, BACKUP_FILE)

    total_lines = 0
    converted_lines = 0

    print(f"[*] 開始逐行轉換簡轉繁...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f_in, open(
        OUTPUT_FILE, "w", encoding="utf-8"
    ) as f_out:
        for line in f_in:
            line_str = line.strip()
            if not line_str:
                continue

            total_lines += 1
            try:
                data = json.loads(line_str)
                # 針對 content 欄位內容轉換
                if "content" in data and isinstance(data["content"], str):
                    data["content"] = cc.convert(data["content"])

                f_out.write(json.dumps(data, ensure_ascii=False) + "\n")
                converted_lines += 1

                if total_lines % 500 == 0:
                    print(f"    - 已處理 {total_lines} 行...")
            except Exception as e:
                # 若遇到非標準 JSON 行，轉為繁體後直接原樣寫出
                f_out.write(cc.convert(line_str) + "\n")

    # 以轉換後檔案替換原檔
    OUTPUT_FILE.replace(INPUT_FILE)

    print("=" * 65)
    print(f"[🎉] 簡轉繁作業完成！")
    print(f"  - 處理總筆數: {converted_lines} / {total_lines}")
    print(f"  - 原檔備份位置: {BACKUP_FILE}")
    print(f"  - 繁體化檔案: {INPUT_FILE}")
    print("=" * 65)


if __name__ == "__main__":
    main()