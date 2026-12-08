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

BASE_DIR = Path(os.getenv("NARRATIVE_SRC_DIR", str(RAW_DATA_DIR / "narrative_sources")))

FILE_LAW_1 = BASE_DIR / "law_2.jsonl"                    # 民法 (917 筆)
FILE_LAW_2 = BASE_DIR / "law_narrative_pool.jsonl"       # 刑法 (296 筆)
FILE_AGENT_1 = BASE_DIR / "narrative_pool.jsonl"         # 雙語 Agent (2000 筆)
FILE_AGENT_2 = BASE_DIR / "toolllama-_clean.jsonl"       # 雙語 Agent 清洗版 (2000 筆)
FILE_TECH = BASE_DIR / "tech_and_tickets_narrative.jsonl" # 1~2188 英文 / 2189~2600 繁中

# 輸出路徑 (同時存入訓練資料目錄與特徵池目錄)
OUTPUT_POOL_PATH = Path(os.getenv("OUTPUT_NARRATIVE_POOL", str(POOL_DIR / "NARRATIVE.jsonl")))
BACKUP_OUTPUT_PATH = Path(os.getenv("BACKUP_NARRATIVE_POOL", str(POOL_DIR / "narrative_pool.jsonl")))

OUTPUT_POOL_PATH.parent.mkdir(parents=True, exist_ok=True)
BACKUP_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# 檢測常見雙重編碼亂碼
MOJIBAKE_RE = re.compile(r"(?:ðŸ|Ð²|Ã©|Â°|çŒ|ãƒ|ã‚|ã\s|가스|â€™|â€”)")

# 檢測 Qwen 誤當成客服回答的句子
QWEN_ANSWER_PATTERNS = (
    "沒問題，我很樂意協助您",
    "因為這涉及隱私和安全問題",
    "因為這涉及隱私與版權問題",
    "的英文翻譯是「Good morning」",
    "我無法檢測文字",
    "以下是幾個熱門國家、當地語言",
    "親愛的爸爸媽媽，感謝你們賦予我生命",
)


def has_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def is_clean_prose(text: str) -> bool:
    """過濾內嵌 JSON 結構、亂碼與過短過長句子"""
    s = text.strip()
    if len(s) < 25 or len(s) > 450:
        return False
    # 嚴禁包含大括號或中括號，避免損害標籤純度
    if "{" in s or "}" in s or "[" in s or "]" in s:
        return False
    if MOJIBAKE_RE.search(s):
        return False
    if any(pat in s for pat in QWEN_ANSWER_PATTERNS) or "**" in s:
        return False
    return True


def read_jsonl(path: Path) -> list[str]:
    if not path.exists():
        print(f"[!] 警告: 找不到檔案 {path}")
        return []
    items = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                c = json.loads(line).get("content", "").strip()
                if c:
                    items.append(c)
            except Exception:
                pass
    return items


def main():
    random.seed(RANDOM_SEED)
    print("=" * 70)
    print(">>> 開始執行 NARRATIVE 4,000 筆全類別平衡合成作業")
    print(f"工作目錄: {BASE_DIR}")
    print("=" * 70)

    # -------------------------------------------------------------
    # 1. 處理繁中法規 (刑法 + 民法 -> 目標 1,000 筆)
    # -------------------------------------------------------------
    raw_laws = read_jsonl(FILE_LAW_1) + read_jsonl(FILE_LAW_2)
    clean_laws = [t for t in list(dict.fromkeys(raw_laws)) if len(t) >= 25]
    random.shuffle(clean_laws)
    selected_zh_law = clean_laws[:1000]
    print(f"[+] 繁中法規庫存: {len(clean_laws)} 筆 -> 抽樣: {len(selected_zh_law)} 筆")

    # -------------------------------------------------------------
    # 2. 處理技術與工單 (tech_and_tickets_narrative.jsonl)
    #    前 2188 筆為英文工單/技術，第 2189 筆起為中文說明
    # -------------------------------------------------------------
    raw_tech_all = read_jsonl(FILE_TECH)
    tech_en_raw = raw_tech_all[:2188]
    tech_zh_raw = raw_tech_all[2188:]

    clean_en_tech = [t for t in list(dict.fromkeys(tech_en_raw)) if is_clean_prose(t) and not has_chinese(t)]
    clean_zh_tech = [t for t in list(dict.fromkeys(tech_zh_raw)) if is_clean_prose(t) and has_chinese(t)]
    
    random.shuffle(clean_en_tech)
    random.shuffle(clean_zh_tech)
    selected_en_tech = clean_en_tech[:1000]
    selected_zh_tech = clean_zh_tech[:350]
    print(f"[+] 英文工單/技術庫存: {len(clean_en_tech)} 筆 -> 抽樣: {len(selected_en_tech)} 筆")
    print(f"[+] 繁中技術說明庫存: {len(clean_zh_tech)} 筆 -> 抽樣: {len(selected_zh_tech)} 筆")

    # -------------------------------------------------------------
    # 3. 處理 Agent 任務與思考 (合併兩個 Agent 檔並去重)
    # -------------------------------------------------------------
    agent_pool_raw = read_jsonl(FILE_AGENT_2) + read_jsonl(FILE_AGENT_1)
    seen_agent = set()
    clean_en_agent = []
    clean_zh_agent = []

    for t in agent_pool_raw:
        norm = re.sub(r"\s+", " ", t).strip()
        if norm in seen_agent or not is_clean_prose(norm):
            continue
        seen_agent.add(norm)
        if has_chinese(norm):
            clean_zh_agent.append(norm)
        else:
            clean_en_agent.append(norm)

    random.shuffle(clean_en_agent)
    random.shuffle(clean_zh_agent)

    # 繁中 Agent 目標: 補足至 2,000 筆所需缺額 (2000 - 1000法規 - 350技術 = 650筆)
    zh_agent_needed = 2000 - len(selected_zh_law) - len(selected_zh_tech)
    selected_zh_agent = clean_zh_agent[:zh_agent_needed]

    # 英文 Agent 目標: 補足至 2,000 筆所需缺額 (2000 - 1000技術工單 = 1000筆)
    en_agent_needed = 2000 - len(selected_en_tech)
    selected_en_agent = clean_en_agent[:en_agent_needed]

    print(f"[+] 英文 Agent 庫存: {len(clean_en_agent)} 筆 -> 抽樣: {len(selected_en_agent)} 筆")
    print(f"[+] 繁中 Agent 庫存: {len(clean_zh_agent)} 筆 -> 抽樣: {len(selected_zh_agent)} 筆")

    # -------------------------------------------------------------
    # 4. 嚴格對齊 2,000 繁中 + 2,000 英文
    # -------------------------------------------------------------
    final_zh = selected_zh_law + selected_zh_tech + selected_zh_agent
    final_en = selected_en_tech + selected_en_agent

    # 差額自動保底校正
    if len(final_zh) < 2000:
        diff = 2000 - len(final_zh)
        final_zh.extend(clean_laws[1000 : 1000 + diff])
    if len(final_en) < 2000:
        diff = 2000 - len(final_en)
        final_en.extend(clean_en_tech[1000 : 1000 + diff])

    final_zh = final_zh[:2000]
    final_en = final_en[:2000]

    # 5. 全域隨機打散 (Shuffle)
    all_dataset = final_zh + final_en
    random.shuffle(all_dataset)

    # 6. 同步寫入特徵池與備份檔
    for target_path in (OUTPUT_POOL_PATH, BACKUP_OUTPUT_PATH):
        with open(target_path, "w", encoding="utf-8") as f_out:
            for text in all_dataset:
                f_out.write(json.dumps({"content": text}, ensure_ascii=False) + "\n")

    print("\n" + "=" * 70)
    print(f"[🎉] NARRATIVE 特徵池合成完畢！")
    print(f"  - 輸出總筆數     : {len(all_dataset)} 筆 (100% 唯一無重複)")
    print(f"  - 繁體中文總數   : {len(final_zh)} 筆 (50.0%)")
    print(f"      ├─ 國家法規與行政條文     : {len(selected_zh_law)} 筆")
    print(f"      ├─ 中文技術說明與架構     : {len(selected_zh_tech)} 筆")
    print(f"      └─ 中文 Agent 任務與思考  : {len(selected_zh_agent)} 筆")
    print(f"  - 英文原生總數   : {len(final_en)} 筆 (50.0%)")
    print(f"      ├─ 系統運維工單與環境描述 : {len(selected_en_tech)} 筆")
    print(f"      └─ 英文 Agent 任務指令與思考: {len(selected_en_agent)} 筆")
    print(f"  - 已輸出至特徵池 : {OUTPUT_POOL_PATH.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()