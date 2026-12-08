import json
import os
from pathlib import Path
import re
import time
import requests

# =====================================================================
# 路徑與模型配置（預設相對專案根目錄，可透過環境變數覆寫）
# =====================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", str(PROJECT_ROOT / "training" / "tagger" / "data" / "raw")))

INPUT_FILE = Path(
    os.getenv("TRANSLATE_INPUT_FILE", str(RAW_DATA_DIR / "narrative_sources" / "toolllama_raw.jsonl"))
)
OUTPUT_FILE = Path(
    os.getenv("TRANSLATE_OUTPUT_FILE", str(RAW_DATA_DIR / "narrative_sources" / "toolllama-_clean.jsonl"))
)

OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen27b-iq2:latest")

SPLIT_INDEX = 1000  # 前 1000 筆保留英文，第 1001 筆起轉為繁體中文

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# 加上 /no_think 強制關閉 Qwen 系列模型的內建推理鏈
SYSTEM_PROMPT = """/no_think
你是一個精準的繁體中文（台灣語境）翻譯器。
請直接將使用者的英文句子翻譯為繁體中文，嚴格遵守：
1. 絕對只輸出最終的繁體中文翻譯結果，禁止輸出任何思考過程、規則分析或解釋。
2. 保持所有函數名稱、API名稱、JSON參數與鍵名（如 'get_all_players_for_free_nba', 'code', 'is_id', '{"number": "1729"}'）為原英文。
3. 保持所有品牌、人名、地名代號與數字（如 'nike', 'Chuck Norris', '1990', '1729'）不變。"""


def clean_model_output(raw_text: str) -> str:
    """清理模型輸出之殘留思考標籤與外層多餘引號"""
    s = raw_text.strip()

    # 1. 若有 </think> 標籤（包含開頭 <think> 被模板隱藏的情況），只取標籤後的正文
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    s = re.sub(r"<think>.*", "", s, flags=re.DOTALL).strip()

    # 2. 移除常見廢話前綴
    s = re.sub(r"^(繁體中文翻譯|中文翻譯|翻譯結果|翻譯)[：:]\s*", "", s).strip()

    # 3. 若模型輸出多行分析，取最後一個含有中文字的有效段落
    if "\n" in s and ("Let me" in s or "The user" in s or "→" in s):
        lines = [line.strip() for line in s.splitlines() if line.strip()]
        zh_lines = [
            line for line in lines
            if re.search(r"[\u4e00-\u9fff]", line)
            and not any(k in line for k in ("Let me", "The user", "→", "Rule "))
        ]
        if zh_lines:
            s = zh_lines[-1]

    # 4. 僅在頭尾成對時才剝除外層雙引號，避免誤刪句子內部的單引號參數 (如 '1729')
    if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
        s = s[1:-1].strip()

    return s


def is_valid_zh_translation(text: str) -> bool:
    """檢驗是否為合格的繁體中文翻譯（含中文且無英文思考洩漏）"""
    if not text:
        return False
    # 必須包含至少 4 個中文字元
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    if len(zh_chars) < 4:
        return False
    # 嚴禁包含英文 CoT 洩漏特徵詞
    cot_leaks = (
        "The user wants",
        "Let me analyze",
        "Let me translate",
        "Here's the translation",
        "Here is the translation",
    )
    if any(leak.lower() in text.lower() for leak in cot_leaks):
        return False
    return True


def translate_stateless(session: requests.Session, english_text: str) -> tuple[str, bool]:
    """使用無狀態請求翻譯單句，設定 num_ctx=1024 與 think=False 確保極速且不爆顯存"""
    payload = {
        "model": MODEL_NAME,
        "think": False,  # 關閉 Ollama 思考模式
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "I am calling the 'get_math_fact_for_numbers' API with the argument {'number': '1729'}."
            },
            {
                "role": "assistant",
                "content": "我正在使用參數 {'number': '1729'} 調用 'get_math_fact_for_numbers' API。"
            },
            {"role": "user", "content": f"/no_think\n{english_text}"}
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 1024,     # 嚴格限制上下文視窗，保護 VRAM
            "num_predict": 512,  # 預留充足生成空間避免句子腰斬
            "seed": 42
        }
    }

    for attempt in range(2):
        try:
            resp = session.post(OLLAMA_CHAT_URL, json=payload, timeout=90)
            resp.raise_for_status()
            raw_res = resp.json().get("message", {}).get("content", "")
            cleaned = clean_model_output(raw_res)

            if is_valid_zh_translation(cleaned):
                return cleaned, True
        except Exception as e:
            print(f"    [!] 第 {attempt + 1} 次請求異常: {e}")
            time.sleep(0.5)

    # 若兩次皆失敗，退回英文原文並標記失敗
    return english_text, False


def main():
    if not INPUT_FILE.exists():
        print(f"[!] 找不到輸入檔案: {INPUT_FILE}")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        input_lines = [line.strip() for line in f if line.strip()]

    total_samples = len(input_lines)

    # 檢查是否已有部分完成之輸出檔（支援斷點續傳）
    done_count = 0
    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            done_count = sum(1 for line in f if line.strip())

    print("=" * 70)
    print(f"[*] 來源檔案 : {INPUT_FILE}")
    print(f"[*] 輸出檔案 : {OUTPUT_FILE}")
    print(f"[*] 總樣本數 : {total_samples} 筆 (前 {SPLIT_INDEX} 筆英文 / 後 {max(0, total_samples - SPLIT_INDEX)} 筆繁中)")
    if done_count > 0:
        print(f"[*] 偵測到既有進度：已完成 {done_count} 筆，將從第 {done_count + 1} 筆自動續傳！")
    print("=" * 70)

    en_kept = 0
    zh_success = 0
    zh_fallback = 0

    # 使用 "a" 追加模式配合斷點續傳
    with requests.Session() as session, open(OUTPUT_FILE, "a", encoding="utf-8") as f_out:
        for idx in range(done_count, total_samples):
            line = input_lines[idx]
            try:
                record = json.loads(line)
                content = record.get("content", "").strip()
            except Exception:
                continue

            if not content:
                continue

            # 前 1000 筆：直接保留英文
            if idx < SPLIT_INDEX:
                f_out.write(json.dumps({"content": content}, ensure_ascii=False) + "\n")
                en_kept += 1
                if (idx + 1) % 250 == 0 or idx == SPLIT_INDEX - 1:
                    f_out.flush()
                    print(f"[{idx + 1}/{total_samples}] (英) 已快速寫入前段英文樣本...")

            # 第 1001 筆起：翻譯為繁體中文
            else:
                t0 = time.perf_counter()
                zh_text, ok = translate_stateless(session, content)
                dt = time.perf_counter() - t0

                f_out.write(json.dumps({"content": zh_text}, ensure_ascii=False) + "\n")
                f_out.flush()  # 每筆即時落盤，隨時可打開檔案查看或中斷

                if ok:
                    zh_success += 1
                    # 前 3 筆中文印出完整句子以便人工即時確認品質
                    if idx < SPLIT_INDEX + 3:
                        print(f"\n[{idx + 1}/{total_samples}] ★ 品質抽查 ({dt:.2f}s):")
                        print(f"  原文: {content}")
                        print(f"  譯文: {zh_text}\n")
                    else:
                        print(f"[{idx + 1}/{total_samples}] (中 | {dt:.2f}s) {zh_text[:48]}...")
                else:
                    zh_fallback += 1
                    print(f"[{idx + 1}/{total_samples}] [!] 翻譯未通過檢驗，已保留英文原文。")

    print("\n" + "=" * 70)
    print("[🎉] 資料集轉換作業結束！")
    print(f"  - 本次保留英文筆數 : {en_kept}")
    print(f"  - 本次成功中譯筆數 : {zh_success}")
    if zh_fallback > 0:
        print(f"  - 異常退回英文筆數 : {zh_fallback}")
    print(f"  - 最終輸出檔案路徑 : {OUTPUT_FILE.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()