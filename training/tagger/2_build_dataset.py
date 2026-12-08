import json
import os
import random
from pathlib import Path
from transformers import AutoTokenizer

random.seed(42)

# 1. 路徑設定：讀取四大特徵池 (可透過環境變數 RAW_POOL_DIR 指定)，輸出至 training/tagger/data
CURRENT_DIR = Path(__file__).resolve().parent
RAW_POOL_DIR = Path(os.getenv("RAW_POOL_DIR", str(CURRENT_DIR / "data")))
DATA_DIR = CURRENT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TOKENIZER_NAME = "google-bert/bert-base-chinese"
print(f"[*] 正在載入分詞器: {TOKENIZER_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

LABELS = ["O", "B-CODE", "I-CODE", "B-SCHEMA", "I-SCHEMA", "B-DATA", "I-DATA"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def load_category_pool(pool_dir: Path, keyword: str) -> list[str]:
    """自動搜尋包含關鍵字的 jsonl 檔案，並同時相容 'content' 與 'text' 欄位"""
    matched_files = [
        f for f in pool_dir.glob("*.jsonl")
        if keyword.lower() in f.stem.lower()
    ]
    if not matched_files:
        raise FileNotFoundError(f"在 {pool_dir} 中找不到包含 '{keyword}' 的 .jsonl 檔案！")
    
    target_file = matched_files[0]
    items = []
    with open(target_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            # 相容 {"content": ...} 與 {"text": ...} 兩種格式
            val = obj.get("content") or obj.get("text")
            if val and isinstance(val, str) and val.strip():
                items.append(val.strip())
    print(f"    [+] 載入 {keyword:<10} 池 ({target_file.name}): 共 {len(items)} 筆")
    return items


print(f"[*] 正在從 {RAW_POOL_DIR} 載入四大特徵池...")
code_pool = load_category_pool(RAW_POOL_DIR, "code")
schema_pool = load_category_pool(RAW_POOL_DIR, "schema")
data_pool = load_category_pool(RAW_POOL_DIR, "data")
narrative_pool = load_category_pool(RAW_POOL_DIR, "narrative")


def trim_segment_to_fit(text: str, ent_type: str, max_chars: int = 380) -> str:
    """
    將過長的單一區塊按行裁剪，確保 512 tokens 視窗內能塞入 3~5 個不同類別區塊，
    避免第一個區塊就把 512 tokens 塞滿導致後續區塊全被截斷。
    """
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    if len(lines) > 2:
        kept = []
        curr_len = 0
        for line in lines:
            if curr_len + len(line) > max_chars and len(kept) >= 2:
                break
            kept.append(line)
            curr_len += len(line) + 1
        text = "\n".join(kept)
    else:
        text = text[:max_chars]
    return text.strip()


def maybe_wrap_markdown_fence(text: str, ent_type: str) -> str:
    """以一定機率為區塊加上或保持 Markdown Code Fence，強化真實 Prompt 邊界魯棒性"""
    if text.startswith("```"):
        return text
    r = random.random()
    if ent_type == "CODE" and r < 0.35:
        lang = random.choice(["python", "sql", "bash", ""])
        return f"```{lang}\n{text}\n```"
    elif ent_type == "SCHEMA" and r < 0.30:
        return f"```json\n{text}\n```"
    elif ent_type == "DATA" and r < 0.25:
        lang = random.choice(["json", "csv", ""])
        return f"```{lang}\n{text}\n```"
    return text


def generate_sample():
    """動態組裝 3~5 個區塊，模擬真實多模態 Prompt 結構"""
    pattern_Choice = random.choice([
        ["NARRATIVE", "SCHEMA", "NARRATIVE", "DATA", "NARRATIVE"],
        ["NARRATIVE", "CODE", "NARRATIVE", "DATA"],
        ["NARRATIVE", "SCHEMA", "CODE", "NARRATIVE"],
        ["CODE", "NARRATIVE", "SCHEMA", "DATA"],
        ["NARRATIVE", "DATA", "NARRATIVE", "CODE"],
        ["NARRATIVE", "SCHEMA", "DATA", "CODE", "NARRATIVE"],
    ])
    # 30% 機率完全隨機打亂順序
    if random.random() < 0.3:
        random.shuffle(pattern_Choice)

    pool_map = {
        "NARRATIVE": narrative_pool,
        "CODE": code_pool,
        "SCHEMA": schema_pool,
        "DATA": data_pool,
    }

    # 根據區塊數量動態分配每塊字元上限，確保總長落在 ~450 tokens 內
    per_block_char_limit = 950 // len(pattern_Choice)

    full_text = ""
    entities = []  # (start_char, end_char, ent_type, block_id)

    for block_id, ent_type in enumerate(pattern_Choice):
        raw_seg = random.choice(pool_map[ent_type])
        seg = trim_segment_to_fit(raw_seg, ent_type, max_chars=per_block_char_limit)
        if ent_type != "NARRATIVE":
            seg = maybe_wrap_markdown_fence(seg, ent_type)

        # 隨機選擇真實 Prompt 分隔符 (\n 或 \n\n)
        sep = random.choice(["\n", "\n\n"]) if full_text else ""
        start_char = len(full_text) + len(sep)
        full_text += sep + seg
        end_char = len(full_text)

        if ent_type != "NARRATIVE":
            entities.append((start_char, end_char, ent_type, block_id))

    return full_text, entities


def align_tokens_and_labels(text: str, entities: list, max_length: int = 512):
    encoding = tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        return_offsets_mapping=True,
        return_tensors=None,
    )

    offset_mapping = encoding["offset_mapping"]
    labels = [-100] * len(offset_mapping)

    # 【關鍵修復】：使用 prev_block_id 追蹤區塊邊界，確保每個實體區塊的第一個有效 Token 必為 B-{TYPE}
    prev_block_id = None

    for idx, (tok_start, tok_end) in enumerate(offset_mapping):
        if tok_start == tok_end:  # [CLS], [SEP], [PAD]
            prev_block_id = None
            continue

        assigned = "O"
        matched_block_id = None

        for ent_start, ent_end, ent_type, block_id in entities:
            # 只要 Token 與實體區間有重疊且中心點落在區間內，即歸屬該實體
            tok_mid = (tok_start + tok_end) / 2.0
            if ent_start <= tok_mid <= ent_end:
                matched_block_id = block_id
                if prev_block_id != block_id:
                    assigned = f"B-{ent_type}"
                else:
                    assigned = f"I-{ent_type}"
                break

        prev_block_id = matched_block_id
        labels[idx] = LABEL2ID[assigned]

    # 移除不需要存入檔案的 offset_mapping (並交由 DataCollator 動態 Padding 節省磁碟與記憶體)
    encoding.pop("offset_mapping", None)
    encoding["labels"] = labels
    return dict(encoding)


def build_dataset(total_samples: int = 8000):
    print(f"\n[*] 正在合成 {total_samples} 筆高密度邊界訓練/驗證資料集...")
    dataset_records = []

    for i in range(total_samples):
        text, entities = generate_sample()
        encoded = align_tokens_and_labels(text, entities)
        dataset_records.append(encoded)
        if (i + 1) % 1000 == 0:
            print(f"    -> 已完成 {i + 1} / {total_samples} 筆處理")

    split_idx = int(total_samples * 0.90)  # 7200 筆訓練，800 筆驗證
    train_data = dataset_records[:split_idx]
    val_data = dataset_records[split_idx:]

    train_path = DATA_DIR / "train_dataset.json"
    val_path = DATA_DIR / "val_dataset.json"

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_data, f)

    print(f"\n[🎉] 資料集產出完成！")
    print(f"    - 訓練集: {train_path} ({len(train_data)} 筆)")
    print(f"    - 驗證集: {val_path} ({len(val_data)} 筆)")


if __name__ == "__main__":
    build_dataset(total_samples=8000)