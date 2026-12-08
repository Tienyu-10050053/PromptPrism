import json
import os
import random
from typing import List, Dict, Any

def rows_to_raw_markdown_rows(rows: List[List[Any]]) -> str:
    """純 Markdown 資料列（不含表頭與分隔線）"""
    lines = []
    for r in rows:
        row_str = "| " + " | ".join(str(cell).strip() for cell in r) + " |"
        lines.append(row_str)
    return "\n".join(lines)

def rows_to_pure_csv(rows: List[List[Any]]) -> str:
    """純 CSV 資料列（無 Header）"""
    lines = []
    for r in rows:
        row_str = ",".join(
            f'"{str(cell)}"' if ("," in str(cell) or '"' in str(cell)) else str(cell)
            for cell in r
        )
        lines.append(row_str)
    return "\n".join(lines)

def rows_to_json_records(header: List[str], rows: List[List[Any]]) -> str:
    """結構化 JSON 資料池"""
    records = []
    for r in rows:
        record = {str(h): cell for h, cell in zip(header, r)}
        records.append(record)
    return json.dumps(records, ensure_ascii=False, indent=2)

def rows_to_kv_dump(header: List[str], rows: List[List[Any]]) -> str:
    """實體屬性堆疊格式"""
    blocks = []
    for r in rows:
        item_str = " ; ".join(f"{h}: {cell}" for h, cell in zip(header, r))
        blocks.append(f"- {item_str}")
    return "\n".join(blocks)

def process_wikisql_pure_data(
    tables_path: str,
    output_path: str,
    min_rows: int = 3,
    max_rows: int = 12
):
    """
    從 tables.jsonl 提取高密度純 DATA 訓練集
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    count = 0

    with open(tables_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line in fin:
            if not line.strip():
                continue
            table = json.loads(line)
            header = table.get("header", [])
            rows = table.get("rows", [])

            if len(rows) < min_rows:
                continue

            # 將一張大表切分成多個符合 Context Window 的連續 Data Chunk
            for i in range(0, len(rows), max_rows):
                chunk_rows = rows[i:i + max_rows]
                if len(chunk_rows) < min_rows:
                    continue

                # 隨機選擇數據載體樣式，覆蓋常見 Prompt 格式
                format_type = random.choices(
                    ["markdown_rows", "pure_csv", "json_records", "kv_dump"],
                    weights=[0.35, 0.25, 0.25, 0.15]
                )[0]

                if format_type == "markdown_rows":
                    text = rows_to_raw_markdown_rows(chunk_rows)
                elif format_type == "pure_csv":
                    text = rows_to_pure_csv(chunk_rows)
                elif format_type == "json_records":
                    text = rows_to_json_records(header, chunk_rows)
                else:
                    text = rows_to_kv_dump(header, chunk_rows)

                # 全段標註為 DATA
                sample = {
                    "id": f"wikisql_data_{table['id']}_{i}",
                    "format": format_type,
                    "text": text,
                    "spans": [
                        {
                            "start": 0,
                            "end": len(text),
                            "label": "DATA"
                        }
                    ],
                    "meta": {
                        "source": "WikiSQL",
                        "row_count": len(chunk_rows),
                        "col_count": len(header)
                    }
                }

                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1

    print(f"純 DATA 資料集建立完成：共產出 {count} 筆樣本 -> {output_path}")

if __name__ == "__main__":
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    data_root = Path(os.getenv("RAW_DATA_DIR", str(project_root / "training" / "tagger" / "data" / "raw")))

    DATA_DIR = os.getenv("WIKISQL_DIR", str(data_root / "WikiSQL-master" / "data"))
    OUTPUT_FILE = os.getenv("OUTPUT_PURE_DATA", str(data_root / "pure_data_train.jsonl"))

    tables_file = os.path.join(DATA_DIR, "train.tables.jsonl")
    if os.path.exists(tables_file):
        process_wikisql_pure_data(tables_file, OUTPUT_FILE)