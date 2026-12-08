import json
import os
import re
import random
import hashlib
from typing import List, Any

random.seed(42)

# 繁體中文欄位與實體詞庫（用於建構 40% 繁中 DATA 樣本，確保雙語平衡）
ZH_TEMPLATES = [
    {
        "headers": ["訂單編號", "客戶名稱", "產品類別", "數量", "單價(TWD)", "付款狀態", "出貨倉庫", "建立時間"],
        "gen_row": lambda i: [
            f"ORD-2026{random.randint(10000, 99999)}",
            random.choice(["台積電股份有限公司", "聯發科技", "華碩電腦", "廣達電腦", "陳冠宇", "林雅婷", "張添聿", "王建民", "富邦金控", "玉山銀行"]),
            random.choice(["AI伺服器主機板", "NVMe固態硬碟 2TB", "DDR5 64GB ECC記憶體", "工業級交換器", "光纖模組", "水冷散熱排"]),
            str(random.randint(1, 500)),
            f"{random.randint(1500, 85000):,}",
            random.choice(["已結清", "待審核", "月結30天", "分期付款", "已退款"]),
            random.choice(["桃園蘆竹倉", "新竹湖口倉", "台中港自貿倉", "台南新市倉", "台北內湖倉"]),
            f"2026-{random.randint(1,12):02d}-{random.randint(1,28):02d} {random.randint(8,22):02d}:{random.randint(0,59):02d}"
        ]
    },
    {
        "headers": ["節點ID", "主機位置", "CPU使用率", "記憶體佔用", "GPU顯存(VRAM)", "網路延遲(ms)", "狀態碼", "負責工程師"],
        "gen_row": lambda i: [
            f"node-tw-{random.randint(10, 99)}",
            random.choice(["台北機房-A區", "板橋IDC-B棟", "竹科叢集-03", "內湖雲端中心", "南港機房-R2"]),
            f"{random.uniform(5.2, 98.4):.1f}%",
            f"{random.uniform(4.0, 124.5):.1f} GB / 128 GB",
            f"{random.uniform(1.2, 23.8):.2f} GB",
            f"{random.uniform(0.8, 45.2):.1f} ms",
            random.choice(["200 OK", "200 OK", "502 Bad Gateway", "429 Too Many Requests", "504 Timeout"]),
            random.choice(["李宗翰", "吳承恩", "許家豪", "蔡依林", "鄭宇軒", "楊雅筑"])
        ]
    },
    {
        "headers": ["股票代號", "公司簡稱", "收盤價", "漲跌幅", "成交量(張)", "外資買賣超", "本益比", "產業別"],
        "gen_row": lambda i: [
            random.choice(["2330", "2454", "2317", "2382", "2308", "3008", "2881", "2882", "2603", "3231"]),
            random.choice(["台積電", "聯發科", "鴻海", "廣達", "台達電", "大立光", "富邦金", "國泰金", "長榮", "緯創"]),
            f"{random.uniform(45.0, 1080.0):.2f}",
            f"{random.choice(['+', '-'])}{random.uniform(0.1, 9.8):.2f}%",
            f"{random.randint(1200, 95000):,}",
            f"{random.choice(['+', '-'])}{random.randint(100, 15000):,}",
            f"{random.uniform(8.5, 35.2):.1f}",
            random.choice(["半導體業", "電腦及週邊設備", "電子零組件", "金融保險", "航運業", "通信網路業"])
        ]
    },
    {
        "headers": ["行政區", "監測站名", "PM2.5(μg/m3)", "AQI指標", "溫度(°C)", "相對濕度", "風速(m/s)", "空氣品質等級"],
        "gen_row": lambda i: [
            random.choice(["臺北市中山區", "新北市板橋區", "桃園市中壢區", "新竹市東區", "臺中市西屯區", "高雄市前鎮區", "臺南市東區"]),
            random.choice(["中山站", "板橋站", "中壢站", "新竹站", "西屯站", "前鎮站", "臺南站", "古亭站", "松山站"]),
            str(random.randint(5, 68)),
            str(random.randint(18, 155)),
            f"{random.uniform(14.5, 34.8):.1f}",
            f"{random.randint(45, 92)}%",
            f"{random.uniform(0.5, 6.8):.1f}",
            random.choice(["良好", "普通", "對敏感族群不健康", "良好", "普通"])
        ]
    }
]

def clean_cell(val: Any) -> str:
    s = str(val)
    s = re.sub(r'\s*Category:[^,;\n|"\]]+', '', s)
    s = re.sub(r'\s*\[[a-zA-Z0-9\s]+\]', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def is_high_quality_chunk(rows: List[List[str]]) -> bool:
    total_cells = sum(len(r) for r in rows)
    if total_cells == 0:
        return False
    trivial_set = {"0", "0.0", "n/a", "none", "-", "—", "", "unknown", "tba", "bye"}
    trivial_count = sum(1 for r in rows for c in r if c.lower() in trivial_set)
    if (trivial_count / total_cells) > 0.30:
        return False
    unique_values = set(c.lower() for r in rows for c in r)
    return len(unique_values) >= total_cells * 0.45

def format_chunk(fmt: str, header: List[str], rows: List[List[str]]) -> str:
    if fmt == "markdown_rows":
        return "\n".join("| " + " | ".join(r) + " |" for r in rows)
    elif fmt == "pure_csv":
        return "\n".join(",".join(f'"{c}"' if ("," in c or '"' in c) else c for c in r) for r in rows)
    elif fmt == "pure_tsv":
        return "\n".join("\t".join(r) for r in rows)
    elif fmt == "json_2d_array":
        return "[\n  " + ",\n  ".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]"
    else:  # ndjson
        clean_h = [clean_cell(h) for h in header]
        return "\n".join(json.dumps({k: v for k, v in zip(clean_h, r)}, ensure_ascii=False) for r in rows)

def build_final_data_pool(
    tables_path: str,
    output_path: str,
    total_target: int = 3000,
    zh_ratio: float = 0.40,
    min_rows: int = 4,
    max_rows: int = 10,
    max_char_len: int = 1000
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    en_target = int(total_target * (1.0 - zh_ratio))
    zh_target = total_target - en_target

    seen_hashes = set()
    final_samples = []

    # 1. 抽取英文 WikiSQL 資料 (修復 while 迴圈變數殘留 Bug)
    en_candidates = []
    with open(tables_path, "r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            table = json.loads(line)
            raw_rows = table.get("rows", [])
            header = table.get("header", [])
            if len(raw_rows) < min_rows or len(header) < 4:
                continue

            chunk_size = random.randint(min_rows, min(max_rows, len(raw_rows)))
            start_idx = random.randint(0, len(raw_rows) - chunk_size)
            sampled_rows = [[clean_cell(c) for c in r] for r in raw_rows[start_idx:start_idx + chunk_size]]

            if is_high_quality_chunk(sampled_rows):
                en_candidates.append((header, sampled_rows))

    random.shuffle(en_candidates)

    for header, chunk in en_candidates:
        if len(final_samples) >= en_target:
            break
        fmt = random.choices(
            ["markdown_rows", "pure_csv", "pure_tsv", "json_2d_array", "ndjson"],
            weights=[0.30, 0.25, 0.15, 0.15, 0.15]
        )[0]

        # 先產生第一次字串，再檢查是否過長（徹底解決未進迴圈殘留上一次變數的 Bug）
        data_str = format_chunk(fmt, header, chunk)
        while len(data_str) > max_char_len and len(chunk) > min_rows:
            chunk = chunk[:-1]
            data_str = format_chunk(fmt, header, chunk)

        h = hashlib.md5(data_str.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            final_samples.append({"content": data_str})

    en_count = len(final_samples)

    # 2. 合成繁體中文高真實度數據列 (補足 40% 繁中比例)
    while len(final_samples) < total_target:
        tpl = random.choice(ZH_TEMPLATES)
        header = tpl["headers"]
        r_count = random.randint(min_rows, max_rows)
        chunk = [tpl["gen_row"](i) for i in range(r_count)]
        fmt = random.choices(
            ["markdown_rows", "pure_csv", "pure_tsv", "json_2d_array", "ndjson"],
            weights=[0.30, 0.25, 0.15, 0.15, 0.15]
        )[0]

        data_str = format_chunk(fmt, header, chunk)
        while len(data_str) > max_char_len and len(chunk) > min_rows:
            chunk = chunk[:-1]
            data_str = format_chunk(fmt, header, chunk)

        h = hashlib.md5(data_str.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            final_samples.append({"content": data_str})

    zh_count = len(final_samples) - en_count
    random.shuffle(final_samples)

    with open(output_path, "w", encoding="utf-8") as fout:
        for item in final_samples:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("=" * 62)
    print("[🎉] DATA 雙語特徵池建構完成！")
    print(f"  - 總輸出筆數   : {len(final_samples)} 筆 (100% 唯一無重複)")
    print(f"  - 英文 DATA 數 : {en_count} 筆 ({en_count/len(final_samples)*100:.1f}%)")
    print(f"  - 繁中 DATA 數 : {zh_count} 筆 ({zh_count/len(final_samples)*100:.1f}%)")
    print(f"  - 輸出檔案路徑 : {output_path}")
    print("=" * 62)

if __name__ == "__main__":
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    data_root = Path(os.getenv("RAW_DATA_DIR", str(project_root / "training" / "tagger" / "data" / "raw")))
    pool_dir = Path(os.getenv("RAW_POOL_DIR", str(project_root / "training" / "tagger" / "data")))

    WIKISQL_TABLES = os.getenv(
        "WIKISQL_TABLES",
        str(data_root / "WikiSQL-master" / "data" / "train.tables.jsonl"),
    )
    OUTPUT_DATA = os.getenv("OUTPUT_DATA_POOL", str(pool_dir / "DATA.jsonl"))
    build_final_data_pool(WIKISQL_TABLES, OUTPUT_DATA, total_target=3000, zh_ratio=0.40)