import json
import os
import re
from pathlib import Path
from pypdf import PdfReader

# =====================================================================
# 路徑配置：可直接指向「單一 PDF 檔案」或「存放多個 PDF 的資料夾」
# （預設相對專案根目錄，可透過環境變數 LAW_INPUT_PATH / LAW_OUTPUT_JSONL 覆寫）
# =====================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", str(PROJECT_ROOT / "training" / "tagger" / "data" / "raw")))

INPUT_PATH = Path(os.getenv("LAW_INPUT_PATH", str(RAW_DATA_DIR / "law_pdfs")))
OUTPUT_JSONL = Path(os.getenv("LAW_OUTPUT_JSONL", str(RAW_DATA_DIR / "narrative_sources" / "law_2.jsonl")))

MIN_MERGE_CHARS = 85   # 短條文若低於此字數，嘗試與相鄰短條文合併
MAX_CHUNK_CHARS = 320  # 單筆最大字元數（約 300 tokens，保留充足空間給 512 視窗拼接）

# 1. 頁首頁尾與頁碼雜訊過濾正則
PAGE_NOISE_RE = re.compile(
    r"^("
    r"第\s*\d+\s*頁.*|"
    r"Page\s*\d+.*|"
    r"-\s*\d+\s*-|"
    r"\d+\s*/\s*\d+|"
    r"\d+|"  # 純數字頁碼行
    r"全國法規資料庫.*|"
    r"https?://\S+"
    r")$",
    re.IGNORECASE,
)

# 2. 結構行精準判定正則
# (A) 法規標頭 (法規名稱、修正日期等)
META_HEADER_RE = re.compile(r"^(法規名稱|修正日期|公布日期|訂定日期|發文字號)\s*[：:]")
# (B) 編、章、節標題 (如 "第 一 編 總則", "第 一 章 法例")
CHAPTER_HEADER_RE = re.compile(
    r"^第\s*[一二三四五六七八九十百\d]+\s*[編章節](?:之[一二三四五六七八九十\d]+)?(?:\s+.*|$)"
)
# (C) 正式條號：全國法規為阿拉伯數字 "第 1 條"、"第 185-1 條"；校規可能為 "第一條 " (後接空白或行尾，絕不接 、 及 至 之)
ARTICLE_HEADER_RE = re.compile(
    r"^第\s*(?:\d+(?:\s*-\s*\d+|\s*之\s*\d+)?|[一二三四五六七八九十百]+)\s*條(?:\s|$)"
)
# (D) 項次開頭：如 "1 行為後..." (數字 + 空白 + 非數字文字)
PARAGRAPH_START_RE = re.compile(r"^\d+\s+(?=[^\d\s])")
# (E) 款次/目開頭：如 "一、", "十一、", "(一)", "（一）"
SUBITEM_START_RE = re.compile(r"^(?:[一二三四五六七八九十百]+、|[（(][一二三四五六七八九十\d]+[)）])")


def is_structural_line(line: str) -> bool:
    """判斷該行是否為真實結構起點（而非 PDF 頁面寬度造成的折行）"""
    return bool(
        META_HEADER_RE.match(line)
        or CHAPTER_HEADER_RE.match(line)
        or ARTICLE_HEADER_RE.match(line)
        or PARAGRAPH_START_RE.match(line)
        or SUBITEM_START_RE.match(line)
    )


def clean_and_unwrap_lines(raw_text: str) -> list[str]:
    """濾除頁碼雜訊，並將 PDF 物理排版折行（如 '行為\\n人'、'第二百十\\n三條'）無縫縫合"""
    raw_lines = [line.strip() for line in raw_text.splitlines()]
    clean_lines = [line for line in raw_lines if line and not PAGE_NOISE_RE.match(line)]

    if not clean_lines:
        return []

    unwrapped: list[str] = []
    for line in clean_lines:
        if not unwrapped:
            unwrapped.append(line)
            continue

        prev = unwrapped[-1]

        # 若上一行是單純的條號（如 "第 1 條"），直接將下一行內容以空白接在條號後
        if re.match(r"^第\s*(?:\d+(?:-\d+)?|[一二三四五六七八九十百]+)\s*條$", prev):
            # 若下一行是項次 "1 ..."，保留換行以便後續按項次切分；否則直接同行接續
            if PARAGRAPH_START_RE.match(line):
                unwrapped.append(line)
            else:
                unwrapped[-1] = f"{prev} {line}"
            continue

        # 若上一行是法規標頭或編章節標題，強制換行不沾黏
        if META_HEADER_RE.match(prev) or CHAPTER_HEADER_RE.match(prev):
            unwrapped.append(line)
            continue

        # 若當前行是新的結構起點，或上一行已由句號/冒號/分號自然結束，則換行
        if is_structural_line(line) or prev.endswith(("。", "：", "！", "？")):
            unwrapped.append(line)
        else:
            # 確定為 PDF 頁面折行（包含折在句首的 "第一百三十一條、"），直接無縫接合
            unwrapped[-1] = prev + line

    return unwrapped


def parse_into_articles(unwrapped_lines: list[str]) -> list[tuple[str, list[str]]]:
    """
    將縫合後的行列表解析為獨立條文結構: [(article_header, [lines...]), ...]
    並確保「編/章/節」標題歸屬於下一個條文的前言，絕不黏在上一條的結尾。
    """
    articles: list[tuple[str, list[str]]] = []
    pending_headers: list[str] = []
    current_art_header = ""
    current_art_lines: list[str] = []

    for line in unwrapped_lines:
        # 收集法規名稱、修正日期、編章節標題，掛載到緊接著出現的第一條法規上
        if META_HEADER_RE.match(line) or CHAPTER_HEADER_RE.match(line):
            pending_headers.append(line)
            continue

        art_match = ARTICLE_HEADER_RE.match(line)
        if art_match:
            # 先儲存上一條
            if current_art_header or current_art_lines:
                articles.append((current_art_header, current_art_lines))

            current_art_header = art_match.group(0).strip()
            remainder = line[art_match.end():].strip()

            current_art_lines = []
            if pending_headers:
                current_art_lines.extend(pending_headers)
                pending_headers = []
            if remainder:
                current_art_lines.append(remainder)
        else:
            current_art_lines.append(line)

    if current_art_header or current_art_lines:
        articles.append((current_art_header, current_art_lines))

    return articles


def split_long_article(art_header: str, art_lines: list[str]) -> list[str]:
    leading_headers = []
    body_lines = []
    for line in art_lines:
        if (META_HEADER_RE.match(line) or CHAPTER_HEADER_RE.match(line)) and not body_lines:
            leading_headers.append(line)
        else:
            body_lines.append(line)

    clause_groups: list[list[str]] = []
    for line in body_lines:
        if PARAGRAPH_START_RE.match(line) or not clause_groups:
            clause_groups.append([line])
        else:
            clause_groups[-1].append(line)

    if len(clause_groups) == 1 and len(body_lines) > 1:
        clause_groups = [[line] for line in body_lines]

    chunks: list[str] = []
    current_group_lines: list[str] = []

    for group in clause_groups:
        group_str = "\n".join(group)
        candidate_str = f"{art_header} " + "\n".join(current_group_lines + [group_str])
        if current_group_lines and len(candidate_str) > MAX_CHUNK_CHARS:
            chunks.append(f"{art_header} " + "\n".join(current_group_lines))
            current_group_lines = [group_str]
        else:
            current_group_lines.append(group_str)

    if current_group_lines:
        chunks.append(f"{art_header} " + "\n".join(current_group_lines))

    # 將章節標題掛回第一個拆分塊的最頂端
    if chunks and leading_headers:
        chunks[0] = "\n".join(leading_headers) + "\n" + chunks[0]

    return chunks


def build_narrative_samples(raw_text: str) -> list[str]:
    """完整管線：斷行縫合 -> 條文解析 -> 長條文內部打包 -> 短條文相鄰合併"""
    unwrapped = clean_and_unwrap_lines(raw_text)
    articles = parse_into_articles(unwrapped)

    article_Signle_Units: list[tuple[bool, str]] = []  # (是否可與鄰居合併, 文本內容)

    for art_header, art_lines in articles:
        if not art_lines:
            continue

        # 組合成單一條文完整字串
        if art_lines[0].startswith(("法規名稱", "第 ")):
            # 若開頭帶有法規標頭或章節名，將條號放在標頭之後
            header_part = []
            body_part = []
            for l in art_lines:
                if (META_HEADER_RE.match(l) or CHAPTER_HEADER_RE.match(l)) and not body_part:
                    header_part.append(l)
                else:
                    body_part.append(l)
            body_str = f"{art_header} " + "\n".join(body_part) if art_header else "\n".join(body_part)
            full_art_str = "\n".join(header_part + [body_str]).strip()
        else:
            full_art_str = (f"{art_header} " + "\n".join(art_lines)).strip() if art_header else "\n".join(art_lines)

        # 長度適中：整條完整保留
        if len(full_art_str) <= MAX_CHUNK_CHARS:
            is_short = len(full_art_str) < MIN_MERGE_CHARS
            article_Signle_Units.append((is_short, full_art_str))
        else:
            # 超過長度上限：在該條文內部按項次打包，且拆出來的區塊不再與其他條文合併
            sub_chunks = split_long_article(art_header, art_lines)
            for sc in sub_chunks:
                article_Signle_Units.append((False, sc))

    # 合併過短的相鄰完整條文（如第 3 條 + 第 4 條，或第 7 條 + 第 8 條）
    final_samples: list[str] = []
    i = 0
    while i < len(article_Signle_Units):
        is_short, text = article_Signle_Units[i]
        if is_short and (i + 1) < len(article_Signle_Units):
            next_short, next_text = article_Signle_Units[i + 1]
            if len(text) + len(next_text) + 1 <= 260:
                final_samples.append(f"{text}\n{next_text}")
                i += 2
                continue
        final_samples.append(text)
        i += 1

    return [s for s in final_samples if len(s) >= 30]


def process_path_to_jsonl(input_path: Path, output_jsonl: Path):
    """實際讀取單一檔案或資料夾內所有 PDF/TXT，並寫入 JSONL"""
    if not input_path.exists():
        print(f"[!] 找不到輸入路徑: {input_path}")
        print("    請確認路徑是否正確，或先建立該資料夾並放入 PDF 檔案。")
        return

    files: list[Path] = []
    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(
            p for p in input_path.rglob("*")
            if p.suffix.lower() in (".pdf", ".txt") and p.resolve() != output_jsonl.resolve()
        )

    if not files:
        print(f"[!] 在 {input_path} 中找不到任何 .pdf 或 .txt 檔案！")
        return

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    total_written = 0
    seen_samples = set()

    with open(output_jsonl, "w", encoding="utf-8") as f_out:
        for file_path in files:
            print(f"[*] 正在處理檔案: {file_path.name} ...")
            try:
                if file_path.suffix.lower() == ".pdf":
                    reader = PdfReader(str(file_path))
                    raw_text = "\n".join(page.extract_text() or "" for page in reader.pages)
                else:
                    raw_text = file_path.read_text(encoding="utf-8", errors="ignore")

                samples = build_narrative_samples(raw_text)
                file_added = 0
                for s in samples:
                    if s not in seen_samples:
                        seen_samples.add(s)
                        f_out.write(json.dumps({"content": s}, ensure_ascii=False) + "\n")
                        file_added += 1
                        total_written += 1

                print(f"    -> 成功提取 {file_added} 筆法規散文樣本")
            except Exception as e:
                print(f"    [!] 讀取 {file_path.name} 失敗: {e}")

    print("\n" + "=" * 65)
    print(f"[🎉] 全部處理完成！共寫入 {total_written} 筆樣本至:")
    print(f"    {output_jsonl.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    process_path_to_jsonl(INPUT_PATH, OUTPUT_JSONL)