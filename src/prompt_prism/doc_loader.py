import os
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Dict, List, Optional, Tuple

import docx
import pandas as pd
import pypdf


def get_file_path() -> str:
    """呼叫原生檔案總管選擇檔案 (延遲匯入 tkinter 以相容無頭伺服器環境)"""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    file_path = filedialog.askopenfilename(
        title="請選擇要測試的長文件檔案",
        filetypes=[
            ("支援的文件格式", "*.txt;*.docx;*.odt;*.pdf;*.xlsx;*.xls;*.json"),
            ("文字與 JSON (*.txt;*.json)", "*.txt;*.json"),
            ("Word / Writer 文件 (*.docx;*.odt)", "*.docx;*.odt"),
            ("PDF 檔 (*.pdf)", "*.pdf"),
            ("Excel 檔 (*.xlsx;*.xls)", "*.xlsx;*.xls"),
            ("所有檔案 (*.*)", "*.*"),
        ],
    )
    root.destroy()
    return file_path


def _cluster_1d(vals: List[float], tol: float = 4.0) -> List[float]:
    """將一維座標點依容許誤差聚類，取各群平均值作為格線座標"""
    if not vals:
        return []
    s = sorted(vals)
    clusters = [[s[0]]]
    for v in s[1:]:
        if abs(v - clusters[-1][-1]) <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / len(c) for c in clusters]


def _extract_pdf_with_geometric_tables(file_path: str) -> str:
    """
    利用 pypdf 底層向量指令 (re) 與文字矩陣座標 (cm/tm) 自動重建 PDF 2D 表格為 Markdown 表格，
    支援跨列合併儲存格 (Rowspan) 自動向下填補與跨頁表格自動縫合。
    """
    reader = pypdf.PdfReader(file_path)
    page_outputs: List[str] = []
    prev_table_header: Optional[Tuple[int, List[str]]] = None

    for page in reader.pages:
        rects: List[Tuple[float, float, float, float]] = []
        spans: List[Tuple[float, float, str]] = []
        last_xy = [0.0, 0.0]

        def visitor_op(op, args, cm, tm):
            if op == b"re" and len(args) == 4:
                try:
                    x, y, w, h = [float(a) for a in args]
                    tx = x * cm[0] + y * cm[2] + cm[4]
                    ty = x * cm[1] + y * cm[3] + cm[5]
                    tw = w * cm[0]
                    th = h * cm[3]
                    if tw < 0:
                        tx += tw
                        tw = -tw
                    if th < 0:
                        ty += th
                        th = -th
                    rects.append((tx, ty, tw, th))
                except Exception:
                    pass

        def visitor_txt(text, cm, tm, font_dict, font_size):
            if not text:
                return
            raw_x, raw_y = float(tm[4]), float(tm[5])
            if raw_x == 0.0 and raw_y == 0.0:
                x, y = last_xy[0] + 0.05, last_xy[1]
            else:
                x = raw_x * cm[0] + raw_y * cm[2] + cm[4]
                y = raw_x * cm[1] + raw_y * cm[3] + cm[5]
            last_xy[0], last_xy[1] = x, y
            if text.strip():
                spans.append((x, y, text))

        try:
            page.extract_text(
                visitor_operand_before=visitor_op, visitor_text=visitor_txt
            )
        except Exception:
            prev_table_header = None
            page_outputs.append(page.extract_text() or "")
            continue

        h_segs = [(x, y, x + w) for (x, y, w, h) in rects if w > 25 and h < 3.5]
        v_segs = [(x, y, y + h) for (x, y, w, h) in rects if h > 20 and w < 3.5]

        x_bounds = (
            sorted(_cluster_1d([x for x, _, _ in v_segs], tol=4.0))
            if v_segs
            else []
        )
        y_bounds: List[float] = []
        if len(x_bounds) >= 3 and h_segs:
            main_x_min, main_x_max = x_bounds[0], x_bounds[-1]
            main_w = main_x_max - main_x_min
            valid_h_ys = [
                y
                for (x1, y, x2) in h_segs
                if min(x2, main_x_max + 5) - max(x1, main_x_min - 5) > 25
            ]
            raw_y_clusters = _cluster_1d(valid_h_ys, tol=4.0)
            for yc in sorted(raw_y_clusters, reverse=True):
                cov = sum(
                    (x2 - x1) for (x1, y, x2) in h_segs if abs(y - yc) <= 4.0
                )
                if cov >= main_w * 0.40:
                    y_bounds.append(yc)

        # 若該頁無表格格線，直接回退為一般文字抽取
        if len(y_bounds) < 3 or len(x_bounds) < 3:
            prev_table_header = None
            page_outputs.append(page.extract_text() or "")
            continue

        table_top = y_bounds[0]
        table_bottom = y_bounds[-1]
        table_height = table_top - table_bottom

        valid_x = []
        for xb in x_bounds:
            v_len = sum(
                max(0.0, min(y2, table_top + 5) - max(y1, table_bottom - 5))
                for (vx, y1, y2) in v_segs
                if abs(vx - xb) <= 4.0
            )
            if v_len >= table_height * 0.35:
                valid_x.append(xb)
        if len(valid_x) >= 3:
            x_bounds = valid_x

        table_left = x_bounds[0]
        table_right = x_bounds[-1]

        above_spans: List[Tuple[float, float, str]] = []
        below_spans: List[Tuple[float, float, str]] = []
        n_rows = len(y_bounds) - 1
        n_cols = len(x_bounds) - 1
        grid: List[List[List[Tuple[float, float, str]]]] = [
            [[] for _ in range(n_cols)] for _ in range(n_rows)
        ]

        for x, y, txt in spans:
            if y < 55.0 and txt.strip().isdigit():
                continue
            if (
                table_bottom - 3.0 <= y <= table_top + 3.0
                and table_left - 5.0 <= x <= table_right + 5.0
            ):
                r_idx = None
                for r in range(n_rows):
                    if y_bounds[r] + 2.0 >= y >= y_bounds[r + 1] - 2.0:
                        r_idx = r
                        break
                c_idx = None
                for c in range(n_cols):
                    left_b = x_bounds[c] - 3.0 if c == 0 else x_bounds[c] - 1.5
                    right_b = (
                        x_bounds[c + 1] + 5.0
                        if c == n_cols - 1
                        else x_bounds[c + 1] - 1.5
                    )
                    if left_b <= x < right_b:
                        c_idx = c
                        break
                if r_idx is not None and c_idx is not None:
                    grid[r_idx][c_idx].append((y, x, txt))
                elif y > table_top:
                    above_spans.append((y, x, txt))
                else:
                    below_spans.append((y, x, txt))
            elif y > table_top + 3.0:
                above_spans.append((y, x, txt))
            else:
                below_spans.append((y, x, txt))

        def spans_to_lines(
            sp_list: List[Tuple[float, float, str]], y_tol: float = 5.5
        ) -> str:
            if not sp_list:
                return ""
            y_clusters: List[List] = []
            for y, x, t in sp_list:
                placed = False
                for cl in y_clusters:
                    if abs(cl[0] - y) <= y_tol:
                        cl[1].append((x, t))
                        placed = True
                        break
                if not placed:
                    y_clusters.append([y, [(x, t)]])
            y_clusters.sort(key=lambda item: -item[0])
            lines = []
            for _, items in y_clusters:
                items.sort(key=lambda it: it[0])
                line_str = "".join(t for _, t in items).strip()
                if line_str:
                    lines.append(line_str)
            return "\n".join(lines)

        def format_cell(cell_spans: List[Tuple[float, float, str]]) -> str:
            if not cell_spans:
                return ""
            lines_str = spans_to_lines(cell_spans, y_tol=5.5)
            cell_lines = [
                l.strip() for l in lines_str.splitlines() if l.strip()
            ]
            if not cell_lines:
                return ""
            res = cell_lines[0]
            for nxt in cell_lines[1:]:
                if re.search(r"[\u4e00-\u9fff]$", res) and re.match(
                    r"^[\u4e00-\u9fff]", nxt
                ):
                    res += nxt
                else:
                    res += " " + nxt
            return re.sub(r"\s+", " ", res).replace("|", "｜").strip()

        md_rows = []
        for r in range(n_rows):
            row_cells = [format_cell(grid[r][c]) for c in range(n_cols)]
            if any(row_cells):
                md_rows.append(row_cells)

        if not md_rows:
            prev_table_header = None
            page_outputs.append(page.extract_text() or "")
            continue

        # 自動向下填補第一欄的跨列合併儲存格 (Rowspan)
        for r_i in range(1, len(md_rows)):
            if not md_rows[r_i][0] and md_rows[r_i - 1][0]:
                md_rows[r_i][0] = md_rows[r_i - 1][0]

        above_text = spans_to_lines(above_spans, y_tol=5.5)
        below_text = spans_to_lines(below_spans, y_tol=5.5)

        # 跨頁延續表格自動縫合至上一頁表格尾端
        if (
            prev_table_header is not None
            and prev_table_header[0] == n_cols
            and not above_text.strip()
            and md_rows[0] != prev_table_header[1]
        ):
            continuation_lines = [
                "| " + " | ".join(r_cells) + " |" for r_cells in md_rows
            ]
            page_outputs[-1] = (
                page_outputs[-1] + "\n" + "\n".join(continuation_lines)
            )
            if below_text:
                page_outputs[-1] = page_outputs[-1] + "\n\n" + below_text
            continue

        if len(md_rows) >= 2:
            header = md_rows[0]
            prev_table_header = (
                (n_cols, header) if not below_text.strip() else None
            )
            sep = ["---"] * len(header)
            md_table_lines = [
                "| " + " | ".join(header) + " |",
                "| " + " | ".join(sep) + " |",
            ]
            for r_cells in md_rows[1:]:
                md_table_lines.append("| " + " | ".join(r_cells) + " |")
            md_table = "\n".join(md_table_lines)
        else:
            prev_table_header = None
            page_outputs.append(page.extract_text() or "")
            continue

        out_parts = []
        if above_text:
            out_parts.append(above_text)
        out_parts.append(md_table)
        if below_text:
            out_parts.append(below_text)
        page_outputs.append("\n\n".join(out_parts))

    return "\n\n".join(page_outputs)


def _extract_odt_file(file_path: str) -> str:
    """
    使用內建 zipfile 與 xml.etree 解析 ODT (OpenDocument Text) 檔案，
    依文檔順序萃取標題、段落、清單，並將表格轉換為 Markdown 表格。
    """
    try:
        with zipfile.ZipFile(file_path, "r") as z:
            content_xml = z.read("content.xml")
    except Exception as e:
        raise ValueError(f"無法讀取 ODT 壓縮包內容: {e}")

    root = ET.fromstring(content_xml)
    ns = {
        "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
        "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
        "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    }

    body_text = root.find(".//office:body/office:text", ns)
    if body_text is None:
        return ""

    blocks: List[str] = []

    def walk_elements(container):
        for elem in container:
            tag = elem.tag

            # 1. 處理段落與標題
            if tag in (f"{{{ns['text']}}}p", f"{{{ns['text']}}}h"):
                txt = "".join(elem.itertext()).strip()
                if txt:
                    blocks.append(txt)

            # 2. 處理表格
            elif tag == f"{{{ns['table']}}}table":
                t_rows = []
                for row in elem.findall(f".//{{{ns['table']}}}table-row"):
                    row_cells = []
                    for cell in row.findall(f"./{{{ns['table']}}}table-cell"):
                        repeat_attr = cell.attrib.get(
                            f"{{{ns['table']}}}number-columns-repeated", "1"
                        )
                        try:
                            repeat = int(repeat_attr)
                        except ValueError:
                            repeat = 1

                        cell_text = "".join(cell.itertext()).strip()
                        cell_text = re.sub(r"\s+", " ", cell_text).replace("|", "｜")

                        # 避免試算表或文書軟體在尾端產生大量空白欄位 (如 1024 欄)
                        if not cell_text and repeat > 20:
                            continue

                        for _ in range(min(repeat, 20)):
                            row_cells.append(cell_text)

                    # 移除列尾多餘的空值
                    while row_cells and not row_cells[-1]:
                        row_cells.pop()

                    if any(row_cells):
                        t_rows.append(row_cells)

                if len(t_rows) >= 2:
                    max_cols = max(len(r) for r in t_rows)
                    padded_rows = [r + [""] * (max_cols - len(r)) for r in t_rows]
                    header = padded_rows[0]
                    sep = ["---"] * len(header)
                    md_lines = [
                        "| " + " | ".join(header) + " |",
                        "| " + " | ".join(sep) + " |",
                    ]
                    for r in padded_rows[1:]:
                        md_lines.append("| " + " | ".join(r) + " |")
                    blocks.append("\n".join(md_lines))
                elif len(t_rows) == 1:
                    blocks.append(" | ".join(t_rows[0]))

            # 3. 處理巢狀區塊 (章節、清單、項目)
            elif tag in (
                f"{{{ns['text']}}}section",
                f"{{{ns['text']}}}list",
                f"{{{ns['text']}}}list-item",
            ):
                walk_elements(elem)

    walk_elements(body_text)
    return "\n\n".join(blocks)


def extract_text_from_file(file_path: str) -> str:
    """依據副檔名進行多格式文字與結構化表格萃取"""
    ext = os.path.splitext(file_path)[1].lower()

    if ext in [".txt", ".json"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    elif ext == ".docx":
        doc = docx.Document(file_path)
        blocks = []
        for p in doc.paragraphs:
            if p.text.strip():
                blocks.append(p.text.strip())
        for table in doc.tables:
            t_rows = []
            for row in table.rows:
                cells = [
                    re.sub(r"\s+", " ", c.text).replace("|", "｜").strip()
                    for c in row.cells
                ]
                if any(cells):
                    t_rows.append(cells)
            if len(t_rows) >= 2:
                header = t_rows[0]
                sep = ["---"] * len(header)
                md_lines = [
                    "| " + " | ".join(header) + " |",
                    "| " + " | ".join(sep) + " |",
                ]
                for r in t_rows[1:]:
                    md_lines.append("| " + " | ".join(r) + " |")
                blocks.append("\n".join(md_lines))
        return "\n\n".join(blocks)

    elif ext == ".odt":
        return _extract_odt_file(file_path)

    elif ext == ".pdf":
        return _extract_pdf_with_geometric_tables(file_path)

    elif ext in [".xlsx", ".xls"]:
        excel_sheets = pd.read_excel(file_path, sheet_name=None)
        sheet_texts = []
        for sheet_name, df in excel_sheets.items():
            sheet_texts.append(f"--- Sheet: {sheet_name} ---")
            sheet_texts.append(df.to_csv(index=False))
        return "\n".join(sheet_texts)

    else:
        raise ValueError(f"不支援的檔案格式: {ext}")


def calculate_text_stats(text: str) -> Dict[str, int]:
    """計算文本字數、中文字數與英文單詞數"""
    return {
        "總字元數 (含空白)": len(text),
        "字元數 (不含空白)": len(re.sub(r"\s+", "", text)),
        "中文字數": len(re.findall(r"[\u4e00-\u9fa5]", text)),
        "英文詞數": len(re.findall(r"\b[a-zA-Z]+\b", text)),
        "文字行數": len(text.splitlines()),
    }


def print_text_stats(stats: Dict[str, int]) -> None:
    """格式化印出字數統計資訊"""
    print("\n" + "=" * 20 + " [文本字數統計] " + "=" * 20)
    for key, value in stats.items():
        print(f"{key:<18}: {value}")