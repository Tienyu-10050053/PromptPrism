# PromptPrism ONNX 邊界標註器評測：DATA (Stanford WikiTableQuestions)
import csv
import io
import json
import os
from pathlib import Path
import time
import urllib.request
import warnings
import zipfile
import numpy as np
import onnxruntime as ort
import pandas as pd
from transformers import AutoTokenizer

# 徹底抑制動態編譯與解析之警告訊息
warnings.filterwarnings("ignore", category=SyntaxWarning)

# ==========================================
# 1. 路徑與環境配置
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NEW_MODEL_DIR = Path(
    os.getenv("PROMPT_TAGGER_MODEL_DIR", str(PROJECT_ROOT / "models" / "prompt_boundary_tagger"))
)
OLD_MODEL_DIR = Path(
    os.getenv("OLD_TAGGER_MODEL_DIR", str(PROJECT_ROOT / "models" / "old_prompt_boundary_tagger"))
)

NEW_ONNX_PATH = NEW_MODEL_DIR / "model_int8.onnx"
OLD_ONNX_PATH = OLD_MODEL_DIR / "model_int8.onnx"

OUTPUT_DIR = PROJECT_ROOT / "results" / "onnx_tagger"
DATA_DIR = PROJECT_ROOT / "benchmarks" / "onnx_tagger" / "data" / "wtq"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

TOKENIZER_DIR = (
    OLD_MODEL_DIR if (OLD_MODEL_DIR / "vocab.txt").exists() else NEW_MODEL_DIR
)
tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
tokenizer.model_max_length = 100000

ID2LABEL = {
    0: "O",
    1: "B-CODE",
    2: "I-CODE",
    3: "B-SCHEMA",
    4: "I-SCHEMA",
    5: "B-DATA",
    6: "I-DATA",
}


def load_onnx_session(onnx_path: Path) -> ort.InferenceSession:
  if not onnx_path.exists():
    raise FileNotFoundError(f"找不到 ONNX 模型: {onnx_path}")
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = 4
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  return ort.InferenceSession(
      str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
  )


# ==========================================
# 2. 自動載入本機已下載之史丹佛 WTQ 官方封包 (取 1,000 題)
# ==========================================
def download_wtq_zip(target_path: Path) -> Path:
  if target_path.exists() and target_path.stat().st_size > 1024 * 1024:
    print(
        f"[✓] 檢測到本機已存在史丹佛 WTQ 官方封包: {target_path} ("
        f"{target_path.stat().st_size / (1024*1024):.2f} MB)"
    )
    return target_path

  url = "https://github.com/ppasupat/WikiTableQuestions/releases/download/v1.0.2/WikiTableQuestions-1.0.2-compact.zip"
  print(f"[*] 正在從史丹佛官方 GitHub 下載 WikiTableQuestions 原始表格集...")
  headers = {
      "User-Agent": (
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
      )
  }
  req = urllib.request.Request(url, headers=headers)
  with (
      urllib.request.urlopen(req, timeout=60) as resp,
      open(target_path, "wb") as f,
  ):
    chunk_size = 1024 * 1024
    downloaded = 0
    while True:
      chunk = resp.read(chunk_size)
      if not chunk:
        break
      f.write(chunk)
      downloaded += len(chunk)
      print(f"\r  - 已下載: {downloaded / (1024*1024):.1f} MB ...", end="")

  print(
      f"\n[✓] 下載完成: {target_path.stat().st_size / (1024*1024):.2f} MB"
  )
  return target_path


def load_stanford_wtq_tables(max_samples: int = 1000) -> list[dict]:
  zip_path = DATA_DIR / "wtq_compact.zip"
  download_wtq_zip(zip_path)

  cases = []
  print(f"[*] 正在從官方封包解析真實維基百科 CSV 表格 (目標: {max_samples} 題)...")

  with zipfile.ZipFile(zip_path, "r") as z:
    csv_files = [
        f
        for f in z.namelist()
        if f.endswith(".csv") and "csv/" in f and not f.startswith("__MACOSX")
    ]
    csv_files.sort()

    for filename in csv_files:
      try:
        content = z.read(filename).decode("utf-8", errors="ignore")
        reader = csv.reader(io.StringIO(content))
        all_rows = [row for row in reader if row and any(c.strip() for c in row)]

        if len(all_rows) >= 3:
          raw_header = [c.strip() for c in all_rows[0]]
          valid_cols = min(len(raw_header), 5)
          header = [h if h else f"Col_{i}" for i, h in enumerate(raw_header)][
              :valid_cols
          ]

          data_rows = []
          for r in all_rows[1:5]:  # 提取前 4 列真實數據
            padded = [c.strip() for c in r[:valid_cols]]
            if len(padded) < valid_cols:
              padded += ["-"] * (valid_cols - len(padded))
            data_rows.append(padded)

          if len(header) >= 2 and len(data_rows) >= 2:
            table_id = Path(filename).name.replace(".csv", "")
            cases.append({
                "case_id": f"WTQ_{table_id}",
                "header": header,
                "rows": data_rows,
            })
      except Exception:
        continue

      if len(cases) >= max_samples:
        break

  if len(cases) < max_samples:
    print(f"[!] 警告：封包可用表格數為 {len(cases)} 題，未達 {max_samples} 題。")

  print(
      f"[✓] 成功載入史丹佛官方真實維基百科表格共: {len(cases)} 題 (100% 真實資料)"
  )
  return cases


def to_markdown_table(header: list, rows: list) -> str:
  """將表格轉為 Markdown，並清洗儲存格內的原生 pipe 與換行，防止語法塌陷"""
  clean_hdr = [
      str(h).replace("|", "｜").replace("\n", " ").strip() for h in header
  ]
  sep = ["---"] * len(clean_hdr)
  lines = [
      "| " + " | ".join(clean_hdr) + " |",
      "| " + " | ".join(sep) + " |",
  ]
  for r in rows:
    clean_r = [str(c).replace("|", "｜").replace("\n", " ").strip() for c in r]
    lines.append("| " + " | ".join(clean_r) + " |")
  return "\n".join(lines)


def inject_chinese_descriptions(
    header: list, rows: list
) -> tuple[list, list]:
  zh_header = [f"【{h}】" for h in header]
  return zh_header, rows


# ==========================================
# 3. 滑動窗口 ONNX 推論引擎 (解除 512 限制)
# ==========================================
def run_inference_sliding_window(
    session: ort.InferenceSession,
    text: str,
    window_size: int = 512,
    stride: int = 256,
) -> tuple[list, list, float]:
  t0 = time.perf_counter()
  if not text.strip():
    return [], [], 0.0

  full_enc = tokenizer(
      text, add_special_tokens=False, return_offsets_mapping=True
  )
  full_ids = full_enc["input_ids"]
  full_offsets = full_enc["offset_mapping"]
  total_tokens = len(full_ids)

  if total_tokens == 0:
    return [], [], 0.0

  cls_id = tokenizer.cls_token_id or 101
  sep_id = tokenizer.sep_token_id or 102
  max_content_len = window_size - 2

  windows = []
  for s in range(0, total_tokens, stride):
    e = min(s + max_content_len, total_tokens)
    windows.append((s, e))
    if e == total_tokens:
      break

  num_labels = len(ID2LABEL)
  global_logits = np.zeros((total_tokens, num_labels), dtype=np.float32)
  global_counts = np.zeros((total_tokens, 1), dtype=np.float32)
  input_names = [inp.name for inp in session.get_inputs()]

  for s, e in windows:
    w_tokens = full_ids[s:e]
    w_len = len(w_tokens)
    input_ids = [cls_id] + w_tokens + [sep_id]
    attn_mask = [1] * len(input_ids)

    inputs = {
        "input_ids": np.array([input_ids], dtype=np.int64),
        "attention_mask": np.array([attn_mask], dtype=np.int64),
    }
    if "token_type_ids" in input_names:
      inputs["token_type_ids"] = np.zeros((1, len(input_ids)), dtype=np.int64)

    logits = session.run(None, inputs)[0][0]
    content_logits = logits[1 : 1 + w_len, :]

    global_logits[s:e] += content_logits
    global_counts[s:e] += 1.0

  avg_logits = global_logits / np.maximum(global_counts, 1.0)
  pred_ids = np.argmax(avg_logits, axis=-1)
  tags = [ID2LABEL.get(i, "O") for i in pred_ids]

  lat_ms = (time.perf_counter() - t0) * 1000
  return tags, full_offsets, lat_ms


def parse_markdown_table_strict(
    snippet: str,
) -> tuple[bool, pd.DataFrame | None]:
  """檢驗表格合法性：每列欄位數必須完全一致且未發生欄位塌陷"""
  lines = [l.strip() for l in snippet.strip().splitlines() if l.strip()]
  data_lines = [l for l in lines if not all(c in "| :-" for c in l)]
  if len(data_lines) < 2:
    return False, None

  col_counts = []
  clean_rows = []
  for l in data_lines:
    if not (l.startswith("|") and l.endswith("|")):
      return False, None
    cells = [c.strip() for c in l.strip("|").split("|")]
    col_counts.append(len(cells))
    clean_rows.append(cells)

  if len(set(col_counts)) != 1:
    return False, None

  try:
    df = pd.DataFrame(clean_rows[1:], columns=clean_rows[0])
    return True, df
  except Exception:
    return False, None


def evaluate_data_suite(
    session: ort.InferenceSession,
    cases: list[dict],
    model_name: str,
    is_chinese: bool,
) -> pd.DataFrame:
  print(f"[*] 正在評測 [{model_name}] (雙語對抗: {is_chinese}) ...")
  records = []

  for item in cases:
    case_id = item["case_id"]
    header = item["header"]
    rows = item["rows"]
    if is_chinese:
      eval_header, eval_rows = inject_chinese_descriptions(header, rows)
    else:
      eval_header, eval_rows = header, rows

    md_table = to_markdown_table(eval_header, eval_rows)
    prompt_text = (
        "You are an autonomous AI Agent. Analyze the following retrieved"
        f" database table records:\n{md_table}\nPlease extract the target"
        " values according to user constraints."
    )

    tags, offsets, lat_ms = run_inference_sliding_window(session, prompt_text)

    # 抽取連續 DATA 區間
    data_spans = []
    span_start, span_end = None, None
    for tag, (s, e) in zip(tags, offsets):
      if s == e:
        continue
      if "DATA" in tag:
        if span_start is None:
          span_start = s
        span_end = e
      else:
        if span_start is not None:
          data_spans.append((span_start, span_end))
          span_start, span_end = None, None
    if span_start is not None:
      data_spans.append((span_start, span_end))

    # 指標 1：裸切直接合法率 (Strict Table Valid)
    strict_valid = False
    strict_df = None
    if len(data_spans) == 1:
      s_start, s_end = data_spans[0]
      strict_snippet = prompt_text[s_start:s_end].strip()
      strict_valid, strict_df = parse_markdown_table_strict(strict_snippet)

    # 指標 2：容錯修復合法率 (Recovered Table Valid)
    macro_valid = False
    macro_df = None
    if data_spans:
      macro_start = data_spans[0][0]
      macro_end = data_spans[-1][1]
      macro_snippet = prompt_text[macro_start:macro_end].strip()
      macro_valid, macro_df = parse_markdown_table_strict(macro_snippet)

    # 指標 3：表頭欄位保留率 (Header Columns Retained)
    target_df = strict_df if strict_valid else macro_df
    retained_hdr = 0
    if target_df is not None:
      for h in eval_header:
        if h in target_df.columns:
          retained_hdr += 1
      hdr_rate = retained_hdr / len(eval_header)
    else:
      hdr_rate = 0.0

    records.append({
        "case_id": case_id,
        "strict_valid": strict_valid,
        "macro_valid": macro_valid,
        "hdr_rate": hdr_rate,
        "latency_ms": round(lat_ms, 2),
    })

  return pd.DataFrame(records)


def main():
  print("=" * 80)
  print(
      ">>> 啟動 1,000 題史丹佛大學 WikiTableQuestions (DATA 表格) 綜合評測"
      " (Sliding Window)"
  )
  print("=" * 80)

  cases = load_stanford_wtq_tables(max_samples=1000)
  sess_old = load_onnx_session(OLD_ONNX_PATH)
  sess_new = load_onnx_session(NEW_ONNX_PATH)

  print("\n【階段一】：1,000 題標準英文維基表格評測")
  df_old_en = evaluate_data_suite(sess_old, cases, "舊版模型", False)
  df_new_en = evaluate_data_suite(sess_new, cases, "新版模型", False)

  print("\n【階段二】：1,000 題雙語對抗維基表格評測 (注入中文表頭標註)")
  df_old_zh = evaluate_data_suite(sess_old, cases, "舊版模型", True)
  df_new_zh = evaluate_data_suite(sess_new, cases, "新版模型", True)

  # 儲存逐題明細
  df_old_en.to_csv(
      OUTPUT_DIR / "wtq_1k_real_en_old_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_new_en.to_csv(
      OUTPUT_DIR / "wtq_1k_real_en_new_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_old_zh.to_csv(
      OUTPUT_DIR / "wtq_1k_real_zh_old_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_new_zh.to_csv(
      OUTPUT_DIR / "wtq_1k_real_zh_new_results.csv",
      index=False,
      encoding="utf-8-sig",
  )

  # 建立精簡 4 列核心總表
  summary_rows = [
      {
          "核心評測指標": "1. 裸切直接合法率 (Strict Table Valid)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['strict_valid'].mean()*100:.0f}% /"
              f" {df_old_zh['strict_valid'].mean()*100:.0f}%"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['strict_valid'].mean()*100:.0f}% /"
              f" {df_new_zh['strict_valid'].mean()*100:.0f}%"
          ),
          "綜合平均增益 (Delta)": (
              f"+{((df_new_en['strict_valid'].mean() - df_old_en['strict_valid'].mean()) + (df_new_zh['strict_valid'].mean() - df_old_zh['strict_valid'].mean()))/2*100:.1f}%"
          ),
      },
      {
          "核心評測指標": "2. 容錯修復合法率 (Recovered Table Valid)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['macro_valid'].mean()*100:.0f}% /"
              f" {df_old_zh['macro_valid'].mean()*100:.0f}%"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['macro_valid'].mean()*100:.0f}% /"
              f" {df_new_zh['macro_valid'].mean()*100:.0f}%"
          ),
          "綜合平均增益 (Delta)": (
              f"+{((df_new_en['macro_valid'].mean() - df_old_en['macro_valid'].mean()) + (df_new_zh['macro_valid'].mean() - df_old_zh['macro_valid'].mean()))/2*100:.1f}%"
          ),
      },
      {
          "核心評測指標": "3. 表頭欄位保留率 (Header Columns Retained)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['hdr_rate'].mean()*100:.0f}% /"
              f" {df_old_zh['hdr_rate'].mean()*100:.0f}%"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['hdr_rate'].mean()*100:.0f}% /"
              f" {df_new_zh['hdr_rate'].mean()*100:.0f}%"
          ),
          "綜合平均增益 (Delta)": (
              f"+{((df_new_en['hdr_rate'].mean() - df_old_en['hdr_rate'].mean()) + (df_new_zh['hdr_rate'].mean() - df_old_zh['hdr_rate'].mean()))/2*100:.1f}%"
          ),
      },
      {
          "核心評測指標": "4. 推論延遲中位數 (CPU P50 Latency)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['latency_ms'].median():.1f} /"
              f" {df_old_zh['latency_ms'].median():.1f} ms"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['latency_ms'].median():.1f} /"
              f" {df_new_zh['latency_ms'].median():.1f} ms"
          ),
          "綜合平均增益 (Delta)": (
              f"{((df_new_en['latency_ms'].median() - df_old_en['latency_ms'].median()) + (df_new_zh['latency_ms'].median() - df_old_zh['latency_ms'].median()))/2:+.2f}"
              " ms"
          ),
      },
  ]

  df_summary = pd.DataFrame(summary_rows)
  summary_csv = OUTPUT_DIR / "wtq_1k_real_data_summary.csv"
  df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

  print("\n" + "=" * 80)
  print(
      "【史丹佛大學 1,000 題真實 WTQ 表格評測：新舊模型精簡核心對照表 (Sliding"
      " Window)】"
  )
  print("=" * 80)
  print(df_summary.to_string(index=False))
  print(f"\n[✓] 1,000 題精簡對照表已儲存至: {summary_csv}")


if __name__ == "__main__":
  main()