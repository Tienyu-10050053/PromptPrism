# PromptPrism ONNX 邊界標註器評測：CODE (HumanEval + MBPP)
import ast
import json
import os
from pathlib import Path
import re
import shutil
import time
import urllib.request
import numpy as np
import onnxruntime as ort
import pandas as pd
from transformers import AutoTokenizer
import warnings

# 徹底抑制 Python 3.12+ 動態 ast.parse 產生的無效跳脫字元警告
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
DATA_DIR = PROJECT_ROOT / "benchmarks" / "onnx_tagger" / "data" / "code_1k"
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
# 2. 自動取得 Google MBPP 官方真實題庫
# ==========================================
def download_google_mbpp(target_path: Path) -> Path:
  if target_path.exists() and target_path.stat().st_size > 100 * 1024:
    return target_path

  urls = [
      "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
      "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/main/mbpp.jsonl",
  ]
  headers = {"User-Agent": "Mozilla/5.0"}
  for url in urls:
    try:
      req = urllib.request.Request(url, headers=headers)
      with (
          urllib.request.urlopen(req, timeout=30) as resp,
          open(target_path, "wb") as f,
      ):
        f.write(resp.read())
      if target_path.stat().st_size > 100 * 1024:
        return target_path
    except Exception:
      continue

  raise RuntimeError("無法下載 Google MBPP 資料，請檢查網路連線。")


def detect_indent(code_lines: list) -> str:
  """動態探測程式碼縮排寬度 (支援 2 格、4 格或 Tab)"""
  for line in code_lines:
    if line.startswith(" ") and not line.startswith("  "):
      return " "
    if line.startswith("  ") and not line.startswith("   "):
      return "  "
    if line.startswith("    "):
      return "    "
    if line.startswith("\t"):
      return "\t"
  return "    "


def load_combined_code_problems(target_count: int = 1000) -> list[dict]:
  """聯合載入 OpenAI HumanEval (164 題) 與 Google MBPP (836 題)"""
  cases = []

  # 1. HumanEval
  try:
    from human_eval.data import read_problems

    he_raw = read_problems()
    for tid, item in he_raw.items():
      cases.append({
          "case_id": tid,
          "source": "OpenAI HumanEval",
          "prompt": item["prompt"],
      })
    print(f"[✓] 成功載入 OpenAI HumanEval: {len(cases)} 題")
  except Exception as e:
    print(f"[!] HumanEval 模組載入注意: {e}")

  # 2. Google MBPP
  mbpp_file = DATA_DIR / "mbpp.jsonl"
  download_google_mbpp(mbpp_file)

  needed_mbpp = target_count - len(cases)
  mbpp_added = 0

  with open(mbpp_file, "r", encoding="utf-8") as f:
    for line in f:
      if not line.strip():
        continue
      try:
        item = json.loads(line)
        code = item.get("code", "").strip()
        desc = item.get("text", "").strip()
        if not code or "def " not in code:
          continue

        # 動態對齊縮排，防禦 IndentationError
        lines = code.splitlines(keepends=True)
        indent_str = detect_indent(lines)
        clean_desc = desc.replace('"""', "'''").replace("\n", " ")

        formatted_lines = []
        doc_injected = False
        for l in lines:
          formatted_lines.append(l)
          if (
              not doc_injected
              and l.strip().startswith("def ")
              and l.strip().endswith(":")
          ):
            formatted_lines.append(
                f'{indent_str}"""{clean_desc}"""\n'
            )
            doc_injected = True

        prompt_code = (
            "".join(formatted_lines)
            if doc_injected
            else f"# {clean_desc}\n{code}"
        )

        cases.append({
            "case_id": f"MBPP/{item.get('task_id', mbpp_added + 1)}",
            "source": "Google MBPP",
            "prompt": prompt_code,
        })
        mbpp_added += 1
        if mbpp_added >= needed_mbpp:
          break
      except Exception:
        continue

  print(
      f"[✓] 成功補充 Google MBPP: {mbpp_added} 題，合計評測題數: {len(cases)} 題"
  )
  return cases


def inject_chinese_code_spec(prompt: str) -> str:
  """構建雙語對抗樣本：在註解內優雅注入中文規範，保持縮排完整性"""
  lines = prompt.splitlines(keepends=True)
  indent_str = detect_indent(lines)
  zh_comment = (
      f"{indent_str}# 【演算法實作規範】：請確保函式邊界條件符合工程標準\n"
  )

  new_lines = []
  injected = False
  for l in lines:
    new_lines.append(l)
    if not injected and l.strip().startswith("def ") and l.strip().endswith(":"):
      new_lines.append(zh_comment)
      injected = True
  return "".join(new_lines) if injected else f"# 【演算法實作規範】\n{prompt}"


# ==========================================
# 3. 滑動窗口 ONNX 推論引擎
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


def extract_func_names(code_text: str) -> list[str]:
  try:
    tree = ast.parse(code_text)
    return [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
  except Exception:
    return re.findall(r"def\s+([a-zA-Z_]\w*)\s*\(", code_text)


def evaluate_code_suite(
    session: ort.InferenceSession,
    cases: list[dict],
    model_name: str,
    is_chinese: bool,
) -> pd.DataFrame:
  print(f"[*] 正在評測 [{model_name}] (雙語對抗: {is_chinese}) ...")
  records = []

  for item in cases:
    case_id = item["case_id"]
    raw_prompt = item["prompt"]
    text = (
        inject_chinese_code_spec(raw_prompt) if is_chinese else raw_prompt
    )

    tags, offsets, lat_ms = run_inference_sliding_window(session, text)

    code_spans = []
    span_start, span_end = None, None
    for tag, (s, e) in zip(tags, offsets):
      if s == e:
        continue
      if "CODE" in tag:
        if span_start is None:
          span_start = s
        span_end = e
      else:
        if span_start is not None:
          code_spans.append((span_start, span_end))
          span_start, span_end = None, None
    if span_start is not None:
      code_spans.append((span_start, span_end))

    # 指標 1：裸切直接合法率 (Strict AST Valid)
    strict_valid = False
    longest_span = (
        max(code_spans, key=lambda sp: sp[1] - sp[0]) if code_spans else None
    )
    if longest_span:
      strict_snippet = text[longest_span[0] : longest_span[1]].strip()
      try:
        ast.parse(strict_snippet)
        strict_valid = True
      except SyntaxError:
        strict_valid = False

    # 指標 2：容錯修復合法率 (Recovered AST Valid)
    recovered_valid = False
    recovered_code = ""
    if code_spans:
      macro_start = code_spans[0][0]
      macro_end = code_spans[-1][1]

      prefix = text[:macro_start]
      last_nl = prefix.rfind("\n")
      line_prefix = prefix[last_nl + 1 :]
      if any(
          kw in line_prefix
          for kw in ["from", "import", "def", "class", "async"]
      ):
        macro_start = 0 if last_nl == -1 else last_nl + 1

      extracted = text[macro_start:macro_end].strip()
      if extracted.endswith(":"):
        extracted += "\n    pass"
      elif extracted.count('"""') % 2 == 1:
        extracted += '\n"""'
      elif extracted.count("'''") % 2 == 1:
        extracted += "\n'''"

      recovered_code = extracted
      try:
        ast.parse(recovered_code)
        recovered_valid = True
      except SyntaxError:
        recovered_valid = False

    # 指標 3：函式結構保留率
    gt_funcs = extract_func_names(raw_prompt)
    extracted_funcs = (
        extract_func_names(recovered_code) if recovered_valid else []
    )
    if gt_funcs:
      retained_funcs = sum(1 for fn in gt_funcs if fn in extracted_funcs)
      func_retention = retained_funcs / len(gt_funcs)
    else:
      func_retention = 1.0 if recovered_valid else 0.0

    records.append({
        "case_id": case_id,
        "source": item.get("source", "CODE"),
        "strict_valid": strict_valid,
        "recovered_valid": recovered_valid,
        "func_retention": func_retention,
        "latency_ms": round(lat_ms, 2),
    })

  return pd.DataFrame(records)


def main():
  print("=" * 80)
  print(
      ">>> 啟動 1,000 題程式碼基準評測：OpenAI HumanEval + Google MBPP (CODE) 套件"
  )
  print("=" * 80)

  cases = load_combined_code_problems(target_count=1000)
  sess_old = load_onnx_session(OLD_ONNX_PATH)
  sess_new = load_onnx_session(NEW_ONNX_PATH)

  print("\n【階段一】：1,000 題標準英文代碼評測 (HumanEval + MBPP)")
  df_old_en = evaluate_code_suite(sess_old, cases, "舊版模型", False)
  df_new_en = evaluate_code_suite(sess_new, cases, "新版模型", False)

  df_old_en.to_csv(
      OUTPUT_DIR / "code_1k_en_old_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_new_en.to_csv(
      OUTPUT_DIR / "code_1k_en_new_results.csv",
      index=False,
      encoding="utf-8-sig",
  )

  print("\n【階段二】：1,000 題雙語代碼對抗評測 (注入中文實作規範)")
  df_old_zh = evaluate_code_suite(sess_old, cases, "舊版模型", True)
  df_new_zh = evaluate_code_suite(sess_new, cases, "新版模型", True)

  df_old_zh.to_csv(
      OUTPUT_DIR / "code_1k_zh_old_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_new_zh.to_csv(
      OUTPUT_DIR / "code_1k_zh_new_results.csv",
      index=False,
      encoding="utf-8-sig",
  )

  summary_rows = [
      {
          "核心評測指標": "1. 裸切直接合法率 (Strict AST Valid)",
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
          "核心評測指標": "2. 容錯修復合法率 (Recovered AST Valid)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['recovered_valid'].mean()*100:.0f}% /"
              f" {df_old_zh['recovered_valid'].mean()*100:.0f}%"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['recovered_valid'].mean()*100:.0f}% /"
              f" {df_new_zh['recovered_valid'].mean()*100:.0f}%"
          ),
          "綜合平均增益 (Delta)": (
              f"+{((df_new_en['recovered_valid'].mean() - df_old_en['recovered_valid'].mean()) + (df_new_zh['recovered_valid'].mean() - df_old_zh['recovered_valid'].mean()))/2*100:.1f}%"
          ),
      },
      {
          "核心評測指標": "3. 函式結構保留率 (Function Def Retained)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['func_retention'].mean()*100:.0f}% /"
              f" {df_old_zh['func_retention'].mean()*100:.0f}%"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['func_retention'].mean()*100:.0f}% /"
              f" {df_new_zh['func_retention'].mean()*100:.0f}%"
          ),
          "綜合平均增益 (Delta)": (
              f"+{((df_new_en['func_retention'].mean() - df_old_en['func_retention'].mean()) + (df_new_zh['func_retention'].mean() - df_old_zh['func_retention'].mean()))/2*100:.1f}%"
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
  summary_csv = OUTPUT_DIR / "code_1k_comprehensive_summary.csv"
  df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

  print("\n" + "=" * 80)
  print(
      "【OpenAI HumanEval + Google MBPP 1,000 題代碼評測：新舊模型精簡核心對照表】"
  )
  print("=" * 80)
  print(df_summary.to_string(index=False))
  print(f"\n[✓] 1,000 題精簡對照表已儲存至: {summary_csv}")


if __name__ == "__main__":
  main()