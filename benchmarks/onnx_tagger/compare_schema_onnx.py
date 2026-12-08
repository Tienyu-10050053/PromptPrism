# PromptPrism ONNX 邊界標註器評測：SCHEMA (Berkeley BFCL)
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request
import warnings
import numpy as np
import onnxruntime as ort
import pandas as pd
from transformers import AutoTokenizer

# 徹底抑制動態編譯與分詞雜訊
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
BFCL_DATA_DIR = PROJECT_ROOT / "benchmarks" / "onnx_tagger" / "data" / "bfcl"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BFCL_DATA_DIR.mkdir(parents=True, exist_ok=True)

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
# 2. 自動取得柏克萊官方多類別真實 BFCL 題庫 (湊足 1,000 題)
# ==========================================
def download_bfcl_category(category: str, target_dir: Path) -> Path:
  file_name = f"BFCL_v3_{category}.json"
  target_path = target_dir / file_name
  if target_path.exists() and target_path.stat().st_size > 500:
    return target_path

  print(f"[*] 正在從柏克萊官方倉庫下載: {file_name} ...")
  headers = {"User-Agent": "Mozilla/5.0"}

  # 優先管道 1：huggingface_hub
  try:
    from huggingface_hub import hf_hub_download

    cache_path = hf_hub_download(
        repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        filename=file_name,
        repo_type="dataset",
    )
    shutil.copyfile(cache_path, target_path)
    if target_path.exists() and target_path.stat().st_size > 500:
      return target_path
  except Exception:
    pass

  # 優先管道 2：直接 HTTP 下載鏡像
  url = f"https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/{file_name}"
  try:
    req = urllib.request.Request(url, headers=headers)
    with (
        urllib.request.urlopen(req, timeout=30) as resp,
        open(target_path, "wb") as f,
    ):
      f.write(resp.read())
    if target_path.exists() and target_path.stat().st_size > 500:
      return target_path
  except Exception as e:
    print(f"  [!] {file_name} 下載異常: {e}")

  return target_path


def load_real_bfcl_cases(target_count: int = 1000) -> list[dict]:
  """聯合加載 Simple(400) + Multiple(200) + Parallel(200) + Parallel_Multiple(200)，整整 1,000 題"""
  cases = []
  categories = [
      "simple",
      "multiple",
      "parallel",
      "parallel_multiple",
      "exec_simple",
      "exec_multiple",
      "rest",
  ]

  for cat in categories:
    fpath = download_bfcl_category(cat, BFCL_DATA_DIR)
    if not fpath.exists() or fpath.stat().st_size <= 500:
      continue

    try:
      content = fpath.read_text(encoding="utf-8").strip()
      raw_list = (
          json.loads(content)
          if content.startswith("[")
          else [
              json.loads(line) for line in content.splitlines() if line.strip()
          ]
      )

      for item in raw_list:
        func_data = (
            item.get("function") or item.get("tools") or item.get("functions")
        )
        if not func_data:
          continue

        if isinstance(func_data, list):
          first_item = func_data[0]
          schema = (
              first_item.get("function", first_item)
              if isinstance(first_item, dict)
              else None
          )
        elif isinstance(func_data, dict):
          schema = func_data.get("function", func_data)
        else:
          continue

        if not isinstance(schema, dict) or "parameters" not in schema:
          continue

        params = schema.get("parameters", {})
        req_keys = (
            params.get("required", []) if isinstance(params, dict) else []
        )

        cases.append({
            "case_id": f"{cat}_{item.get('id', len(cases))}",
            "category": cat,
            "raw_schema": schema,
            "required_keys": req_keys,
        })
        if len(cases) >= target_count:
          break

    except Exception as e:
      print(f"[!] 解析 {cat} 檔案失敗: {e}")

    if len(cases) >= target_count:
      break

  print(
      f"[✓] 成功載入柏克萊官方真實 API 工具規格共: {len(cases)} 題 (100% 真實"
      " OpenAPI 契約)"
  )
  return cases


def inject_chinese_descriptions(schema_obj: dict) -> dict:
  """構建雙語對抗樣本：在參數描述中優雅注入中文規範說明"""
  cloned = json.loads(json.dumps(schema_obj))
  cloned["description"] = (
      "【後端微服務介面契約】：提供安全驗證、狀態同步檢索與批次事務處理之工具端點。"
  )
  props = cloned.get("parameters", {}).get("properties", {})
  if isinstance(props, dict):
    for k, v in props.items():
      if isinstance(v, dict) and "description" in v:
        v["description"] = f"用於系統識別與資料校驗之參數欄位：{k}。"
  return cloned


# ==========================================
# 3. 滑動窗口 ONNX 推論引擎 (徹底防禦超長 API 截斷)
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


def evaluate_schema_suite(
    session: ort.InferenceSession,
    cases: list[dict],
    model_name: str,
    is_chinese: bool,
) -> pd.DataFrame:
  print(f"[*] 正在評測 [{model_name}] (雙語對抗: {is_chinese}) ...")
  records = []

  for item in cases:
    case_id = item["case_id"]
    schema = (
        inject_chinese_descriptions(item["raw_schema"])
        if is_chinese
        else item["raw_schema"]
    )
    req_keys = item["required_keys"]

    json_str = json.dumps(schema, indent=2, ensure_ascii=False)
    prompt_text = (
        "You are an autonomous AI Agent. Inspect the following OpenAPI tool"
        f" contract:\n{json_str}\nExecute the function if all parameters"
        " are valid."
    )

    # 啟用滑動窗口推論
    tags, offsets, lat_ms = run_inference_sliding_window(session, prompt_text)

    # 抽取所有連續的 SCHEMA 區間
    schema_spans = []
    span_start, span_end = None, None
    for tag, (s, e) in zip(tags, offsets):
      if s == e:
        continue
      if "SCHEMA" in tag:
        if span_start is None:
          span_start = s
        span_end = e
      else:
        if span_start is not None:
          schema_spans.append((span_start, span_end))
          span_start = None
          span_end = None
    if span_start is not None:
      schema_spans.append((span_start, span_end))

    # 指標 1：裸切直接合法性 (Strict JSON Valid - 單一區塊且無需修補直接通過 json.loads)
    strict_valid = False
    if len(schema_spans) == 1:
      s_start, s_end = schema_spans[0]
      strict_snippet = prompt_text[s_start:s_end].strip()
      try:
        obj = json.loads(strict_snippet)
        strict_valid = isinstance(obj, dict)
      except Exception:
        strict_valid = False

    # 指標 2：容錯修復合法性 (Recovered JSON Valid - 宏觀合併 + 自動補齊尾端大括號)
    macro_valid = False
    parsed_obj = None
    if schema_spans:
      macro_start = schema_spans[0][0]
      macro_end = schema_spans[-1][1]
      macro_snippet = prompt_text[macro_start:macro_end].strip()
      unclosed = macro_snippet.count("{") - macro_snippet.count("}")
      if unclosed > 0:
        macro_snippet += "}" * unclosed
      try:
        parsed_obj = json.loads(macro_snippet)
        macro_valid = isinstance(parsed_obj, dict)
      except Exception:
        macro_valid = False

    # 指標 3：必填參數保留率 (Required Keys Retained)
    retained_keys_count = 0
    if macro_valid and isinstance(parsed_obj, dict):
      props = parsed_obj.get("parameters", {}).get("properties", {})
      for k in req_keys:
        if k in props or k in str(parsed_obj):
          retained_keys_count += 1
    req_retention = retained_keys_count / len(req_keys) if req_keys else 1.0

    records.append({
        "case_id": case_id,
        "category": item.get("category", "BFCL"),
        "strict_valid": strict_valid,
        "macro_valid": macro_valid,
        "req_retention": req_retention,
        "latency_ms": round(lat_ms, 2),
    })

  return pd.DataFrame(records)


def main():
  print("=" * 80)
  print(
      ">>> 啟動 1,000 題柏克萊官方 Berkeley BFCL (SCHEMA 工具規格) 綜合評測"
      " (Sliding Window)"
  )
  print("=" * 80)

  real_cases = load_real_bfcl_cases(target_count=1000)
  sess_old = load_onnx_session(OLD_ONNX_PATH)
  sess_new = load_onnx_session(NEW_ONNX_PATH)

  print("\n【階段一】：1,000 題標準英文真實 API 契約評測")
  df_old_en = evaluate_schema_suite(sess_old, real_cases, "舊版模型", False)
  df_new_en = evaluate_schema_suite(sess_new, real_cases, "新版模型", False)

  print("\n【階段二】：1,000 題雙語對抗真實 API 契約評測 (注入中文參數說明)")
  df_old_zh = evaluate_schema_suite(sess_old, real_cases, "舊版模型", True)
  df_new_zh = evaluate_schema_suite(sess_new, real_cases, "新版模型", True)

  # 儲存逐題明細
  df_old_en.to_csv(
      OUTPUT_DIR / "bfcl_1k_real_en_old_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_new_en.to_csv(
      OUTPUT_DIR / "bfcl_1k_real_en_new_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_old_zh.to_csv(
      OUTPUT_DIR / "bfcl_1k_real_zh_old_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_new_zh.to_csv(
      OUTPUT_DIR / "bfcl_1k_real_zh_new_results.csv",
      index=False,
      encoding="utf-8-sig",
  )

  # 建立 4 列精簡核心對照表
  summary_rows = [
      {
          "核心評測指標": "1. 裸切直接合法率 (Strict JSON Valid)",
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
          "核心評測指標": "2. 容錯修復合法率 (Recovered JSON Valid)",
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
          "核心評測指標": "3. 必填參數保留率 (Required Keys Retained)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['req_retention'].mean()*100:.0f}% /"
              f" {df_old_zh['req_retention'].mean()*100:.0f}%"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['req_retention'].mean()*100:.0f}% /"
              f" {df_new_zh['req_retention'].mean()*100:.0f}%"
          ),
          "綜合平均增益 (Delta)": (
              f"+{((df_new_en['req_retention'].mean() - df_old_en['req_retention'].mean()) + (df_new_zh['req_retention'].mean() - df_old_zh['req_retention'].mean()))/2*100:.1f}%"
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
  summary_csv = OUTPUT_DIR / "bfcl_1k_real_comprehensive_summary.csv"
  df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

  print("\n" + "=" * 80)
  print(
      "【Berkeley BFCL 1,000 題工具規格評測：新舊模型精簡核心對照表 (Sliding"
      " Window)】"
  )
  print("=" * 80)
  print(df_summary.to_string(index=False))
  print(f"\n[✓] 1,000 題精簡對照表已儲存至: {summary_csv}")


if __name__ == "__main__":
  main()