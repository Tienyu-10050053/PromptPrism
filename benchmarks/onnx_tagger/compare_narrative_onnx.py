# PromptPrism ONNX 邊界標註器評測：NARRATIVE (MeetingBank + VCSUM)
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

# 徹底抑制動態編譯與分詞解析之警告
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
DATA_DIR = PROJECT_ROOT / "benchmarks" / "onnx_tagger" / "data" / "narrative"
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
# 2. 自動載入本機 MeetingBank (500 題) + LongBench-VCSUM (500 題)
# ==========================================
def load_real_meetingbank_cases(max_samples: int = 500) -> list[dict]:
  """由本機讀取 500 題真實英文城市議會發言長篇散文"""
  mb_file = DATA_DIR / "meetingbank_test.json"
  if not mb_file.exists():
    raise FileNotFoundError(f"找不到 MeetingBank 檔案: {mb_file}")

  content = mb_file.read_text(encoding="utf-8")
  raw_list = (
      json.loads(content)
      if content.strip().startswith("[")
      else [
          json.loads(line) for line in content.splitlines() if line.strip()
      ]
  )

  cases = []
  for item in raw_list:
    text = (
        item.get("transcript")
        or item.get("source")
        or item.get("text")
        or item.get("summary")
    )
    if not text or len(text.strip()) < 150:
      continue

    clean_text = text.strip()
    if len(clean_text) > 800:
      cut_idx = clean_text.find(". ", 600)
      clean_text = clean_text[: cut_idx + 1] if cut_idx != -1 else clean_text[:750]

    cases.append({
        "case_id": item.get("id") or f"Meeting_{len(cases):03d}",
        "text": clean_text,
    })
    if len(cases) >= max_samples:
      break

  print(f"[✓] 成功載入微軟 MeetingBank 官方真實英文會議散文共: {len(cases)} 題")
  return cases


def load_longbench_vcsum_cases(max_samples: int = 500) -> list[dict]:
  """由本機讀取 500 題清華官方真實中文長篇會議討論散文"""
  vcsum_file = DATA_DIR / "vcsum.jsonl"
  if not vcsum_file.exists():
    raise FileNotFoundError(f"找不到 LongBench-VCSUM 檔案: {vcsum_file}")

  cases = []
  with open(vcsum_file, "r", encoding="utf-8") as f:
    for line in f:
      if not line.strip():
        continue
      try:
        item = json.loads(line)
        raw_text = (
            item.get("context")
            or item.get("input")
            or item.get("meeting")
            or ""
        )
        if not raw_text or len(raw_text.strip()) < 150:
          continue

        clean_text = raw_text.strip()
        if len(clean_text) > 750:
          cut_idx = clean_text.find("。", 550)
          clean_text = (
              clean_text[: cut_idx + 1] if cut_idx != -1 else clean_text[:700]
          )

        cases.append({
            "case_id": item.get("_id") or f"VCSUM_{len(cases):03d}",
            "text": clean_text,
        })
        if len(cases) >= max_samples:
          break
      except Exception:
        continue

  print(
      f"[✓] 成功解析清華 LongBench-VCSUM 官方真實中文會議散文共: {len(cases)} 題"
  )
  return cases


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


# ==========================================
# 4. NARRATIVE 評測引擎 (考核不誤切與假結構抑制)
# ==========================================
def evaluate_narrative_suite(
    session: ort.InferenceSession,
    cases: list[dict],
    model_name: str,
    stage_label: str,
) -> pd.DataFrame:
  print(f"[*] 正在評測 [{model_name}] ({stage_label}) ...")
  records = []

  for item in cases:
    case_id = item["case_id"]
    text = item["text"]

    tags, offsets, lat_ms = run_inference_sliding_window(session, text)

    total_tokens = len(tags)
    code_tokens = sum(1 for t in tags if "CODE" in t)
    schema_tokens = sum(1 for t in tags if "SCHEMA" in t)
    data_tokens = sum(1 for t in tags if "DATA" in t)
    o_tokens = sum(1 for t in tags if t == "O")

    # 指標 1：純散文放行率 (零誤切)
    clean_pass = (
        (code_tokens == 0 and schema_tokens == 0 and data_tokens == 0)
        if total_tokens > 0
        else True
    )

    # 指標 2：背景純度 / 假結構抑制率
    background_purity = (o_tokens / total_tokens) if total_tokens > 0 else 1.0

    # 指標 3：假代碼誤剪抑制率
    code_resistance = (
        (1.0 - (code_tokens / total_tokens)) if total_tokens > 0 else 1.0
    )

    records.append({
        "case_id": case_id,
        "clean_pass": clean_pass,
        "background_purity": background_purity,
        "code_resistance": code_resistance,
        "code_tokens": code_tokens,
        "schema_tokens": schema_tokens,
        "data_tokens": data_tokens,
        "total_tokens": total_tokens,
        "latency_ms": round(lat_ms, 2),
    })

  return pd.DataFrame(records)


def main():
  print("=" * 80)
  print(
      ">>> 啟動 1,000 題 MeetingBank & LongBench-VCSUM (NARRATIVE 散文) 綜合評測"
      " (Sliding Window)"
  )
  print("=" * 80)

  # 載入雙語各 500 題真實會議題庫 (合計 1,000 題)
  en_cases = load_real_meetingbank_cases(max_samples=500)
  zh_cases = load_longbench_vcsum_cases(max_samples=500)

  sess_old = load_onnx_session(OLD_ONNX_PATH)
  sess_new = load_onnx_session(NEW_ONNX_PATH)

  # 階段一：微軟 MeetingBank 英文長篇會議散文 (500 題)
  print("\n【階段一】：MeetingBank (ACL 2023) 500 題英文長篇會議散文評測")
  df_old_en = evaluate_narrative_suite(
      sess_old, en_cases, "舊版模型", "英文 MeetingBank"
  )
  df_new_en = evaluate_narrative_suite(
      sess_new, en_cases, "新版模型", "英文 MeetingBank"
  )

  df_old_en.to_csv(
      OUTPUT_DIR / "narrative_1k_en_old_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_new_en.to_csv(
      OUTPUT_DIR / "narrative_1k_en_new_results.csv",
      index=False,
      encoding="utf-8-sig",
  )

  # 階段二：清華 LongBench-VCSUM 中文長篇會議散文 (500 題)
  print("\n【階段二】：清華 LongBench-VCSUM (ACL 2024) 500 題中文長篇會議散文評測")
  df_old_zh = evaluate_narrative_suite(
      sess_old, zh_cases, "舊版模型", "中文 LongBench-VCSUM"
  )
  df_new_zh = evaluate_narrative_suite(
      sess_new, zh_cases, "新版模型", "中文 LongBench-VCSUM"
  )

  df_old_zh.to_csv(
      OUTPUT_DIR / "narrative_1k_zh_old_results.csv",
      index=False,
      encoding="utf-8-sig",
  )
  df_new_zh.to_csv(
      OUTPUT_DIR / "narrative_1k_zh_new_results.csv",
      index=False,
      encoding="utf-8-sig",
  )

  # 建立精簡 4 列核心總表
  summary_rows = [
      {
          "核心評測指標": "1. 純散文放行率 (Clean Pass Rate, 零誤切)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['clean_pass'].mean()*100:.0f}% /"
              f" {df_old_zh['clean_pass'].mean()*100:.0f}%"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['clean_pass'].mean()*100:.0f}% /"
              f" {df_new_zh['clean_pass'].mean()*100:.0f}%"
          ),
          "綜合平均增益 (Delta)": (
              f"+{((df_new_en['clean_pass'].mean() - df_old_en['clean_pass'].mean()) + (df_new_zh['clean_pass'].mean() - df_old_zh['clean_pass'].mean()))/2*100:.1f}%"
          ),
      },
      {
          "核心評測指標": "2. 假結構抑制率 (Background Purity)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['background_purity'].mean()*100:.1f}% /"
              f" {df_old_zh['background_purity'].mean()*100:.1f}%"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['background_purity'].mean()*100:.1f}% /"
              f" {df_new_zh['background_purity'].mean()*100:.1f}%"
          ),
          "綜合平均增益 (Delta)": (
              f"+{((df_new_en['background_purity'].mean() - df_old_en['background_purity'].mean()) + (df_new_zh['background_purity'].mean() - df_old_zh['background_purity'].mean()))/2*100:.1f}%"
          ),
      },
      {
          "核心評測指標": "3. 假代碼抵抗率 (False Code Resistance)",
          "舊模型 (EN / 雙語)": (
              f"{df_old_en['code_resistance'].mean()*100:.1f}% /"
              f" {df_old_zh['code_resistance'].mean()*100:.1f}%"
          ),
          "新模型 (EN / 雙語)": (
              f"{df_new_en['code_resistance'].mean()*100:.1f}% /"
              f" {df_new_zh['code_resistance'].mean()*100:.1f}%"
          ),
          "綜合平均增益 (Delta)": (
              f"+{((df_new_en['code_resistance'].mean() - df_old_en['code_resistance'].mean()) + (df_new_zh['code_resistance'].mean() - df_old_zh['code_resistance'].mean()))/2*100:.1f}%"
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
  summary_csv = OUTPUT_DIR / "narrative_1k_comprehensive_summary.csv"
  df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

  print("\n" + "=" * 80)
  print(
      "【MeetingBank & LongBench-VCSUM 1,000 題雙語散文評測：新舊模型精簡核心對照表"
      " (Sliding Window)】"
  )
  print("=" * 80)
  print(df_summary.to_string(index=False))
  print(f"\n[✓] 1,000 題精簡對照表已儲存至: {summary_csv}")


if __name__ == "__main__":
  main()