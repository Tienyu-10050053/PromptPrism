# 測試文本切割效果
from pathlib import Path
import time
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

# 1. 鎖定模型目錄絕對路徑
CURRENT_DIR = Path(__file__).resolve().parent
MODEL_DIR = CURRENT_DIR / "output" / "prompt_boundary_tagger"

if not MODEL_DIR.exists():
    raise FileNotFoundError(f"找不到微調模型權重，請確認已執行 3_train.py 儲存至: {MODEL_DIR}")

print(f"[*] 正在載入已訓練之 Token 邊界分類模型: {MODEL_DIR} ...")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForTokenClassification.from_pretrained(str(MODEL_DIR))
model.eval()

# 測試在純 CPU 上的推論效能 (模擬最終 0 VRAM 部署環境)
device = torch.device("cpu")
model.to(device)

TEST_TEXT = """請注意，調度任務排程開始。

print("123")
temp = -15.0
if temp < 0:
    print("alert")

以下為可調用介面定義：
{
  "name": "dispatch_order",
  "parameters": {
    "type": "object",
    "properties": {
      "order_id": {"type": "string"}
    }
  }
}

待處理列表如下：
[
  {"order_id": "ORD-01", "weight": 4.5},
  {"order_id": "ORD-02", "weight": 12.0}
]

所有數據盤點完畢，請依據規則發派。
"""

# 2. Tokenize 並記錄精確字元 Offset
inputs = tokenizer(
    TEST_TEXT,
    return_offsets_mapping=True,
    return_tensors="pt",
    truncation=True,
    max_length=512,
)
offset_mapping = inputs["offset_mapping"][0].tolist()

# 3. 執行推論並量測前置耗時
start_t = time.perf_counter()
with torch.no_grad():
    input_tensors = {k: v.to(device) for k, v in inputs.items() if k != "offset_mapping"}
    outputs = model(**input_tensors)
    preds = torch.argmax(outputs.logits, dim=-1)[0].tolist()
infer_duration_ms = (time.perf_counter() - start_t) * 1000

id2label = model.config.id2label

# 4. 聚合 Token 為語義區塊 (Span Aggregation)
segments = []
current_type = None
start_char = 0

for (tok_start, tok_end), pred_id in zip(offset_mapping, preds):
    if tok_start == tok_end:  # 略過 [CLS], [SEP], [PAD]
        continue

    raw_label = id2label[pred_id]
    # 將 O 標籤映射為管線的 NARRATIVE，其餘去除 B-/I- 前綴
    ent_type = "NARRATIVE" if raw_label == "O" else raw_label.replace("B-", "").replace("I-", "")
    is_new_block = raw_label.startswith("B-")

    if current_type is None:
        current_type = ent_type
        start_char = tok_start
    elif is_new_block or ent_type != current_type:
        text_chunk = TEST_TEXT[start_char:tok_start].strip()
        if text_chunk:
            segments.append((current_type, text_chunk))
        current_type = ent_type
        start_char = tok_start

if current_type is not None and start_char < len(TEST_TEXT):
    text_chunk = TEST_TEXT[start_char:].strip()
    if text_chunk:
        segments.append((current_type, text_chunk))

# 5. 印出邊界聚合統計與切分成果
print("\n" + "=" * 25 + " [模型邊界預測切分結果] " + "=" * 25)
print(f"推論執行硬體 : {device} (0 MB GPU VRAM)")
print(f"前置模型耗時 : {infer_duration_ms:.2f} ms")
print("-" * 72)

for idx, (b_type, content) in enumerate(segments):
    print(f"\n[區塊 {idx+1}] 類別: <{b_type}>")
    print("-" * 45)
    print(content)

print("\n" + "=" * 72)