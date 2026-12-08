from pathlib import Path
import time
import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
import onnxruntime as ort
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

CURRENT_DIR = Path(__file__).resolve().parent
MODEL_DIR = CURRENT_DIR / "output" / "prompt_boundary_tagger"

if not MODEL_DIR.exists():
    raise FileNotFoundError(f"找不到模型目錄: {MODEL_DIR}")

FP32_ONNX_PATH = MODEL_DIR / "model.onnx"
INT8_ONNX_PATH = MODEL_DIR / "model_int8.onnx"

print(f"[*] 載入 PyTorch 權重: {MODEL_DIR} ...")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForTokenClassification.from_pretrained(str(MODEL_DIR))
model.eval()

# ---------------------------------------------------------------------
# 1. 導出 FP32 ONNX 模型 (支援動態 Batch 與 Sequence Length)
# ---------------------------------------------------------------------
print("[*] 正在導出為 FP32 ONNX 模型...")
dummy_text = "系統全域調度與溫控監控任務。"
dummy_inputs = tokenizer(dummy_text, return_tensors="pt")

input_names = ["input_ids", "attention_mask"]
dummy_tuple = (dummy_inputs["input_ids"], dummy_inputs["attention_mask"])
dynamic_axes = {
    "input_ids": {0: "batch_size", 1: "sequence_length"},
    "attention_mask": {0: "batch_size", 1: "sequence_length"},
    "logits": {0: "batch_size", 1: "sequence_length"},
}

if "token_type_ids" in dummy_inputs:
    input_names.append("token_type_ids")
    dummy_tuple = (
        dummy_inputs["input_ids"],
        dummy_inputs["attention_mask"],
        dummy_inputs["token_type_ids"],
    )
    dynamic_axes["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}

torch.onnx.export(
    model,
    dummy_tuple,
    f=str(FP32_ONNX_PATH),
    input_names=input_names,
    output_names=["logits"],
    dynamic_axes=dynamic_axes,
    opset_version=17,
    do_constant_folding=True,
)
print(f"[+] FP32 ONNX 導出成功: {FP32_ONNX_PATH} ({FP32_ONNX_PATH.stat().st_size / 1024 / 1024:.2f} MB)")

# ---------------------------------------------------------------------
# 2. 執行動態 Int8 量化
# ---------------------------------------------------------------------
print("[*] 正在執行動態 Int8 量化 (Dynamic Quantization)...")
quantize_dynamic(
    model_input=str(FP32_ONNX_PATH),
    model_output=str(INT8_ONNX_PATH),
    weight_type=QuantType.QInt8,
)
print(f"[+] Int8 量化完成: {INT8_ONNX_PATH} ({INT8_ONNX_PATH.stat().st_size / 1024 / 1024:.2f} MB)")

# ---------------------------------------------------------------------
# 3. 實機推論速度與精準度基準測試
# ---------------------------------------------------------------------
test_prompt = """系統調度啟動。
print("123")
temp_limit = -15.0
if temp_limit < 0:
    print("冷庫警戒模式啟動")
{"name": "dispatch_order", "parameters": {"order_id": {"type": "string"}}}
[{"order_id": "ORD-01", "weight": 4.5}]
請於 18:30 前完成。"""

inputs = tokenizer(test_prompt, return_tensors="pt", max_length=512, truncation=True)

# A. PyTorch CPU 基準測速
with torch.no_grad():
    t0 = time.perf_counter()
    pt_out = model(**inputs).logits
    pt_duration = (time.perf_counter() - t0) * 1000
    pt_preds = torch.argmax(pt_out, dim=-1)[0].numpy()

# B. ONNX Runtime Int8 測速
session_options = ort.SessionOptions()
session_options.intra_op_num_threads = 4
session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

ort_session = ort.InferenceSession(
    str(INT8_ONNX_PATH),
    sess_options=session_options,
    providers=["CPUExecutionProvider"],
)

ort_inputs = {
    "input_ids": inputs["input_ids"].numpy(),
    "attention_mask": inputs["attention_mask"].numpy(),
}
if "token_type_ids" in inputs:
    ort_inputs["token_type_ids"] = inputs["token_type_ids"].numpy()

# 暖機 1 次
_ = ort_session.run(None, ort_inputs)

t1 = time.perf_counter()
ort_outs = ort_session.run(None, ort_inputs)
ort_duration = (time.perf_counter() - t1) * 1000
ort_preds = np.argmax(ort_outs[0], axis=-1)[0]

# 一致性比對
match_rate = (pt_preds == ort_preds).mean() * 100

print("\n" + "=" * 55)
print(">>> [量化前後 CPU 效能與精度對比成果]")
print("=" * 55)
print(f"PyTorch CPU (FP32) 耗時 : {pt_duration:.2f} ms")
print(f"ONNX CPU (Int8) 耗時    : {ort_duration:.2f} ms (加速比: {pt_duration / max(ort_duration, 0.1):.2f}x)")
print(f"Token 標註預測一致率   : {match_rate:.2f}%")
print("=" * 55)