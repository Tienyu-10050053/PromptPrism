# 本地 GPU 微調 Token 分類模型 (強化診斷版)
import json
from pathlib import Path
import numpy as np
import torch
import evaluate
from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

CURRENT_DIR = Path(__file__).resolve().parent
DATA_DIR = CURRENT_DIR / "data"
OUTPUT_MODEL_DIR = CURRENT_DIR / "output" / "prompt_boundary_tagger"

MODEL_NAME = "google-bert/bert-base-chinese"

LABELS = ["O", "B-CODE", "I-CODE", "B-SCHEMA", "I-SCHEMA", "B-DATA", "I-DATA"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

train_path = DATA_DIR / "train_dataset.json"
val_path = DATA_DIR / "val_dataset.json"

if not train_path.exists() or not val_path.exists():
    raise FileNotFoundError(f"找不到資料集檔案，請先執行 2_build_dataset.py 產出至: {DATA_DIR}")

print("[*] 正在載入訓練與驗證資料集...")
with open(train_path, "r", encoding="utf-8") as f:
    train_dataset = Dataset.from_list(json.load(f))
with open(val_path, "r", encoding="utf-8") as f:
    val_dataset = Dataset.from_list(json.load(f))

if "offset_mapping" in train_dataset.column_names:
    train_dataset = train_dataset.remove_columns(["offset_mapping"])
if "offset_mapping" in val_dataset.column_names:
    val_dataset = val_dataset.remove_columns(["offset_mapping"])

print(f"[+] 資料集載入完成: 訓練集 {len(train_dataset)} 筆，驗證集 {len(val_dataset)} 筆。")

print(f"[*] 正在載入 {MODEL_NAME} (safetensors 權重)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    id2label=ID2LABEL,
    label2id=LABEL2ID,
    use_safetensors=True,
)

seqeval = evaluate.load("seqeval")


def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [ID2LABEL[p_idx] for (p_idx, l_idx) in zip(prediction, label) if l_idx != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [ID2LABEL[l_idx] for (p_idx, l_idx) in zip(prediction, label) if l_idx != -100]
        for prediction, label in zip(predictions, labels)
    ]
    results = seqeval.compute(predictions=true_predictions, references=true_labels)
    
    metrics = {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
    }
    # 額外展開各類別獨立 F1，方便監控 DATA / SCHEMA / CODE 表現
    for cat in ["CODE", "SCHEMA", "DATA"]:
        if cat in results:
            metrics[f"f1_{cat}"] = results[cat]["f1"]
    return metrics


training_args = TrainingArguments(
    output_dir=str(OUTPUT_MODEL_DIR),
    learning_rate=3e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=4,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    logging_steps=50,
    fp16=torch.cuda.is_available(),
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    report_to="none",
)

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer, padding=True)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

print("\n" + "=" * 55)
print(f">>> 開始執行模型微調訓練 (Device: {'CUDA GPU' if torch.cuda.is_available() else 'CPU'})...")
print("=" * 55)
trainer.train()

print("\n[*] 正在儲存最佳模型與配置...")
OUTPUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(OUTPUT_MODEL_DIR), safe_serialization=True)
tokenizer.save_pretrained(str(OUTPUT_MODEL_DIR))
print(f"[🎉] 微調完成！最佳權重已封裝至: {OUTPUT_MODEL_DIR.resolve()}")