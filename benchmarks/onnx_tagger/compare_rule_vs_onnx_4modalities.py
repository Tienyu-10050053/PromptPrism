"""4-Modality Isolated Ablation: Rule-Only (use_neural=False) vs. Rule + ONNX Int8 (CPU)
(benchmarks/onnx_tagger/compare_rule_vs_onnx_4modalities.py)

Evaluates deterministic rules alone (`use_neural=False`) against the full hybrid
pipeline (`use_neural=True`, CPU ONNX Int8) on all 4 strictly isolated open-source
modalities:
  1. CODE      — Google MBPP (unfenced Python functions embedded in prose)
  2. SCHEMA    — UC Berkeley BFCL (standard JSON & Python-repr tool schemas)
  3. DATA      — Stanford WikiTableQuestions (Markdown pipe & Python-repr record lists)
  4. NARRATIVE — Adversarial prose with pseudo-code keywords (MeetingBank / real prose)

Usage (pure CPU, 0 MB VRAM):
    python benchmarks/onnx_tagger/compare_rule_vs_onnx_4modalities.py --max-per-mod 200
    python benchmarks/onnx_tagger/compare_rule_vs_onnx_4modalities.py --max-per-mod 1000
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import random
import shutil
import sys
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="jieba")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_prism import PromptPrism  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "benchmarks" / "onnx_tagger" / "data"
OUT_DIR = PROJECT_ROOT / "results" / "onnx_tagger"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================================
# 1. Dataset Loaders (Auto-Download + Local Cache)
# =====================================================================
def _download_file(urls: List[str], target_path: Path, min_bytes: int = 500) -> bool:
    if target_path.exists() and target_path.stat().st_size >= min_bytes:
        return True
    target_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            if len(raw) >= min_bytes:
                target_path.write_bytes(raw)
                return True
        except Exception:
            continue
    return False


def load_mbpp_code(max_samples: int, seed: int = 42) -> List[Dict[str, Any]]:
    mbpp_path = DATA_ROOT / "code_1k" / "mbpp.jsonl"
    _download_file(
        [
            "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
            "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/main/mbpp.jsonl",
        ],
        mbpp_path,
        min_bytes=100 * 1024,
    )
    items: List[Dict[str, Any]] = []
    if mbpp_path.exists():
        with mbpp_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    code = str(obj.get("code", "")).strip()
                    if 60 <= len(code) <= 650 and "\n" in code:
                        ast.parse(code)
                        items.append({"id": f"MBPP/{obj.get('task_id')}", "code": code})
                except Exception:
                    continue
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:max_samples]


def load_bfcl_schemas(max_samples: int, seed: int = 42) -> List[Dict[str, Any]]:
    bfcl_dir = DATA_ROOT / "bfcl"
    bfcl_dir.mkdir(parents=True, exist_ok=True)
    cats = ["simple", "multiple", "parallel", "parallel_multiple"]
    items: List[Dict[str, Any]] = []

    for cat in cats:
        fname = f"BFCL_v3_{cat}.json"
        fpath = bfcl_dir / fname
        if not (fpath.exists() and fpath.stat().st_size > 500):
            try:
                from huggingface_hub import hf_hub_download

                cached = hf_hub_download(
                    repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                    filename=fname,
                    repo_type="dataset",
                )
                shutil.copyfile(cached, fpath)
            except Exception:
                _download_file(
                    [
                        f"https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/{fname}"
                    ],
                    fpath,
                )
        if not fpath.exists():
            continue
        txt = fpath.read_text(encoding="utf-8").strip()
        rows = json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.splitlines() if l.strip()]
        for row in rows:
            funcs = row.get("function") or row.get("tools") or []
            if isinstance(funcs, dict):
                funcs = [funcs]
            if not funcs:
                continue
            sch = funcs[0].get("function", funcs[0]) if isinstance(funcs[0], dict) else None
            if not isinstance(sch, dict) or "parameters" not in sch or "name" not in sch:
                continue
            req = sch.get("parameters", {}).get("required", [])
            items.append({"id": f"{cat}_{row.get('id', len(items))}", "schema": sch, "required": req})
            if len(items) >= max_samples * 2:
                break
        if len(items) >= max_samples * 2:
            break

    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:max_samples]


def load_wtq_tables(max_samples: int, seed: int = 42) -> List[Dict[str, Any]]:
    zip_path = DATA_ROOT / "wtq" / "wtq_compact.zip"
    _download_file(
        [
            "https://github.com/ppasupat/WikiTableQuestions/releases/download/v1.0.2/WikiTableQuestions-1.0.2-compact.zip"
        ],
        zip_path,
        min_bytes=1024 * 1024,
    )
    items: List[Dict[str, Any]] = []
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as z:
            csv_files = sorted(
                f for f in z.namelist() if f.endswith(".csv") and "csv/" in f and not f.startswith("__MACOSX")
            )
            rng = random.Random(seed)
            rng.shuffle(csv_files)
            for fname in csv_files:
                try:
                    raw = z.read(fname).decode("utf-8", errors="ignore")
                    rows = list(csv.reader(io.StringIO(raw)))
                    if len(rows) < 4 or len(rows[0]) < 2 or len(rows[0]) > 8:
                        continue
                    headers = [h.strip().replace("\n", " ") or f"col_{i}" for i, h in enumerate(rows[0])]
                    if len(set(headers)) != len(headers):
                        continue
                    data_rows = []
                    for r in rows[1:6]:
                        if len(r) == len(headers):
                            data_rows.append({h: c.strip().replace("\n", " ") for h, c in zip(headers, r)})
                    if len(data_rows) >= 3:
                        items.append({"id": Path(fname).stem, "headers": headers, "records": data_rows})
                except Exception:
                    continue
                if len(items) >= max_samples:
                    break
    return items[:max_samples]


def load_adversarial_narrative(max_samples: int, seed: int = 42) -> List[str]:
    """Load real prose from MeetingBank if cached, else rich adversarial English/bilingual prose."""
    mb_path = DATA_ROOT / "narrative" / "meetingbank_test.json"
    texts: List[str] = []
    if mb_path.exists():
        raw = mb_path.read_text(encoding="utf-8")
        rows = json.loads(raw) if raw.strip().startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
        for r in rows:
            t = str(r.get("transcript") or r.get("source") or r.get("text") or "").strip()
            if len(t) >= 200:
                texts.append(t[:700])
            if len(texts) >= max_samples:
                break

    if len(texts) < max_samples:
        # Build realistic prose rich in pseudo-code keywords (class, import, return, for, def, try)
        pool = [
            "Please review the import tariff policy before approving any return request for business class travelers.",
            "When an exception is reported during checkout, try to verify whether the customer qualifies for a full return.",
            "For all members in the gold class tier, the refund window extends from 14 days to 30 days after delivery.",
            "Our regional compliance office will import updated shipping schedules from the central archive every Monday.",
            "If the customer refuses an exchange, pass the ticket to senior support while preserving the original invoice.",
            "In summary, the committee voted to return the proposed amendment for further review before the next session.",
            "Please note that standard class baggage allowances do not apply to international import freight shipments.",
            "During peak holiday periods, we recommend checking for alternative flights from nearby partner terminals.",
        ]
        rng = random.Random(seed)
        while len(texts) < max_samples:
            chosen = rng.sample(pool, 4)
            texts.append("\n".join(chosen))
    return texts[:max_samples]


# =====================================================================
# 2. Evaluation Runners
# =====================================================================
def eval_code(prism_rule: PromptPrism, prism_onnx: PromptPrism, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for mode_name, engine in [("Rule-Only", prism_rule), ("Rule+ONNX", prism_onnx)]:
        exact_ok = 0
        line_ratios = []
        tok_cuts = []
        lats = []
        for i, item in enumerate(samples):
            code = item["code"]
            # Unfenced Python block with non-def top-level lines
            bare_code = f"LIMIT_VAL = {10 + (i % 50)}\n{code}\nfinal_out = LIMIT_VAL + 1\n"
            prompt = (
                "Please carefully verify the following Python logic before running any tool:\n\n"
                f"{bare_code}\n"
                "Do not alter any variable names or indentation."
            )
            res = engine.compress(prompt, return_stats=True)
            code_lines = [ln.rstrip() for ln in bare_code.splitlines() if ln.strip()]
            comp_lines = [ln.rstrip() for ln in res.text.splitlines()]
            matched = sum(1 for ln in code_lines if ln in comp_lines)
            exact_ok += int(matched == len(code_lines))
            line_ratios.append(matched / max(len(code_lines), 1) * 100.0)
            tok_cuts.append(res.token_reduction_pct)
            lats.append(res.elapsed_ms)
        rows.append({
            "modality": "CODE_Unfenced_MBPP",
            "n_samples": len(samples),
            "mode": mode_name,
            "primary_metric": "Exact_Code_Survival_%",
            "primary_val": round(exact_ok / max(len(samples), 1) * 100.0, 2),
            "secondary_metric": "Line_Retention_%",
            "secondary_val": round(sum(line_ratios) / max(len(line_ratios), 1), 2),
            "token_cut_cl100k_pct": round(sum(tok_cuts) / max(len(tok_cuts), 1), 2),
            "avg_latency_ms": round(sum(lats) / max(len(lats), 1), 2),
        })
    return rows


def eval_schema(prism_rule: PromptPrism, prism_onnx: PromptPrism, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for fmt_name, use_pyrepr in [("SCHEMA_BFCL_JSON", False), ("SCHEMA_BFCL_PyRepr", True)]:
        for mode_name, engine in [("Rule-Only", prism_rule), ("Rule+ONNX", prism_onnx)]:
            schema_detected = 0
            req_intact = 0
            tok_cuts = []
            lats = []
            for item in samples:
                sch = item["schema"]
                sch_str = repr(sch) if use_pyrepr else json.dumps(sch, indent=2, ensure_ascii=False)
                prompt = (
                    "You are a tool-calling assistant. Inspect the following tool specification carefully:\n"
                    f"{sch_str}\n"
                    "Please make sure all required arguments are provided accurately."
                )
                res = engine.compress(prompt, return_stats=True)
                schema_detected += int(res.blocks.get("schemas", 0) >= 1)
                must = [sch["name"]] + [str(k) for k in item.get("required", [])]
                req_intact += int(all(m in res.text for m in must))
                tok_cuts.append(res.token_reduction_pct)
                lats.append(res.elapsed_ms)
            rows.append({
                "modality": fmt_name,
                "n_samples": len(samples),
                "mode": mode_name,
                "primary_metric": "Schema_Detected_%",
                "primary_val": round(schema_detected / max(len(samples), 1) * 100.0, 2),
                "secondary_metric": "Required_Keys_Intact_%",
                "secondary_val": round(req_intact / max(len(samples), 1) * 100.0, 2),
                "token_cut_cl100k_pct": round(sum(tok_cuts) / max(len(tok_cuts), 1), 2),
                "avg_latency_ms": round(sum(lats) / max(len(lats), 1), 2),
            })
    return rows


def eval_data(prism_rule: PromptPrism, prism_onnx: PromptPrism, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for fmt_name, use_pyrepr in [("DATA_WTQ_JSON", False), ("DATA_WTQ_PyRepr", True)]:
        for mode_name, engine in [("Rule-Only", prism_rule), ("Rule+ONNX", prism_onnx)]:
            data_detected = 0
            headers_intact = 0
            tok_cuts = []
            lats = []
            for item in samples:
                recs = item["records"]
                data_str = repr(recs) if use_pyrepr else json.dumps(recs, indent=2, ensure_ascii=False)
                prompt = (
                    "Here are the structured table records retrieved from the database:\n"
                    f"{data_str}\n"
                    "Please analyze the entries above and summarize key findings."
                )
                res = engine.compress(prompt, return_stats=True)
                data_detected += int(res.blocks.get("data_instances", 0) >= 1)
                headers_intact += int(all(h in res.text for h in item["headers"]))
                tok_cuts.append(res.token_reduction_pct)
                lats.append(res.elapsed_ms)
            rows.append({
                "modality": fmt_name,
                "n_samples": len(samples),
                "mode": mode_name,
                "primary_metric": "Data_Detected_%",
                "primary_val": round(data_detected / max(len(samples), 1) * 100.0, 2),
                "secondary_metric": "Headers_Intact_%",
                "secondary_val": round(headers_intact / max(len(samples), 1) * 100.0, 2),
                "token_cut_cl100k_pct": round(sum(tok_cuts) / max(len(tok_cuts), 1), 2),
                "avg_latency_ms": round(sum(lats) / max(len(lats), 1), 2),
            })
    return rows


def eval_narrative(prism_rule: PromptPrism, prism_onnx: PromptPrism, samples: List[str]) -> List[Dict[str, Any]]:
    rows = []
    for mode_name, engine in [("Rule-Only", prism_rule), ("Rule+ONNX", prism_onnx)]:
        zero_false_code = 0
        tok_cuts = []
        lats = []
        for txt in samples:
            res = engine.compress(txt, return_stats=True)
            zero_false_code += int(res.blocks.get("codes", 0) == 0)
            tok_cuts.append(res.token_reduction_pct)
            lats.append(res.elapsed_ms)
        rows.append({
            "modality": "NARRATIVE_Adversarial",
            "n_samples": len(samples),
            "mode": mode_name,
            "primary_metric": "Zero_False_Code_%",
            "primary_val": round(zero_false_code / max(len(samples), 1) * 100.0, 2),
            "secondary_metric": "N/A",
            "secondary_val": 0.0,
            "token_cut_cl100k_pct": round(sum(tok_cuts) / max(len(tok_cuts), 1), 2),
            "avg_latency_ms": round(sum(lats) / max(len(lats), 1), 2),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="4-Modality Rule-Only vs. Rule+ONNX Isolated Ablation")
    parser.add_argument("--max-per-mod", type=int, default=200, help="Max samples per modality (default: 200; 1000 for full)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[*] Loading isolated 4-modality benchmarks (max_per_mod={args.max_per_mod})...")
    code_s = load_mbpp_code(args.max_per_mod, args.seed)
    schema_s = load_bfcl_schemas(args.max_per_mod, args.seed)
    data_s = load_wtq_tables(args.max_per_mod, args.seed)
    narr_s = load_adversarial_narrative(args.max_per_mod, args.seed)
    print(f"[+] Loaded: CODE={len(code_s)}, SCHEMA={len(schema_s)}, DATA={len(data_s)}, NARRATIVE={len(narr_s)}")

    prism_rule = PromptPrism(profile="calibrated_60_40", use_neural=False)
    prism_onnx = PromptPrism(profile="calibrated_60_40", use_neural=True)

    all_rows: List[Dict[str, Any]] = []
    if code_s:
        all_rows.extend(eval_code(prism_rule, prism_onnx, code_s))
    if schema_s:
        all_rows.extend(eval_schema(prism_rule, prism_onnx, schema_s))
    if data_s:
        all_rows.extend(eval_data(prism_rule, prism_onnx, data_s))
    if narr_s:
        all_rows.extend(eval_narrative(prism_rule, prism_onnx, narr_s))

    csv_path = OUT_DIR / "rule_vs_onnx_4modalities_summary.csv"
    txt_path = OUT_DIR / "rule_vs_onnx_4modalities_report.txt"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    lines = [
        "=" * 98,
        f"4-Modality Isolated Ablation: Rule-Only vs. Rule + ONNX Int8 (max_per_mod={args.max_per_mod})",
        "=" * 98,
        f"{'Modality':<24} | {'N':>4} | {'Mode':<10} | {'Primary Metric':>14} | {'Secondary':>10} | {'cl100k Cut':>10} | {'Avg ms':>8}",
        "-" * 98,
    ]
    for r in all_rows:
        lines.append(
            f"{r['modality']:<24} | {r['n_samples']:>4} | {r['mode']:<10} | "
            f"{r['primary_val']:>13.1f}% | {r['secondary_val']:>9.1f}% | "
            f"{r['token_cut_cl100k_pct']:>9.2f}% | {r['avg_latency_ms']:>8.1f}"
        )
    lines.append("=" * 98)
    report = "\n".join(lines)
    print("\n" + report)
    txt_path.write_text(report + "\n", encoding="utf-8")
    print(f"\n[+] Saved CSV: {csv_path}")
    print(f"[+] Saved TXT: {txt_path}")


if __name__ == "__main__":
    main()
