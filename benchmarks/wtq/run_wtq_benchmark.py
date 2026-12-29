"""WikiTableQuestions (WTQ) Structured Table QA Compression Benchmark
(benchmarks/wtq/run_wtq_benchmark.py)

Evaluates real-token compression (`tiktoken:cl100k_base` & `o200k_base`) and end-to-end
table reasoning accuracy on the official Stanford WikiTableQuestions unseen-table test split
(`pristine-unseen-tables.tsv`).

Compares strategies (4 core pillars + optional ablations):
  1. raw             — Pretty-printed JSON records array (standard API / SQL-to-JSON output)
  2. toon            — Official TOON (`toon-format`, 2025 tabular LLM serialization SOTA)
  3. llmlingua2_r085 — Microsoft LLMLingua-2 rate=0.85 (universal extractive SOTA, GPU)
  4. llmlingua2_r055 — Microsoft LLMLingua-2 rate=0.55 (aggressive universal SOTA, GPU)
  5. promptprism     — PromptPrism calibrated_60_40 (Pure CPU, 0 MB VRAM -> Flattened CSV)
  6. json_minify     — Optional minified JSON baseline

Quick local compression-only dry run (no Ollama / GPU required):
    python benchmarks/wtq/run_wtq_benchmark.py --dry-run-compression --tasks 300 --groups raw json_minify promptprism

Full 300-task 4-group end-to-end benchmark on RTX 4000:
    python benchmarks/wtq/run_wtq_benchmark.py --groups raw llmlingua2_r085 toon promptprism --tasks 300 --model qwen27b-iq4:latest
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=UserWarning, module="jieba")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_prism import PromptPrism  # noqa: E402
from prompt_prism.token_counter import compute_token_stats, count_tokens  # noqa: E402

WTQ_ZIP_PATH = PROJECT_ROOT / "benchmarks" / "onnx_tagger" / "data" / "wtq" / "wtq_compact.zip"
WTQ_OFFICIAL_URL = (
    "https://github.com/ppasupat/WikiTableQuestions/releases/download/v1.0.2/"
    "WikiTableQuestions-1.0.2-compact.zip"
)


# =====================================================================
# 1. Official Stanford WTQ Loader (pristine-unseen-tables.tsv)
# =====================================================================
def ensure_wtq_zip(zip_path: Path) -> Path:
    if zip_path.exists() and zip_path.stat().st_size > 1024 * 1024:
        return zip_path
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading Stanford WTQ v1.0.2 archive to {zip_path} ...", flush=True)
    req = urllib.request.Request(
        WTQ_OFFICIAL_URL,
        headers={"User-Agent": "Mozilla/5.0 (PromptPrism Benchmark)"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return zip_path


def _parse_csv_to_records(csv_text: str) -> List[Dict[str, str]]:
    reader = csv.reader(io.StringIO(csv_text))
    rows = [r for r in reader if any(c.strip() for c in r)]
    if len(rows) < 2:
        return []
    raw_headers = [h.strip() or f"col_{i}" for i, h in enumerate(rows[0])]
    # Deduplicate headers cleanly
    seen: Dict[str, int] = {}
    headers: List[str] = []
    for h in raw_headers:
        clean_h = re.sub(r"\s+", " ", h)
        if clean_h in seen:
            seen[clean_h] += 1
            headers.append(f"{clean_h}_{seen[clean_h]}")
        else:
            seen[clean_h] = 0
            headers.append(clean_h)

    records: List[Dict[str, str]] = []
    for row in rows[1:]:
        padded = row + [""] * max(0, len(headers) - len(row))
        rec = {headers[i]: re.sub(r"\s+", " ", padded[i].strip()) for i in range(len(headers))}
        records.append(rec)
    return records


def load_wtq_tasks(
    max_tasks: int = 300,
    min_rows: int = 5,
    max_rows: int = 60,
    max_cols: int = 15,
    max_raw_tokens: int = 6000,
) -> List[Dict[str, Any]]:
    """Load official WTQ unseen-table QA tasks, maximizing unique table coverage."""
    zip_path = ensure_wtq_zip(WTQ_ZIP_PATH)
    tasks: List[Dict[str, Any]] = []
    table_cache: Dict[str, Optional[List[Dict[str, str]]]] = {}
    used_tables_pass1: set[str] = set()
    overflow_candidates: List[Dict[str, Any]] = []

    with zipfile.ZipFile(zip_path, "r") as z:
        tsv_member = next(
            n for n in z.namelist() if n.endswith("data/pristine-unseen-tables.tsv")
        )
        tsv_text = z.read(tsv_member).decode("utf-8")
        reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")

        for row in reader:
            qid = (row.get("id") or "").strip()
            question = (row.get("utterance") or "").strip()
            rel_csv = (row.get("context") or "").strip()
            target = (row.get("targetValue") or "").strip()
            if not qid or not question or not rel_csv or not target:
                continue

            zip_csv = f"WikiTableQuestions/{rel_csv}"
            if zip_csv not in table_cache:
                try:
                    raw_csv = z.read(zip_csv).decode("utf-8", errors="replace")
                    recs = _parse_csv_to_records(raw_csv)
                    if not (min_rows <= len(recs) <= max_rows) or not (2 <= len(recs[0]) <= max_cols):
                        table_cache[zip_csv] = None
                    else:
                        raw_json_str = json.dumps(recs, indent=2, ensure_ascii=False)
                        raw_tok, _ = count_tokens(raw_json_str, tokenizer="cl100k_base")
                        if raw_tok > max_raw_tokens:
                            table_cache[zip_csv] = None
                        else:
                            table_cache[zip_csv] = recs
                except Exception:
                    table_cache[zip_csv] = None

            recs = table_cache[zip_csv]
            if recs is None:
                continue

            item = {
                "id": qid,
                "question": question,
                "table_id": rel_csv,
                "records": recs,
                "num_rows": len(recs),
                "num_cols": len(recs[0]),
                "answers": [a.strip() for a in target.split("|") if a.strip()],
                "target_raw": target,
            }
            if rel_csv not in used_tables_pass1:
                used_tables_pass1.add(rel_csv)
                tasks.append(item)
                if len(tasks) >= max_tasks:
                    break
            else:
                overflow_candidates.append(item)

    if len(tasks) < max_tasks:
        tasks.extend(overflow_candidates[: max_tasks - len(tasks)])
    return tasks[:max_tasks]


# =====================================================================
# 2. Prompt Construction & Strategy Compression
# =====================================================================
WTQ_SYSTEM_PROMPT = (
    "You are a precise tabular data analyst. Answer the user's question based strictly on the provided table.\n"
    "Output ONLY the concise final answer wrapped inside <answer>...</answer> tags, with no extra explanation.\n"
    "If the answer is a list of items, separate them with ' | ' inside the tags.\n"
    "Respond directly without internal reasoning. /no_think"
)


def build_raw_table_block(records: List[Dict[str, str]]) -> str:
    return json.dumps(records, indent=2, ensure_ascii=False)


def compress_table_block(
    group: str,
    records: List[Dict[str, str]],
    prism: PromptPrism,
    llmlingua_device: str,
) -> Tuple[str, str, float]:
    """Return (raw_table_str, compressed_table_str, overhead_sec)."""
    raw_tbl = build_raw_table_block(records)
    t0 = time.perf_counter()

    if group == "raw":
        return raw_tbl, raw_tbl, 0.0

    if group == "json_minify":
        comp = json.dumps(records, separators=(",", ":"), ensure_ascii=False)
        return raw_tbl, comp, time.perf_counter() - t0

    if group == "toon":
        import toon_format

        dumps_fn = getattr(toon_format, "dumps", None) or getattr(toon_format, "encode")
        comp = dumps_fn({"table": records})
        return raw_tbl, comp, time.perf_counter() - t0

    if group == "promptprism":
        comp = prism.compress(raw_tbl)
        return raw_tbl, comp, time.perf_counter() - t0

    if group.startswith("llmlingua2_r"):
        from prompt_prism.llmlingua_baseline import compress_text_llmlingua2

        rate_digits = group.split("llmlingua2_r", 1)[1]
        rate = float(f"0.{rate_digits[1:]}") if rate_digits.startswith("0") else float(rate_digits)
        res = compress_text_llmlingua2(raw_tbl, rate=rate, device=llmlingua_device)
        return raw_tbl, res["compressed_prompt"], time.perf_counter() - t0

    raise ValueError(f"Unknown WTQ group: {group}")


# =====================================================================
# 3. Official-Style WTQ Denotation & Exact-Match Scorer
# =====================================================================
def _extract_answer(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    m = re.search(r"<answer>(.*?)</answer>", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: take last non-empty line
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _normalize_atom(s: str) -> str:
    s = s.strip().lower()
    s = s.strip("\"'`.,:;!?")
    s = re.sub(r"\s+", " ", s)
    # Remove thousands commas inside pure numbers (e.g., 100,000 -> 100000)
    s_num = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s_num


def _to_float(s: str) -> Optional[float]:
    cleaned = _normalize_atom(s).replace("$", "").replace("%", "").replace("€", "").replace("£", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _atom_match(pred: str, gold: str) -> bool:
    np = _normalize_atom(pred)
    ng = _normalize_atom(gold)
    if np == ng:
        return True
    fp, fg = _to_float(np), _to_float(ng)
    if fp is not None and fg is not None:
        if abs(fp - fg) <= max(1e-4, 1e-4 * abs(fg)):
            return True
    return False


def score_wtq_prediction(raw_output: str, gold_answers: List[str]) -> Tuple[str, bool, bool]:
    """Return (extracted_answer, exact_match_ok, relaxed_match_ok)."""
    pred = _extract_answer(raw_output)
    if not pred:
        return "", False, False

    if len(gold_answers) == 1:
        gold = gold_answers[0]
        em = _atom_match(pred, gold)
        relaxed = em or (_normalize_atom(gold) in _normalize_atom(pred) and len(_normalize_atom(gold)) >= 2)
        return pred, em, relaxed

    # Multi-item gold answer (e.g., "Alice | Bob")
    pred_parts = [p.strip() for p in re.split(r"\s*\|\s*|,\s*", pred) if p.strip()]
    if len(pred_parts) == len(gold_answers):
        used = set()
        hits = 0
        for g in gold_answers:
            for i, p in enumerate(pred_parts):
                if i not in used and _atom_match(p, g):
                    used.add(i)
                    hits += 1
                    break
        if hits == len(gold_answers):
            return pred, True, True

    np = _normalize_atom(pred)
    relaxed = all(_normalize_atom(g) in np for g in gold_answers)
    return pred, False, relaxed


# =====================================================================
# 4. Ollama Native API Caller (think=False)
# =====================================================================
def _ollama_root_url(base_url: str) -> str:
    u = base_url.rstrip("/")
    return u[:-3] if u.endswith("/v1") else u


def warmup_ollama(base_url: str, model: str) -> None:
    import requests

    url = f"{_ollama_root_url(base_url)}/api/chat"
    t0 = time.perf_counter()
    print(f"[*] Warming up Ollama model '{model}' at {url} ...", flush=True)
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 8},
        "messages": [{"role": "user", "content": "Say OK. /no_think"}],
    }
    r = requests.post(url, json=payload, timeout=180)
    r.raise_for_status()
    print(f"[✓] Ollama ready ({time.perf_counter() - t0:.2f}s).", flush=True)


def call_ollama_chat(base_url: str, model: str, user_prompt: str, timeout: int = 180) -> Tuple[str, float]:
    import requests

    url = f"{_ollama_root_url(base_url)}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 128},
        "messages": [
            {"role": "system", "content": WTQ_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    t0 = time.perf_counter()
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    elapsed = time.perf_counter() - t0
    content = str(r.json().get("message", {}).get("content", "") or "")
    return content, elapsed


# =====================================================================
# 5. Main Runner
# =====================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="WTQ Structured Table QA Compression Benchmark")
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["raw", "llmlingua2_r085", "toon", "promptprism"],
        help="Groups to run (raw, json_minify, toon, llmlingua2_r085, llmlingua2_r055, promptprism)",
    )
    parser.add_argument("--tasks", type=int, default=300, help="Number of WTQ unseen-table tasks")
    parser.add_argument("--model", type=str, default="qwen27b-iq4:latest", help="Ollama model name")
    parser.add_argument("--base-url", type=str, default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    parser.add_argument("--llmlingua-device", type=str, default="cuda")
    parser.add_argument("--dry-run-compression", action="store_true", help="Only measure real token compression")
    args = parser.parse_args()

    print(f"[*] Loading Stanford WTQ unseen-table split (target={args.tasks} tasks)...")
    tasks = load_wtq_tasks(max_tasks=args.tasks)
    uniq_tables = len({t["table_id"] for t in tasks})
    print(f"[+] Loaded {len(tasks)} WTQ tasks across {uniq_tables} unique unseen Wikipedia tables.")

    prism = PromptPrism(profile="calibrated_60_40", use_neural=True)

    if args.dry_run_compression:
        print("\n=== WTQ Dry-Run Compression Audit (Real BPE Tokens, No LLM Calls) ===")
        print(f"{'Group':<18} | {'Avg Raw Tok':>11} | {'Avg Comp Tok':>12} | {'cl100k Cut':>10} | {'o200k Cut':>10} | {'Avg ms':>8}")
        print("-" * 84)
        for grp in args.groups:
            if grp.startswith("llmlingua2_"):
                continue
            raw_t, comp_t, cl_c, o2_c, ovhs = [], [], [], [], []
            for t in tasks:
                raw_tbl, comp_tbl, ovh = compress_table_block(grp, t["records"], prism, args.llmlingua_device)
                st_cl = compute_token_stats(raw_tbl, comp_tbl, tokenizer="cl100k_base")
                st_o2 = compute_token_stats(raw_tbl, comp_tbl, tokenizer="o200k_base")
                raw_t.append(st_cl["origin_tokens"])
                comp_t.append(st_cl["compressed_tokens"])
                cl_c.append(st_cl["token_reduction_rate"])
                o2_c.append(st_o2["token_reduction_rate"])
                ovhs.append(ovh * 1000.0)
            print(
                f"{grp:<18} | {sum(raw_t)/len(raw_t):>11.1f} | {sum(comp_t)/len(comp_t):>12.1f} | "
                f"{sum(cl_c)/len(cl_c):>9.2f}% | {sum(o2_c)/len(o2_c):>9.2f}% | {sum(ovhs)/len(ovhs):>8.1f}"
            )
        return

    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    out_dir = PROJECT_ROOT / "results" / f"wtq_{safe_model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    warmup_ollama(args.base_url, args.model)

    for grp in args.groups:
        detail_csv = out_dir / f"wtq_details_{grp}.csv"
        done_ids: set[str] = set()
        records: List[Dict[str, Any]] = []
        if detail_csv.exists():
            with detail_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    done_ids.add(row["task_id"])
                    records.append(row)
            print(f"[*] Resuming WTQ group '{grp}': {len(done_ids)}/{len(tasks)} completed.")

        print(f"\n================ Running WTQ Group: {grp} ({len(tasks)} tasks) ================")
        for idx, t in enumerate(tasks, 1):
            tid = t["id"]
            if tid in done_ids:
                continue

            raw_tbl, comp_tbl, ovh_s = compress_table_block(grp, t["records"], prism, args.llmlingua_device)
            raw_user = f"Table:\n{raw_tbl}\n\nQuestion: {t['question']}"
            comp_user = f"Table:\n{comp_tbl}\n\nQuestion: {t['question']}"

            tbl_cl = compute_token_stats(raw_tbl, comp_tbl, tokenizer="cl100k_base")
            tbl_o2 = compute_token_stats(raw_tbl, comp_tbl, tokenizer="o200k_base")
            tot_cl = compute_token_stats(
                WTQ_SYSTEM_PROMPT + "\n" + raw_user,
                WTQ_SYSTEM_PROMPT + "\n" + comp_user,
                tokenizer="cl100k_base",
            )

            try:
                out_text, llm_sec = call_ollama_chat(args.base_url, args.model, comp_user)
                pred_ans, em_ok, relaxed_ok = score_wtq_prediction(out_text, t["answers"])
            except Exception as exc:
                print(f"  [!] [{grp}] {tid} ERROR: {exc}", flush=True)
                pred_ans, llm_sec, em_ok, relaxed_ok = f"ERROR: {exc}", 0.0, False, False

            rec = {
                "group": grp,
                "task_id": tid,
                "table_id": t["table_id"],
                "num_rows": t["num_rows"],
                "num_cols": t["num_cols"],
                "gold_answer": t["target_raw"],
                "pred_answer": pred_ans[:200],
                "exact_match": int(em_ok),
                "relaxed_match": int(relaxed_ok),
                "table_raw_tokens_cl100k": tbl_cl["origin_tokens"],
                "table_comp_tokens_cl100k": tbl_cl["compressed_tokens"],
                "table_cut_cl100k_pct": round(tbl_cl["token_reduction_rate"], 2),
                "table_cut_o200k_pct": round(tbl_o2["token_reduction_rate"], 2),
                "total_prompt_cut_cl100k_pct": round(tot_cl["token_reduction_rate"], 2),
                "comp_overhead_ms": round(ovh_s * 1000.0, 2),
                "llm_latency_sec": round(llm_sec, 3),
                "e2e_latency_sec": round(ovh_s + llm_sec, 3),
            }
            records.append(rec)
            with detail_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                w.writeheader()
                w.writerows(records)

            if idx % 10 == 0 or idx == len(tasks) or idx == 1:
                em_so_far = sum(int(r["exact_match"]) for r in records) / len(records) * 100.0
                cut_so_far = sum(float(r["table_cut_cl100k_pct"]) for r in records) / len(records)
                print(
                    f"  [{grp}] {idx:3d}/{len(tasks)} | {tid} | EM={'OK' if em_ok else 'FAIL'} | "
                    f"running EM={em_so_far:.1f}% | TableCut=-{cut_so_far:.1f}% | {ovh_s+llm_sec:.2f}s",
                    flush=True,
                )

        if grp.startswith("llmlingua2_"):
            try:
                from prompt_prism.llmlingua_baseline import release_llmlingua2_compressor

                release_llmlingua2_compressor()
            except Exception:
                pass

    # Rebuild merged grand summary across all completed detail CSVs
    canonical = ["raw", "json_minify", "toon", "llmlingua2_r085", "llmlingua2_r055", "promptprism"]
    found = {p.stem.replace("wtq_details_", "", 1): p for p in out_dir.glob("wtq_details_*.csv")}
    ordered = [g for g in canonical if g in found] + [g for g in sorted(found) if g not in canonical]

    summary_rows = []
    for grp in ordered:
        with found[grp].open("r", encoding="utf-8", newline="") as f:
            recs = list(csv.DictReader(f))
        if not recs:
            continue
        n = len(recs)
        summary_rows.append({
            "group": grp,
            "n_tasks": n,
            "exact_match_pct": round(sum(int(r["exact_match"]) for r in recs) / n * 100.0, 2),
            "relaxed_match_pct": round(sum(int(r["relaxed_match"]) for r in recs) / n * 100.0, 2),
            "table_cut_cl100k_pct": round(sum(float(r["table_cut_cl100k_pct"]) for r in recs) / n, 2),
            "table_cut_o200k_pct": round(sum(float(r["table_cut_o200k_pct"]) for r in recs) / n, 2),
            "total_prompt_cut_cl100k_pct": round(sum(float(r["total_prompt_cut_cl100k_pct"]) for r in recs) / n, 2),
            "avg_comp_overhead_ms": round(sum(float(r["comp_overhead_ms"]) for r in recs) / n, 2),
            "avg_e2e_latency_sec": round(sum(float(r["e2e_latency_sec"]) for r in recs) / n, 3),
        })

    sum_csv = out_dir / "wtq_summary.csv"
    with sum_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    lines = [
        "=" * 112,
        f"WTQ Structured Table QA Summary (model={args.model} | split=pristine-unseen-tables)",
        "=" * 112,
        f"{'Group':<18} | {'N':>4} | {'ExactMatch':>10} | {'Relaxed':>8} | {'TableCut':>9} | {'PromptCut':>9} | {'Comp ms':>8} | {'E2E s':>6}",
        "-" * 112,
    ]
    for s in summary_rows:
        lines.append(
            f"{s['group']:<18} | {s['n_tasks']:>4} | {s['exact_match_pct']:>9.1f}% | {s['relaxed_match_pct']:>7.1f}% | "
            f"-{s['table_cut_cl100k_pct']:>7.1f}% | -{s['total_prompt_cut_cl100k_pct']:>7.1f}% | "
            f"{s['avg_comp_overhead_ms']:>8.1f} | {s['avg_e2e_latency_sec']:>6.2f}"
        )
    lines.append("=" * 112)
    report = "\n".join(lines)
    print("\n" + report)
    (out_dir / "wtq_report.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\n[+] Saved WTQ summary: {sum_csv}")


if __name__ == "__main__":
    main()
