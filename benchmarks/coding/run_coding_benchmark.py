"""LongBench-LCC Python Code Completion Compression Benchmark
(benchmarks/coding/run_coding_benchmark.py)

Evaluates real-token compression (`tiktoken:cl100k_base` & `o200k_base`) and end-to-end
code completion quality (official LongBench Edit Similarity + Exact Match) on the
official `THUDM/LongBench` LCC (Long Code Completion, Python) dataset.

Compares 4 core pillars:
  1. raw             — Full unmodified Python repository context
  2. llmlingua2_r085 — Microsoft LLMLingua-2 rate=0.85 (universal extractive SOTA, GPU)
  3. longcodezip     — Official YerbaPage/LongCodeZip (code-domain SOTA, 2-stage GPU-0 safe)
  4. promptprism     — PromptPrism calibrated_60_40 (Pure CPU, 0 MB VRAM, 100% code syntax guard)

Two-Stage GPU-0 Safety for LongCodeZip:
  When `longcodezip` is in `--groups`, this script automatically stops Ollama to free GPU 0,
  spawns `longcodezip_worker.py` inside the isolated `longcodezip` Conda env on GPU 0 to
  pre-compress all tasks to a JSONL cache, exits the worker to release 100% VRAM, and then
  resumes Ollama evaluation in the `PromptPrism` environment.

Quick local compression-only dry run (no Ollama / GPU required):
    python benchmarks/coding/run_coding_benchmark.py --dry-run-compression --tasks 150 --groups raw promptprism

Full 150-task 4-group end-to-end benchmark on RTX 4000:
    python benchmarks/coding/run_coding_benchmark.py --groups raw llmlingua2_r085 longcodezip promptprism --tasks 150 --model qwen27b-iq4:latest
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import re
import subprocess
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

CODING_DATA_DIR = PROJECT_ROOT / "benchmarks" / "coding" / "data"
CODING_DATA_DIR.mkdir(parents=True, exist_ok=True)
LONGBENCH_ZIP_URL = "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip"


# =====================================================================
# 1. Official THUDM/LongBench LCC (Python) Downloader & Loader
# =====================================================================
def ensure_lcc_python_jsonl(cache_jsonl: Path) -> Path:
    if cache_jsonl.exists() and cache_jsonl.stat().st_size > 10_000:
        return cache_jsonl

    zip_path = CODING_DATA_DIR / "longbench_data.zip"
    if not (zip_path.exists() and zip_path.stat().st_size > 1_000_000):
        print("[*] Downloading official THUDM/LongBench data.zip ...", flush=True)
        try:
            from huggingface_hub import hf_hub_download

            cached = hf_hub_download(
                repo_id="THUDM/LongBench",
                filename="data.zip",
                repo_type="dataset",
            )
            import shutil

            shutil.copyfile(cached, zip_path)
        except Exception:
            req = urllib.request.Request(
                LONGBENCH_ZIP_URL,
                headers={"User-Agent": "Mozilla/5.0 (PromptPrism Benchmark)"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp, zip_path.open("wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)

    print("[*] Extracting Python tasks from LongBench data/lcc.jsonl ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        lcc_member = next(n for n in z.namelist() if n.endswith("lcc.jsonl"))
        lines = z.read(lcc_member).decode("utf-8").splitlines()

    py_rows = []
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        obj = json.loads(line)
        lang = str(obj.get("language", "")).strip().lower()
        if lang != "python":
            continue
        ctx = str(obj.get("context", "") or "")
        answers = obj.get("answers", [])
        if not ctx.strip() or not answers:
            continue
        # Extract last ~8 non-empty lines as the immediate completion query tail
        ctx_lines = ctx.splitlines()
        query_tail = "\n".join(ctx_lines[-8:]) if len(ctx_lines) > 8 else ctx
        py_rows.append({
            "id": str(obj.get("_id", f"lcc_py_{idx}")),
            "context": ctx,
            "query": query_tail,
            "answers": [str(a) for a in answers],
            "language": "python",
        })

    with cache_jsonl.open("w", encoding="utf-8") as fout:
        for r in py_rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[+] Cached {len(py_rows)} official LongBench LCC Python tasks at {cache_jsonl}.", flush=True)
    return cache_jsonl


def load_lcc_python_tasks(
    max_tasks: int = 150,
    min_tokens: int = 300,
    max_tokens: int = 4500,
) -> List[Dict[str, Any]]:
    cache_jsonl = ensure_lcc_python_jsonl(CODING_DATA_DIR / "lcc_python.jsonl")
    tasks: List[Dict[str, Any]] = []
    with cache_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            toks, _ = count_tokens(row["context"], tokenizer="cl100k_base")
            if min_tokens <= toks <= max_tokens:
                row["raw_tokens_cl100k"] = toks
                tasks.append(row)
                if len(tasks) >= max_tasks:
                    break
    return tasks


# =====================================================================
# 2. Official LongBench Code Similarity Scorer
# =====================================================================
CODING_SYSTEM_PROMPT = (
    "You are an expert Python code completion engine. Given the preceding Python code context, "
    "predict ONLY the exact next single line of code.\n"
    "Output ONLY raw Python code for the next line with NO markdown fences, NO comments, and NO explanations.\n"
    "Respond directly without internal reasoning. /no_think"
)


def _extract_first_code_line(raw_output: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output or "", flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:python)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"```\s*$", "", cleaned).strip()
    for line in cleaned.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("//") or s.startswith("```"):
            continue
        return s
    return ""


def score_code_completion(raw_output: str, gold_answers: List[str]) -> Tuple[str, float, bool]:
    """Official LongBench `code_sim_score` (Edit Similarity in [0, 100]) + Exact Match."""
    pred_line = _extract_first_code_line(raw_output)
    if not pred_line:
        return "", 0.0, False

    best_sim = 0.0
    exact = False
    for gt in gold_answers:
        gt_line = ""
        for ln in str(gt).splitlines():
            if ln.strip():
                gt_line = ln.strip()
                break
        if not gt_line:
            continue
        sim = difflib.SequenceMatcher(None, pred_line, gt_line).ratio() * 100.0
        if sim > best_sim:
            best_sim = sim
        if pred_line == gt_line:
            exact = True
    return pred_line, round(best_sim, 2), exact


# =====================================================================
# 3. Stage-1 Two-Stage GPU-0 Safe LongCodeZip Orchestrator
# =====================================================================
def _stop_ollama_model(model: str) -> None:
    try:
        subprocess.run(["ollama", "stop", model], capture_output=True, text=True, timeout=30)
        time.sleep(2.0)
    except Exception:
        pass


def ensure_longcodezip_cache(
    tasks: List[Dict[str, Any]],
    cache_jsonl: Path,
    model_to_stop: str,
    longcodezip_python: str,
    comp_model: str,
    rate: float,
) -> Dict[str, Tuple[str, float]]:
    """Run LongCodeZip in Stage 1 (isolated env, GPU 0 only) and return {task_id: (text, sec)}."""
    needed_ids = {str(t["id"]) for t in tasks}
    cached: Dict[str, Tuple[str, float]] = {}

    def _load_cache() -> None:
        cached.clear()
        if not cache_jsonl.exists():
            return
        with cache_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    cached[str(rec["task_id"])] = (
                        str(rec["compressed_context"]),
                        float(rec["comp_overhead_sec"]),
                    )
                except Exception:
                    pass

    _load_cache()
    if needed_ids.issubset(cached.keys()):
        print(f"[✓] Loaded all {len(needed_ids)} LongCodeZip compressed tasks from cache: {cache_jsonl}")
        return cached

    py_bin = Path(longcodezip_python).expanduser()
    if not py_bin.exists():
        raise FileNotFoundError(
            f"LongCodeZip Python binary not found at {py_bin}. "
            f"Pass --longcodezip-python <path/to/longcodezip/bin/python>."
        )

    tmp_in = cache_jsonl.parent / "_longcodezip_tasks_input.jsonl"
    with tmp_in.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"[*] Stage 1: Stopping Ollama ('{model_to_stop}') to free GPU 0 for LongCodeZip ...", flush=True)
    _stop_ollama_model(model_to_stop)

    worker_script = Path(__file__).resolve().parent / "longcodezip_worker.py"
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"

    cmd = [
        str(py_bin),
        str(worker_script),
        "--input-jsonl", str(tmp_in),
        "--output-jsonl", str(cache_jsonl),
        "--comp-model", comp_model,
        "--rate", str(rate),
    ]
    print(f"[*] Stage 1: Launching LongCodeZip worker on GPU 0 ({comp_model}, rate={rate})...", flush=True)
    subprocess.run(cmd, env=env, check=True)
    _load_cache()
    print(f"[✓] Stage 1 complete: {len(cached)}/{len(needed_ids)} tasks cached; GPU 0 VRAM released.", flush=True)
    return cached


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


def call_ollama_chat(base_url: str, model: str, code_context: str, timeout: int = 180) -> Tuple[str, float]:
    import requests

    url = f"{_ollama_root_url(base_url)}/api/chat"
    user_prompt = (
        "Complete the exact next single line of Python code for the file below:\n\n"
        f"{code_context}\n"
    )
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 64},
        "messages": [
            {"role": "system", "content": CODING_SYSTEM_PROMPT},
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
    parser = argparse.ArgumentParser(description="LongBench-LCC Python Code Completion Benchmark")
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["raw", "llmlingua2_r085", "longcodezip", "promptprism"],
        help="Groups to run (raw, llmlingua2_r085, llmlingua2_r055, longcodezip, promptprism)",
    )
    parser.add_argument("--tasks", type=int, default=150, help="Number of LongBench-LCC Python tasks")
    parser.add_argument("--model", type=str, default="qwen27b-iq4:latest", help="Ollama model name")
    parser.add_argument("--base-url", type=str, default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    parser.add_argument("--llmlingua-device", type=str, default="cuda")
    parser.add_argument(
        "--longcodezip-python",
        type=str,
        default=os.getenv(
            "LONGCODEZIP_PYTHON",
            str(Path.home() / "miniforge3" / "envs" / "longcodezip" / "bin" / "python"),
        ),
        help="Path to python executable inside the isolated `longcodezip` conda env",
    )
    parser.add_argument(
        "--longcodezip-model",
        type=str,
        default="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        help="HF Coder model for LongCodeZip compression",
    )
    parser.add_argument("--longcodezip-rate", type=float, default=0.5, help="Target ratio for LongCodeZip")
    parser.add_argument("--dry-run-compression", action="store_true", help="Only measure real token compression")
    args = parser.parse_args()

    print(f"[*] Loading LongBench-LCC Python tasks (target={args.tasks})...")
    tasks = load_lcc_python_tasks(max_tasks=args.tasks)
    print(f"[+] Loaded {len(tasks)} LongBench-LCC Python code-completion tasks.")

    prism = PromptPrism(profile="calibrated_60_40", use_neural=True)

    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    out_dir = PROJECT_ROOT / "results" / f"coding_{safe_model}"
    out_dir.mkdir(parents=True, exist_ok=True)

    lcz_cache: Dict[str, Tuple[str, float]] = {}
    if "longcodezip" in args.groups and not args.dry_run_compression:
        rate_tag = str(args.longcodezip_rate).replace(".", "")
        lcz_cache = ensure_longcodezip_cache(
            tasks=tasks,
            cache_jsonl=out_dir / f"longcodezip_cache_r{rate_tag}.jsonl",
            model_to_stop=args.model,
            longcodezip_python=args.longcodezip_python,
            comp_model=args.longcodezip_model,
            rate=args.longcodezip_rate,
        )

    if args.dry_run_compression:
        print("\n=== Coding (LongBench-LCC Python) Dry-Run Compression Audit ===")
        print(f"{'Group':<18} | {'Avg Raw Tok':>11} | {'Avg Comp Tok':>12} | {'cl100k Cut':>10} | {'o200k Cut':>10} | {'Avg ms':>8}")
        print("-" * 84)
        for grp in args.groups:
            if grp.startswith("llmlingua2_") or grp == "longcodezip":
                continue
            raw_t, comp_t, cl_c, o2_c, ovhs = [], [], [], [], []
            for t in tasks:
                raw_ctx = t["context"]
                t0 = time.perf_counter()
                comp_ctx = raw_ctx if grp == "raw" else prism.compress(raw_ctx)
                ovh = time.perf_counter() - t0 if grp != "raw" else 0.0
                st_cl = compute_token_stats(raw_ctx, comp_ctx, tokenizer="cl100k_base")
                st_o2 = compute_token_stats(raw_ctx, comp_ctx, tokenizer="o200k_base")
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

    warmup_ollama(args.base_url, args.model)

    for grp in args.groups:
        detail_csv = out_dir / f"coding_details_{grp}.csv"
        done_ids: set[str] = set()
        records: List[Dict[str, Any]] = []
        if detail_csv.exists():
            with detail_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    done_ids.add(row["task_id"])
                    records.append(row)
            print(f"[*] Resuming Coding group '{grp}': {len(done_ids)}/{len(tasks)} completed.")

        print(f"\n================ Running Coding Group: {grp} ({len(tasks)} tasks) ================")
        for idx, t in enumerate(tasks, 1):
            tid = str(t["id"])
            if tid in done_ids:
                continue

            raw_ctx = t["context"]
            t0 = time.perf_counter()
            if grp == "raw":
                comp_ctx, ovh_s = raw_ctx, 0.0
            elif grp == "promptprism":
                comp_ctx = prism.compress(raw_ctx)
                ovh_s = time.perf_counter() - t0
            elif grp == "longcodezip":
                comp_ctx, ovh_s = lcz_cache[tid]
            elif grp.startswith("llmlingua2_r"):
                from prompt_prism.llmlingua_baseline import compress_text_llmlingua2

                rate_digits = grp.split("llmlingua2_r", 1)[1]
                rate = float(f"0.{rate_digits[1:]}") if rate_digits.startswith("0") else float(rate_digits)
                res = compress_text_llmlingua2(raw_ctx, rate=rate, device=args.llmlingua_device)
                comp_ctx = res["compressed_prompt"]
                ovh_s = time.perf_counter() - t0
            else:
                raise ValueError(f"Unknown Coding group: {grp}")

            ctx_cl = compute_token_stats(raw_ctx, comp_ctx, tokenizer="cl100k_base")
            ctx_o2 = compute_token_stats(raw_ctx, comp_ctx, tokenizer="o200k_base")

            try:
                out_text, llm_sec = call_ollama_chat(args.base_url, args.model, comp_ctx)
                pred_line, edit_sim, em_ok = score_code_completion(out_text, t["answers"])
            except Exception as exc:
                print(f"  [!] [{grp}] {tid} ERROR: {exc}", flush=True)
                pred_line, llm_sec, edit_sim, em_ok = f"ERROR: {exc}", 0.0, 0.0, False

            rec = {
                "group": grp,
                "task_id": tid,
                "edit_sim_pct": edit_sim,
                "exact_match": int(em_ok),
                "code_raw_tokens_cl100k": ctx_cl["origin_tokens"],
                "code_comp_tokens_cl100k": ctx_cl["compressed_tokens"],
                "code_cut_cl100k_pct": round(ctx_cl["token_reduction_rate"], 2),
                "code_cut_o200k_pct": round(ctx_o2["token_reduction_rate"], 2),
                "comp_overhead_ms": round(ovh_s * 1000.0, 2),
                "llm_latency_sec": round(llm_sec, 3),
                "e2e_latency_sec": round(ovh_s + llm_sec, 3),
                "pred_line": pred_line[:200],
            }
            records.append(rec)
            with detail_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                w.writeheader()
                w.writerows(records)

            if idx % 10 == 0 or idx == len(tasks) or idx == 1:
                sim_so_far = sum(float(r["edit_sim_pct"]) for r in records) / len(records)
                cut_so_far = sum(float(r["code_cut_cl100k_pct"]) for r in records) / len(records)
                print(
                    f"  [{grp}] {idx:3d}/{len(tasks)} | {tid} | EditSim={edit_sim:.1f}% | "
                    f"running AvgSim={sim_so_far:.1f}% | CodeCut=-{cut_so_far:.1f}% | {ovh_s+llm_sec:.2f}s",
                    flush=True,
                )

        if grp.startswith("llmlingua2_"):
            try:
                from prompt_prism.llmlingua_baseline import release_llmlingua2_compressor

                release_llmlingua2_compressor()
            except Exception:
                pass

    # Rebuild merged grand summary
    canonical = ["raw", "llmlingua2_r085", "llmlingua2_r055", "longcodezip", "promptprism"]
    found = {p.stem.replace("coding_details_", "", 1): p for p in out_dir.glob("coding_details_*.csv")}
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
            "avg_edit_sim_pct": round(sum(float(r["edit_sim_pct"]) for r in recs) / n, 2),
            "exact_match_pct": round(sum(int(r["exact_match"]) for r in recs) / n * 100.0, 2),
            "code_cut_cl100k_pct": round(sum(float(r["code_cut_cl100k_pct"]) for r in recs) / n, 2),
            "code_cut_o200k_pct": round(sum(float(r["code_cut_o200k_pct"]) for r in recs) / n, 2),
            "avg_comp_overhead_ms": round(sum(float(r["comp_overhead_ms"]) for r in recs) / n, 2),
            "avg_e2e_latency_sec": round(sum(float(r["e2e_latency_sec"]) for r in recs) / n, 3),
        })

    sum_csv = out_dir / "coding_summary.csv"
    with sum_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    lines = [
        "=" * 106,
        f"Coding (LongBench-LCC Python) Summary (model={args.model})",
        "=" * 106,
        f"{'Group':<18} | {'N':>4} | {'EditSim':>8} | {'ExactMatch':>10} | {'CodeCut':>9} | {'Comp ms':>8} | {'E2E s':>6}",
        "-" * 106,
    ]
    for s in summary_rows:
        lines.append(
            f"{s['group']:<18} | {s['n_tasks']:>4} | {s['avg_edit_sim_pct']:>7.1f}% | {s['exact_match_pct']:>9.1f}% | "
            f"-{s['code_cut_cl100k_pct']:>7.1f}% | {s['avg_comp_overhead_ms']:>8.1f} | {s['avg_e2e_latency_sec']:>6.2f}"
        )
    lines.append("=" * 106)
    report = "\n".join(lines)
    print("\n" + report)
    (out_dir / "coding_report.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\n[+] Saved Coding summary: {sum_csv}")


if __name__ == "__main__":
    main()
