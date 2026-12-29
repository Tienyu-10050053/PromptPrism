"""BFCL v3 Multi-Tool Schema Compression End-to-End Benchmark
(benchmarks/bfcl/run_bfcl_schema_benchmark.py)

Evaluates real-token compression (`tiktoken:cl100k_base` & `o200k_base`) and strict
end-to-end function-calling accuracy on UC Berkeley BFCL v3 multi-tool benchmarks
(`BFCL_v3_multiple`, `BFCL_v3_parallel_multiple`, `BFCL_v3_live_multiple`).

Compares strategies (plus optional Python-repr non-standard schema groups & domain SOTA):
  1. raw             — Verbose JSON tool schemas (uncompressed baseline)
  2. json_minify     — json.dumps(separators=(",", ":")) only
  3. tscg            — Official TSCG v1.4.3 (@tscg/core deterministic tool-schema compiler)
  4. toon            — Official TOON (toon-format structured serialization)
  5. llmlingua2_r085 — LLMLingua-2 rate=0.85 (GPU)
  6. llmlingua2_r055 — LLMLingua-2 rate=0.55 (GPU)
  7. promptprism     — PromptPrism calibrated_60_40 (Pure CPU, 0 MB VRAM -> TypeScript DSL)
  8. rule_only_pyrepr / promptprism_pyrepr — Same BFCL schemas in Python repr() format

Quick local compression-only dry run (no Ollama / GPU required):
    python benchmarks/bfcl/run_bfcl_schema_benchmark.py --dry-run-compression --tasks 200

1-task end-to-end smoke test on RTX 4000:
    python benchmarks/bfcl/run_bfcl_schema_benchmark.py --groups raw promptprism --tasks 1 --model qwen27b-iq4:latest

Full 200-task multi-tool evaluation (supports auto-resume):
    python benchmarks/bfcl/run_bfcl_schema_benchmark.py --groups raw json_minify llmlingua2_r085 llmlingua2_r055 promptprism --categories multiple --tasks 200 --model qwen27b-iq4:latest
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=UserWarning, module="jieba")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prompt_prism import PromptPrism  # noqa: E402
from prompt_prism.token_counter import compute_token_stats, count_tokens  # noqa: E402

BFCL_CACHE_DIR = PROJECT_ROOT / "benchmarks" / "onnx_tagger" / "data" / "bfcl"
BFCL_CACHE_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================================
# 1. BFCL v3 Dataset & Official Possible-Answer Downloader
# =====================================================================
def _download_bfcl_file(repo_filename: str, local_path: Path) -> Path:
    if local_path.exists() and local_path.stat().st_size > 500:
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            filename=repo_filename,
            repo_type="dataset",
        )
        shutil.copyfile(cached, local_path)
        return local_path
    except Exception:
        pass

    url = f"https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/{repo_filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        local_path.write_bytes(resp.read())
    return local_path


def _read_jsonl_or_json(path: Path) -> List[Dict[str, Any]]:
    txt = path.read_text(encoding="utf-8").strip()
    if txt.startswith("["):
        return json.loads(txt)
    return [json.loads(line) for line in txt.splitlines() if line.strip()]


def load_bfcl_tasks(categories: List[str], max_tasks: int) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for cat in categories:
        q_file = _download_bfcl_file(f"BFCL_v3_{cat}.json", BFCL_CACHE_DIR / f"BFCL_v3_{cat}.json")
        a_file = _download_bfcl_file(
            f"possible_answer/BFCL_v3_{cat}.json",
            BFCL_CACHE_DIR / "possible_answer" / f"BFCL_v3_{cat}.json",
        )
        q_rows = _read_jsonl_or_json(q_file)
        a_rows = _read_jsonl_or_json(a_file)
        ans_by_id = {str(r["id"]): r.get("ground_truth", []) for r in a_rows}

        for row in q_rows:
            tid = str(row["id"])
            if tid not in ans_by_id:
                continue
            # Extract user prompt text
            q_field = row.get("question", [])
            user_text = ""
            if isinstance(q_field, list) and q_field:
                first_turn = q_field[0]
                if isinstance(first_turn, list):
                    user_text = "\n".join(
                        str(m.get("content", "")) for m in first_turn if isinstance(m, dict) and m.get("content")
                    )
                elif isinstance(first_turn, dict):
                    user_text = str(first_turn.get("content", ""))
                else:
                    user_text = str(first_turn)
            else:
                user_text = str(q_field)

            funcs = row.get("function", [])
            if isinstance(funcs, dict):
                funcs = [funcs]
            if not funcs or not user_text.strip():
                continue

            tasks.append({
                "id": tid,
                "category": cat,
                "user_prompt": user_text.strip(),
                "functions": funcs,
                "ground_truth": ans_by_id[tid],
            })
            if len(tasks) >= max_tasks:
                return tasks
    return tasks


# =====================================================================
# 2. Prompt Construction & Compression per Strategy
# =====================================================================
SYSTEM_INSTRUCTIONS = (
    "You are a precise function-calling assistant. Given the available tool definitions below "
    "and the user request, select the exact required tool(s) and arguments.\n"
    "Output ONLY a valid JSON array of tool calls with no extra markdown or commentary, in the exact format:\n"
    '[{"name": "<function_name>", "arguments": {"<arg1>": <val1>, ...}}]\n'
    "Respond directly without internal reasoning. /no_think\n\n"
    "Available Tools:\n"
)


def build_raw_schema_block(functions: List[Dict[str, Any]], pyrepr: bool = False) -> str:
    if pyrepr:
        return "\n".join(repr(fn) for fn in functions)
    return "\n\n".join(json.dumps(fn, indent=2, ensure_ascii=False) for fn in functions)


def precompile_tscg_batch(
    tasks: List[Dict[str, Any]], tscg_dir: Path
) -> Dict[str, Tuple[str, float]]:
    """Batch-compile all BFCL tool schemas with official @tscg/core in a single Node/tsx process.

    Returns {task_id: (compressed_schema_str, elapsed_sec)} with true per-task timing
    (excluding Node process startup overhead).
    """
    if not (tscg_dir / "packages" / "core" / "src" / "index.ts").exists():
        raise FileNotFoundError(
            f"Official TSCG repo not found at {tscg_dir}. "
            f"Clone https://github.com/SKZL-AI/tscg.git or pass --tscg-dir <path>."
        )

    payload = []
    for t in tasks:
        openai_tools = [
            {"type": "function", "function": fn} if "function" not in fn else fn
            for fn in t["functions"]
        ]
        payload.append({"id": t["id"], "tools": openai_tools})

    js_runner = r"""
import fs from "node:fs";
import { performance } from "node:perf_hooks";
import { compress } from "./packages/core/src/index.ts";

const input = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {};
for (const item of input) {
  const t0 = performance.now();
  const res = compress(item.tools);
  const dtMs = performance.now() - t0;
  out[item.id] = { compressed: res.compressed, elapsed_ms: dtMs };
}
process.stdout.write(JSON.stringify(out));
"""
    tsx_bin = tscg_dir / "node_modules" / ".bin" / ("tsx.cmd" if os.name == "nt" else "tsx")
    cmd = [str(tsx_bin), "-e", js_runner] if tsx_bin.exists() else ["npx", "tsx", "-e", js_runner]
    proc = subprocess.run(
        cmd,
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        capture_output=True,
        cwd=str(tscg_dir),
        check=True,
    )
    parsed = json.loads(proc.stdout)
    return {
        tid: (str(val["compressed"]), float(val["elapsed_ms"]) / 1000.0)
        for tid, val in parsed.items()
    }


def compress_system_prompt(
    group: str,
    functions: List[Dict[str, Any]],
    prism_onnx: PromptPrism,
    prism_rule: PromptPrism,
    llmlingua_device: str,
    task_id: str = "",
    tscg_cache: Optional[Dict[str, Tuple[str, float]]] = None,
) -> Tuple[str, str, float]:
    """Return (raw_system_prompt, compressed_system_prompt, comp_overhead_sec)."""
    is_pyrepr = group.endswith("_pyrepr")
    raw_schemas = build_raw_schema_block(functions, pyrepr=is_pyrepr)
    raw_sys = SYSTEM_INSTRUCTIONS + raw_schemas

    t0 = time.perf_counter()
    if group == "raw":
        return raw_sys, raw_sys, 0.0

    if group == "json_minify":
        minified = "\n".join(json.dumps(fn, separators=(",", ":"), ensure_ascii=False) for fn in functions)
        return raw_sys, SYSTEM_INSTRUCTIONS + minified, time.perf_counter() - t0

    if group == "tscg":
        if tscg_cache is None or task_id not in tscg_cache:
            raise RuntimeError(f"TSCG cache missing for task_id={task_id}")
        comp_sch, ovh_s = tscg_cache[task_id]
        return raw_sys, SYSTEM_INSTRUCTIONS + comp_sch, ovh_s

    if group == "toon":
        import toon_format

        dumps_fn = getattr(toon_format, "dumps", None) or getattr(toon_format, "encode")
        comp_sch = dumps_fn({"tools": functions})
        return raw_sys, SYSTEM_INSTRUCTIONS + comp_sch, time.perf_counter() - t0

    if group == "promptprism" or group == "promptprism_pyrepr":
        comp_schemas = prism_onnx.compress(raw_schemas)
        return raw_sys, SYSTEM_INSTRUCTIONS + comp_schemas, time.perf_counter() - t0

    if group == "rule_only_pyrepr":
        comp_schemas = prism_rule.compress(raw_schemas)
        return raw_sys, SYSTEM_INSTRUCTIONS + comp_schemas, time.perf_counter() - t0

    if group.startswith("llmlingua2_r"):
        from prompt_prism.llmlingua_baseline import compress_text_llmlingua2

        rate_digits = group.split("llmlingua2_r", 1)[1]
        rate = float(f"0.{rate_digits[1:]}") if rate_digits.startswith("0") else float(rate_digits)
        res = compress_text_llmlingua2(raw_schemas, rate=rate, device=llmlingua_device)
        return raw_sys, SYSTEM_INSTRUCTIONS + res["compressed_prompt"], time.perf_counter() - t0

    raise ValueError(f"Unknown group: {group}")


# =====================================================================
# 3. Strict Official BFCL Possible-Answer AST/Argument Scorer
# =====================================================================
def _extract_json_calls(text: str) -> List[Dict[str, Any]]:
    """Parse model output into normalized list of {'name': str, 'arguments': dict}."""
    cleaned = text.strip()
    # Strip thinking tags if present (e.g., Qwen3 <think>...</think>)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    # Strip markdown code fences if present
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if m:
        cleaned = m.group(1).strip()

    parsed = None
    for candidate in (cleaned,):
        try:
            parsed = json.loads(candidate)
            break
        except Exception:
            # Try scanning first [...] or {...}
            start = cleaned.find("[")
            end = cleaned.rfind("]")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start : end + 1])
                    break
                except Exception:
                    pass
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start : end + 1])
                    break
                except Exception:
                    pass

    if parsed is None:
        return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []

    out = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if "name" in item:
            args = item.get("arguments", item.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            out.append({"name": str(item["name"]), "arguments": args if isinstance(args, dict) else {}})
        elif len(item) == 1:
            # Also accept BFCL shorthand {"func_name": {...}}
            k, v = next(iter(item.items()))
            if isinstance(v, dict):
                out.append({"name": str(k), "arguments": v})
    return out


def _val_matches(pred_val: Any, acceptable_list: List[Any]) -> bool:
    for acc in acceptable_list:
        if pred_val == acc:
            return True
        # Numeric int/float tolerance (e.g., 5 == 5.0)
        if isinstance(pred_val, (int, float)) and isinstance(acc, (int, float)):
            if not isinstance(pred_val, bool) and not isinstance(acc, bool):
                if abs(float(pred_val) - float(acc)) <= 1e-6:
                    return True
        # Normalized string comparison (whitespace / case-insensitive for non-ID prose)
        if isinstance(pred_val, str) and isinstance(acc, str):
            if pred_val.strip().lower() == acc.strip().lower():
                return True
        # List comparison (element-wise)
        if isinstance(pred_val, list) and isinstance(acc, list) and len(pred_val) == len(acc):
            if all(_val_matches(pv, [av]) for pv, av in zip(pred_val, acc)):
                return True
        # Dict comparison
        if isinstance(pred_val, dict) and isinstance(acc, dict) and set(pred_val.keys()) == set(acc.keys()):
            if all(_val_matches(pred_val[k], [acc[k]]) for k in acc):
                return True
    return False


def _single_call_matches_gt(pred_call: Dict[str, Any], gt_entry: Dict[str, Dict[str, List[Any]]]) -> Tuple[bool, bool]:
    """Return (func_name_match, strict_ast_match) against one BFCL ground-truth entry."""
    gt_name, gt_params = next(iter(gt_entry.items()))
    # BFCL occasionally uses dot vs underscore in function names (e.g., math.sqrt vs math_sqrt)
    p_name = pred_call["name"].strip()
    name_ok = (p_name == gt_name) or (p_name.replace(".", "_") == gt_name.replace(".", "_"))
    if not name_ok:
        return False, False

    pred_args = pred_call.get("arguments", {})
    # Every predicted key must exist in gt_params
    for pk in pred_args:
        if pk not in gt_params:
            return True, False

    # Every gt parameter must either match one acceptable value OR allow optional empty ""
    for gk, acceptable in gt_params.items():
        if not isinstance(acceptable, list):
            acceptable = [acceptable]
        if gk not in pred_args or pred_args[gk] is None:
            if "" in acceptable or None in acceptable:
                continue
            return True, False
        if not _val_matches(pred_args[gk], acceptable):
            return True, False

    return True, True


def score_bfcl_prediction(pred_calls: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]]) -> Tuple[bool, bool, bool]:
    """Return (valid_json, func_name_ok, strict_ast_ok)."""
    if not pred_calls:
        return False, False, False

    # Match each ground truth entry greedily (handles both single & parallel multi-calls)
    used = set()
    name_hits = 0
    strict_hits = 0
    for gt_entry in ground_truth:
        best_idx = None
        best_strict = False
        best_name = False
        for idx, pc in enumerate(pred_calls):
            if idx in used:
                continue
            n_ok, s_ok = _single_call_matches_gt(pc, gt_entry)
            if s_ok:
                best_idx = idx
                best_strict = True
                best_name = True
                break
            if n_ok and not best_name:
                best_idx = idx
                best_name = True
        if best_idx is not None:
            used.add(best_idx)
            name_hits += int(best_name)
            strict_hits += int(best_strict)

    all_names = name_hits == len(ground_truth) and len(pred_calls) == len(ground_truth)
    all_strict = strict_hits == len(ground_truth) and len(pred_calls) == len(ground_truth)
    return True, all_names, all_strict


# =====================================================================
# 4. Ollama Native API Caller (with think=False for Qwen3 / Qwen3.5+)
# =====================================================================
def _ollama_root_url(base_url: str) -> str:
    u = base_url.rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u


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


def call_ollama_chat(base_url: str, model: str, system_prompt: str, user_prompt: str, timeout: int = 180) -> Tuple[str, float]:
    import requests

    url = f"{_ollama_root_url(base_url)}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 512},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    t0 = time.perf_counter()
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    elapsed = time.perf_counter() - t0
    msg = data.get("message", {})
    content = str(msg.get("content", "") or "")
    return content, elapsed


# =====================================================================
# 5. Main Runner
# =====================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="BFCL v3 Multi-Tool Schema Compression Benchmark")
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["raw", "json_minify", "tscg", "llmlingua2_r085", "llmlingua2_r055", "promptprism"],
        help="Groups to run (raw, json_minify, tscg, toon, llmlingua2_r085, llmlingua2_r055, promptprism, rule_only_pyrepr, promptprism_pyrepr)",
    )
    parser.add_argument("--categories", nargs="+", default=["multiple"], help="BFCL v3 categories (multiple, parallel_multiple, live_multiple)")
    parser.add_argument("--tasks", type=int, default=200, help="Max total tasks")
    parser.add_argument("--model", type=str, default="qwen27b-iq4:latest", help="Ollama model name")
    parser.add_argument("--base-url", type=str, default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    parser.add_argument("--llmlingua-device", type=str, default="cuda")
    parser.add_argument(
        "--tscg-dir",
        type=str,
        default=os.getenv("TSCG_DIR", str(Path.home() / "runLLM" / "baselines" / "tscg")),
        help="Path to official SKZL-AI/tscg checkout for --groups tscg",
    )
    parser.add_argument("--dry-run-compression", action="store_true", help="Only measure real token compression without calling Ollama")
    args = parser.parse_args()

    print(f"[*] Loading BFCL v3 categories={args.categories} (max_tasks={args.tasks})...")
    tasks = load_bfcl_tasks(args.categories, args.tasks)
    print(f"[+] Loaded {len(tasks)} BFCL multi-tool tasks.")

    tscg_cache: Optional[Dict[str, Tuple[str, float]]] = None
    if "tscg" in args.groups:
        print(f"[*] Pre-compiling {len(tasks)} tasks via official @tscg/core ({args.tscg_dir})...")
        tscg_cache = precompile_tscg_batch(tasks, Path(args.tscg_dir))
        print(f"[+] TSCG batch compilation finished ({len(tscg_cache)} tasks).")

    prism_onnx = PromptPrism(profile="calibrated_60_40", use_neural=True)
    prism_rule = PromptPrism(profile="calibrated_60_40", use_neural=False)

    if args.dry_run_compression:
        print("\n=== BFCL Dry-Run Compression Audit (Real BPE Tokens, No LLM Calls) ===")
        print(f"{'Group':<20} | {'Avg Raw Tok':>11} | {'Avg Comp Tok':>12} | {'cl100k Cut':>10} | {'o200k Cut':>10} | {'Avg ms':>8}")
        print("-" * 86)
        for grp in args.groups:
            if grp.startswith("llmlingua2_"):
                continue
            raw_t_list, comp_t_list, cl_cuts, o2_cuts, ovhs = [], [], [], [], []
            for t in tasks:
                raw_sys, comp_sys, ovh = compress_system_prompt(
                    grp, t["functions"], prism_onnx, prism_rule, args.llmlingua_device,
                    task_id=t["id"], tscg_cache=tscg_cache,
                )
                # Measure schema-only real token savings AND full system-prompt savings
                raw_sch = build_raw_schema_block(t["functions"], pyrepr=grp.endswith("_pyrepr"))
                comp_sch = comp_sys[len(SYSTEM_INSTRUCTIONS):]
                st_cl = compute_token_stats(raw_sch, comp_sch, tokenizer="cl100k_base")
                st_o2 = compute_token_stats(raw_sch, comp_sch, tokenizer="o200k_base")
                raw_t_list.append(st_cl["origin_tokens"])
                comp_t_list.append(st_cl["compressed_tokens"])
                cl_cuts.append(st_cl["token_reduction_rate"])
                o2_cuts.append(st_o2["token_reduction_rate"])
                ovhs.append(ovh * 1000.0)
            print(
                f"{grp:<20} | {sum(raw_t_list)/len(raw_t_list):>11.1f} | {sum(comp_t_list)/len(comp_t_list):>12.1f} | "
                f"{sum(cl_cuts)/len(cl_cuts):>9.2f}% | {sum(o2_cuts)/len(o2_cuts):>9.2f}% | {sum(ovhs)/len(ovhs):>8.1f}"
            )
        return

    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    out_dir = PROJECT_ROOT / "results" / f"bfcl_{safe_model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    warmup_ollama(args.base_url, args.model)

    summary_rows = []
    for grp in args.groups:
        detail_csv = out_dir / f"bfcl_details_{grp}.csv"
        done_ids = set()
        records: List[Dict[str, Any]] = []
        if detail_csv.exists():
            with detail_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    done_ids.add(row["task_id"])
                    records.append(row)
            print(f"[*] Resuming group '{grp}': {len(done_ids)}/{len(tasks)} already completed.")

        print(f"\n================ Running BFCL Group: {grp} ({len(tasks)} tasks) ================")
        for idx, t in enumerate(tasks, 1):
            tid = t["id"]
            if tid in done_ids:
                continue
            raw_sys, comp_sys, ovh_s = compress_system_prompt(
                grp, t["functions"], prism_onnx, prism_rule, args.llmlingua_device,
                task_id=tid, tscg_cache=tscg_cache,
            )
            raw_sch = build_raw_schema_block(t["functions"], pyrepr=grp.endswith("_pyrepr"))
            comp_sch = comp_sys[len(SYSTEM_INSTRUCTIONS):]

            sch_cl = compute_token_stats(raw_sch, comp_sch, tokenizer="cl100k_base")
            sch_o2 = compute_token_stats(raw_sch, comp_sch, tokenizer="o200k_base")
            tot_cl = compute_token_stats(raw_sys + "\n" + t["user_prompt"], comp_sys + "\n" + t["user_prompt"], tokenizer="cl100k_base")

            try:
                out_text, llm_sec = call_ollama_chat(args.base_url, args.model, comp_sys, t["user_prompt"])
                preds = _extract_json_calls(out_text)
                valid_json, name_ok, strict_ok = score_bfcl_prediction(preds, t["ground_truth"])
            except Exception as exc:
                print(f"  [!] [{grp}] {tid} ERROR: {exc}", flush=True)
                out_text, llm_sec = f"ERROR: {exc}", 0.0
                valid_json, name_ok, strict_ok = False, False, False

            rec = {
                "group": grp,
                "category": t["category"],
                "task_id": tid,
                "num_tools": len(t["functions"]),
                "valid_json": int(valid_json),
                "func_name_ok": int(name_ok),
                "strict_ast_ok": int(strict_ok),
                "schema_raw_tokens_cl100k": sch_cl["origin_tokens"],
                "schema_comp_tokens_cl100k": sch_cl["compressed_tokens"],
                "schema_cut_cl100k_pct": round(sch_cl["token_reduction_rate"], 2),
                "schema_cut_o200k_pct": round(sch_o2["token_reduction_rate"], 2),
                "total_prompt_cut_cl100k_pct": round(tot_cl["token_reduction_rate"], 2),
                "comp_overhead_ms": round(ovh_s * 1000.0, 2),
                "llm_latency_sec": round(llm_sec, 3),
                "e2e_latency_sec": round(ovh_s + llm_sec, 3),
            }
            records.append(rec)
            # Incremental checkpoint save
            with detail_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rec.keys()))
                w.writeheader()
                w.writerows(records)

            if idx % 5 == 0 or idx == len(tasks) or idx == 1:
                acc_so_far = sum(int(r["strict_ast_ok"]) for r in records) / len(records) * 100.0
                cut_so_far = sum(float(r["schema_cut_cl100k_pct"]) for r in records) / len(records)
                print(
                    f"  [{grp}] {idx:3d}/{len(tasks)} | {tid} | strict={'OK' if strict_ok else 'FAIL'} | "
                    f"running StrictAcc={acc_so_far:.1f}% | SchemaCut=-{cut_so_far:.1f}% | {ovh_s+llm_sec:.2f}s",
                    flush=True,
                )

        # Release LLMLingua-2 VRAM if used
        if grp.startswith("llmlingua2_"):
            try:
                from prompt_prism.llmlingua_baseline import release_llmlingua2_compressor

                release_llmlingua2_compressor()
            except Exception:
                pass

    # Rebuild grand summary across ALL completed bfcl_details_*.csv in out_dir (never clobber prior groups)
    canonical_order = [
        "raw", "json_minify", "tscg", "toon", "llmlingua2_r085", "llmlingua2_r055",
        "promptprism", "rule_only_pyrepr", "promptprism_pyrepr",
    ]
    found_files = {p.stem.replace("bfcl_details_", "", 1): p for p in out_dir.glob("bfcl_details_*.csv")}
    ordered_groups = [g for g in canonical_order if g in found_files] + [
        g for g in sorted(found_files) if g not in canonical_order
    ]

    summary_rows = []
    for grp in ordered_groups:
        with found_files[grp].open("r", encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f))
        if not records:
            continue
        n = len(records)
        summary_rows.append({
            "group": grp,
            "n_tasks": n,
            "valid_json_pct": round(sum(int(r["valid_json"]) for r in records) / n * 100.0, 2),
            "func_name_acc_pct": round(sum(int(r["func_name_ok"]) for r in records) / n * 100.0, 2),
            "strict_ast_acc_pct": round(sum(int(r["strict_ast_ok"]) for r in records) / n * 100.0, 2),
            "schema_cut_cl100k_pct": round(sum(float(r["schema_cut_cl100k_pct"]) for r in records) / n, 2),
            "schema_cut_o200k_pct": round(sum(float(r["schema_cut_o200k_pct"]) for r in records) / n, 2),
            "total_prompt_cut_cl100k_pct": round(sum(float(r["total_prompt_cut_cl100k_pct"]) for r in records) / n, 2),
            "avg_comp_overhead_ms": round(sum(float(r["avg_comp_overhead_ms" if "avg_comp_overhead_ms" in r else "comp_overhead_ms"]) for r in records) / n, 2),
            "avg_e2e_latency_sec": round(sum(float(r["e2e_latency_sec"]) for r in records) / n, 3),
        })

    sum_csv = out_dir / "bfcl_summary.csv"
    with sum_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    lines = [
        "=" * 110,
        f"BFCL v3 Multi-Tool End-to-End Summary (model={args.model} | categories={args.categories})",
        "=" * 110,
        f"{'Group':<18} | {'N':>4} | {'ValidJSON':>9} | {'FuncName':>8} | {'StrictAST':>9} | {'SchemaCut':>9} | {'PromptCut':>9} | {'Comp ms':>8} | {'E2E s':>6}",
        "-" * 110,
    ]
    for s in summary_rows:
        lines.append(
            f"{s['group']:<18} | {s['n_tasks']:>4} | {s['valid_json_pct']:>8.1f}% | {s['func_name_acc_pct']:>7.1f}% | "
            f"{s['strict_ast_acc_pct']:>8.1f}% | -{s['schema_cut_cl100k_pct']:>7.1f}% | -{s['total_prompt_cut_cl100k_pct']:>7.1f}% | "
            f"{s['avg_comp_overhead_ms']:>8.1f} | {s['avg_e2e_latency_sec']:>6.2f}"
        )
    lines.append("=" * 110)
    report = "\n".join(lines)
    print("\n" + report)
    (out_dir / "bfcl_report.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\n[+] Saved BFCL summary: {sum_csv}")


if __name__ == "__main__":
    main()
