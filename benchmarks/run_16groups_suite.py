"""Unified 4-Domain × 4-Strategy (16-Group) Benchmark Orchestrator & Aggregator
(benchmarks/run_16groups_suite.py)

Orchestrates and aggregates the complete 16-group evaluation matrix on a target Ollama model:

  Domain 1 — Tool Calling (BFCL v3, 200 tasks):
      raw | llmlingua2_r085 | tscg (Domain SOTA) | promptprism
  Domain 2 — Table QA (Stanford WTQ unseen split, 300 tasks):
      raw | llmlingua2_r085 | toon (Domain SOTA) | promptprism
  Domain 3 — Code Completion (THUDM LongBench-LCC Python, 150 tasks):
      raw | llmlingua2_r085 | longcodezip (Domain SOTA) | promptprism
  Domain 4 — Multi-Turn Agent (tau2-bench Retail/Airline/Telecom, 150 tasks):
      raw | llmlingua2 | observation_masking (Domain SOTA) | calibrated_60_40

All scripts support per-task checkpointing and automatic resume, so any already-completed
groups (e.g., existing BFCL and tau2-bench runs) are skipped automatically unless `--domains`
selects specific domains.

Examples:
  # 1) Run ALL 16 groups (4 domains x 4 strategies) end-to-end on RTX 4000 (auto-resumes completed tasks):
  python benchmarks/run_16groups_suite.py --model qwen27b-iq4:latest

  # 2) Run only the 3 fast single-turn domains first (~2.5-3 hours total):
  python benchmarks/run_16groups_suite.py --domains bfcl wtq coding --model qwen27b-iq4:latest

  # 3) Run only tau2-bench (e.g., all 4 groups, or just --tau2-groups observation_masking):
  python benchmarks/run_16groups_suite.py --domains tau2 --model qwen27b-iq4:latest

  # 4) Aggregate all currently completed results into one 16-group master table (no GPU needed):
  python benchmarks/run_16groups_suite.py --aggregate-only --model qwen27b-iq4:latest
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _safe_tag(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model).strip("_")


def _run_cmd(cmd: List[str], label: str, extra_env: Optional[Dict[str, str]] = None) -> None:
    print("\n" + "=" * 96, flush=True)
    print(f">>> [16-Group Suite] Launching: {label}", flush=True)
    print(f">>> Command: {' '.join(cmd)}", flush=True)
    print("=" * 96, flush=True)
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    if extra_env:
        env.update(extra_env)
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, check=True)


def _read_csv_map(csv_path: Path, key_col: str) -> Dict[str, Dict[str, str]]:
    if not csv_path.exists():
        return {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row[key_col]: row for row in csv.DictReader(f) if key_col in row}


def aggregate_16groups(model: str) -> Path:
    tag = _safe_tag(model)
    results_dir = PROJECT_ROOT / "results"
    rows: List[Dict[str, Any]] = []

    # 1. BFCL v3 (Tool Calling)
    bfcl_map = _read_csv_map(results_dir / f"bfcl_{tag}" / "bfcl_summary.csv", "group")
    for role, grp in [
        ("Raw", "raw"),
        ("Universal SOTA (LLMLingua-2)", "llmlingua2_r085"),
        ("Domain SOTA (TSCG v1.4.3)", "tscg"),
        ("PromptPrism (Ours)", "promptprism"),
    ]:
        r = bfcl_map.get(grp)
        rows.append({
            "domain": "1. Tool Calling (BFCL v3)",
            "role": role,
            "group": grp,
            "status": "DONE" if r else "PENDING",
            "n_tasks": r["n_tasks"] if r else "",
            "primary_metric": "Strict AST",
            "score_pct": r["strict_ast_acc_pct"] if r else "",
            "token_cut_cl100k_pct": r["schema_cut_cl100k_pct"] if r else "",
            "comp_overhead_ms": r["avg_comp_overhead_ms"] if r else "",
            "e2e_latency_sec": r["avg_e2e_latency_sec"] if r else "",
        })

    # 2. WTQ (Data Table QA)
    wtq_map = _read_csv_map(results_dir / f"wtq_{tag}" / "wtq_summary.csv", "group")
    for role, grp in [
        ("Raw", "raw"),
        ("Universal SOTA (LLMLingua-2)", "llmlingua2_r085"),
        ("Domain SOTA (TOON)", "toon"),
        ("PromptPrism (Ours)", "promptprism"),
    ]:
        r = wtq_map.get(grp)
        rows.append({
            "domain": "2. Table QA (WTQ Unseen)",
            "role": role,
            "group": grp,
            "status": "DONE" if r else "PENDING",
            "n_tasks": r["n_tasks"] if r else "",
            "primary_metric": "Exact Match",
            "score_pct": r["exact_match_pct"] if r else "",
            "token_cut_cl100k_pct": r["table_cut_cl100k_pct"] if r else "",
            "comp_overhead_ms": r["avg_comp_overhead_ms"] if r else "",
            "e2e_latency_sec": r["avg_e2e_latency_sec"] if r else "",
        })

    # 3. Coding (LongBench-LCC Python)
    code_map = _read_csv_map(results_dir / f"coding_{tag}" / "coding_summary.csv", "group")
    for role, grp in [
        ("Raw", "raw"),
        ("Universal SOTA (LLMLingua-2)", "llmlingua2_r085"),
        ("Domain SOTA (LongCodeZip)", "longcodezip"),
        ("PromptPrism (Ours)", "promptprism"),
    ]:
        r = code_map.get(grp)
        rows.append({
            "domain": "3. Coding (LongBench-LCC)",
            "role": role,
            "group": grp,
            "status": "DONE" if r else "PENDING",
            "n_tasks": r["n_tasks"] if r else "",
            "primary_metric": "Edit Sim",
            "score_pct": r["avg_edit_sim_pct"] if r else "",
            "token_cut_cl100k_pct": r["code_cut_cl100k_pct"] if r else "",
            "comp_overhead_ms": r["avg_comp_overhead_ms"] if r else "",
            "e2e_latency_sec": r["avg_e2e_latency_sec"] if r else "",
        })

    # 4. tau2-bench (Multi-Turn Agent) — prefer full N>=150 detail CSVs, else canonical tracked summaries
    tau_dirs = [results_dir / f"tau2_{tag}", results_dir / "tau2_qwen27b_iq4"]
    csv_names = {
        "raw": ["tau_all_domains_raw_details.csv"],
        "llmlingua2": ["tau_all_domains_llmlingua2_r085_details.csv", "tau_all_domains_llmlingua2_details.csv"],
        "observation_masking": ["tau_all_domains_observation_masking_details.csv"],
        "calibrated_60_40": ["ablation_60_40_calibrated.csv"],
    }

    def _parse_num(s: str) -> str:
        m = re.search(r"[-+]?\d+(?:\.\d+)?", str(s))
        return m.group(0) if m else ""

    canonical_tau: Dict[str, Dict[str, str]] = {}
    if "qwen27b" in tag.lower():
        sum_5 = results_dir / "tau2_qwen27b_iq4" / "tau_unified_5groups_summary.csv"
        if sum_5.exists():
            with sum_5.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    name = row.get("實驗組別", "")
                    if "(Raw)" in name:
                        canonical_tau["raw"] = row
                    elif "(calibrated_60_40)" in name:
                        canonical_tau["calibrated_60_40"] = row
        sum_r085 = results_dir / "tau2_qwen27b_iq4" / "llmlingua2_rate085_summary.csv"
        if sum_r085.exists():
            with sum_r085.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    canonical_tau["llmlingua2"] = row

    for role, grp in [
        ("Raw", "raw"),
        ("Universal SOTA (LLMLingua-2)", "llmlingua2"),
        ("Domain SOTA (Obs. Masking)", "observation_masking"),
        ("PromptPrism (Ours)", "calibrated_60_40"),
    ]:
        # First check for full detail CSV (prefer N >= 150)
        best_recs: List[Dict[str, str]] = []
        for d in tau_dirs:
            for fn in csv_names[grp]:
                p = d / fn
                if p.exists():
                    with p.open("r", encoding="utf-8-sig", newline="") as f:
                        recs = list(csv.DictReader(f))
                    if len(recs) > len(best_recs):
                        best_recs = recs

        if len(best_recs) >= 150:
            n = len(best_recs)
            succ = sum(str(r.get("success", "")).strip().lower() in ("true", "1") for r in best_recs) / n * 100.0
            cut_col = "context_token_comp_ratio_pct" if "context_token_comp_ratio_pct" in best_recs[0] else "context_comp_ratio_pct"
            cut = sum(float(r.get(cut_col, 0.0) or 0.0) for r in best_recs) / n
            dur = sum(float(r.get("duration_sec", 0.0) or 0.0) for r in best_recs) / n
            ovh_ms = sum(float(r.get("comp_overhead_sec", 0.0) or 0.0) for r in best_recs) / n * 1000.0
            rows.append({
                "domain": "4. Multi-Turn Agent (tau2)",
                "role": role,
                "group": grp,
                "status": "DONE",
                "n_tasks": str(n),
                "primary_metric": "Pass@1",
                "score_pct": f"{succ:.2f}",
                "token_cut_cl100k_pct": f"{cut:.2f}",
                "comp_overhead_ms": f"{ovh_ms:.1f}",
                "e2e_latency_sec": f"{dur:.1f}",
            })
        elif grp in canonical_tau:
            crow = canonical_tau[grp]
            n_str = str(crow.get("成功題數", "150")).split("/")[-1].strip()
            cut_val = abs(float(_parse_num(crow.get("全鏈路壓縮率", "0")) or 0.0))
            rows.append({
                "domain": "4. Multi-Turn Agent (tau2)",
                "role": role,
                "group": grp,
                "status": "DONE",
                "n_tasks": n_str,
                "primary_metric": "Pass@1",
                "score_pct": _parse_num(crow.get("終端任務成功率", "")),
                "token_cut_cl100k_pct": f"{cut_val:.2f}",
                "comp_overhead_ms": "",
                "e2e_latency_sec": _parse_num(crow.get("平均單題耗時", "")),
            })
        else:
            rows.append({
                "domain": "4. Multi-Turn Agent (tau2)",
                "role": role,
                "group": grp,
                "status": "PENDING",
                "n_tasks": "",
                "primary_metric": "Pass@1",
                "score_pct": "",
                "token_cut_cl100k_pct": "",
                "comp_overhead_ms": "",
                "e2e_latency_sec": "",
            })

    out_csv = results_dir / f"suite_16groups_{tag}_summary.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    done_cnt = sum(1 for r in rows if r["status"] == "DONE")
    lines = [
        "=" * 124,
        f"PromptPrism 4-Domain x 4-Strategy (16-Group) Master Matrix | Model: {model} | Completed: {done_cnt}/16",
        "=" * 124,
        f"{'Domain':<27} | {'Role':<30} | {'Status':<8} | {'N':>4} | {'Metric':<11} | {'Score':>7} | {'TokCut':>8} | {'Comp ms':>8} | {'E2E s':>7}",
        "-" * 124,
    ]
    for r in rows:
        sc = f"{float(r['score_pct']):>6.1f}%" if r["score_pct"] else f"{'-':>7}"
        ct = f"-{float(r['token_cut_cl100k_pct']):>6.1f}%" if r["token_cut_cl100k_pct"] else f"{'-':>8}"
        ms = f"{float(r['comp_overhead_ms']):>8.1f}" if r["comp_overhead_ms"] else f"{'-':>8}"
        e2e = f"{float(r['e2e_latency_sec']):>7.2f}" if r["e2e_latency_sec"] else f"{'-':>7}"
        lines.append(
            f"{r['domain']:<27} | {r['role']:<30} | {r['status']:<8} | {r['n_tasks'] or '-':>4} | "
            f"{r['primary_metric']:<11} | {sc} | {ct} | {ms} | {e2e}"
        )
    lines.append("=" * 124)
    report = "\n".join(lines)
    print("\n" + report)
    (results_dir / f"suite_16groups_{tag}_report.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\n[+] Saved 16-group master summary: {out_csv}")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="16-Group (4 Domains x 4 Strategies) Master Runner & Aggregator")
    parser.add_argument(
        "--domains",
        nargs="+",
        default=["bfcl", "wtq", "coding", "tau2"],
        choices=["bfcl", "wtq", "coding", "tau2"],
        help="Domains to execute in order (default: all 4 domains = 16 groups)",
    )
    parser.add_argument("--model", type=str, default="qwen27b-iq4:latest")
    parser.add_argument("--bfcl-tasks", type=int, default=200)
    parser.add_argument("--wtq-tasks", type=int, default=300)
    parser.add_argument("--coding-tasks", type=int, default=150)
    parser.add_argument("--tau2-tasks", type=int, default=50, help="Tasks per domain in tau2-bench (50 x 3 = 150)")
    parser.add_argument(
        "--tau2-groups",
        nargs="+",
        default=["raw", "llmlingua2", "observation_masking", "calibrated_60_40"],
        help="tau2 groups to run (default: all 4 core groups; pass 'observation_masking' to only add the missing group)",
    )
    parser.add_argument("--llmlingua-rate", type=str, default="0.85", help="LLMLingua-2 rate for tau2-bench (default: 0.85)")
    parser.add_argument("--tscg-dir", type=str, default=os.getenv("TSCG_DIR", str(Path.home() / "runLLM" / "baselines" / "tscg")))
    parser.add_argument(
        "--longcodezip-python",
        type=str,
        default=os.getenv("LONGCODEZIP_PYTHON", str(Path.home() / "miniforge3" / "envs" / "longcodezip" / "bin" / "python")),
    )
    parser.add_argument("--aggregate-only", action="store_true", help="Only aggregate completed results into 16-group table")
    args = parser.parse_args()

    if not args.aggregate_only:
        py = sys.executable
        if "bfcl" in args.domains:
            _run_cmd(
                [
                    py, "benchmarks/bfcl/run_bfcl_schema_benchmark.py",
                    "--groups", "raw", "llmlingua2_r085", "tscg", "promptprism",
                    "--categories", "multiple",
                    "--tasks", str(args.bfcl_tasks),
                    "--model", args.model,
                    "--tscg-dir", args.tscg_dir,
                ],
                "Domain 1: BFCL v3 Tool Calling (4 groups, auto-resumes completed groups)",
            )
        if "wtq" in args.domains:
            _run_cmd(
                [
                    py, "benchmarks/wtq/run_wtq_benchmark.py",
                    "--groups", "raw", "llmlingua2_r085", "toon", "promptprism",
                    "--tasks", str(args.wtq_tasks),
                    "--model", args.model,
                ],
                "Domain 2: WTQ Table QA (4 groups: raw, llmlingua2_r085, toon, promptprism)",
            )
        if "coding" in args.domains:
            _run_cmd(
                [
                    py, "benchmarks/coding/run_coding_benchmark.py",
                    "--groups", "raw", "llmlingua2_r085", "longcodezip", "promptprism",
                    "--tasks", str(args.coding_tasks),
                    "--model", args.model,
                    "--longcodezip-python", args.longcodezip_python,
                ],
                "Domain 3: LongBench-LCC Python Coding (4 groups with 2-stage GPU-0 LongCodeZip)",
            )
        if "tau2" in args.domains:
            _run_cmd(
                [
                    py, "benchmarks/tau2/run_unified_5groups.py",
                    "--groups", *args.tau2_groups,
                    "--tasks", str(args.tau2_tasks),
                    "--model", args.model,
                ],
                f"Domain 4: tau2-bench Multi-Turn Agent ({', '.join(args.tau2_groups)})",
                extra_env={"LLMLINGUA_RATE": str(args.llmlingua_rate)},
            )

    aggregate_16groups(args.model)


if __name__ == "__main__":
    main()
