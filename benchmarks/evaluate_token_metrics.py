"""Evaluate both Character Reduction % and Real Tokenizer Token Reduction %
across τ²-bench policy snapshots and multi-format sample documents.

Outputs a thesis-ready CSV table to ``results/token_metrics_summary.csv``.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import prompt_prism
from prompt_prism.doc_loader import extract_text_from_file
from prompt_prism.token_counter import compute_token_stats


def main() -> None:
    prism = prompt_prism.PromptPrism(profile="calibrated_60_40")
    rows = []

    # 1. τ²-bench static policies (Raw vs live v3.1 compressed)
    pol_dir = ROOT / "results" / "tau2_qwen27b_iq4" / "policy_snapshots"
    for domain in ("retail", "airline", "telecom"):
        raw_path = pol_dir / f"policy_{domain}_raw.md"
        if not raw_path.exists():
            continue
        raw_text = raw_path.read_text(encoding="utf-8")
        res = prism.compress(raw_text, return_stats=True)
        t_cl100k = compute_token_stats(raw_text, res.text, tokenizer="cl100k_base")
        t_o200k = compute_token_stats(raw_text, res.text, tokenizer="o200k_base")
        rows.append(
            {
                "category": "tau2_policy",
                "name": f"policy_{domain}",
                "origin_chars": res.origin_chars,
                "compressed_chars": res.compressed_chars,
                "char_reduction_pct": round(res.reduction_pct, 2),
                "origin_tokens_cl100k": t_cl100k["origin_tokens"],
                "compressed_tokens_cl100k": t_cl100k["compressed_tokens"],
                "token_reduction_cl100k_pct": round(t_cl100k["token_reduction_rate"], 2),
                "origin_tokens_o200k": t_o200k["origin_tokens"],
                "compressed_tokens_o200k": t_o200k["compressed_tokens"],
                "token_reduction_o200k_pct": round(t_o200k["token_reduction_rate"], 2),
                "elapsed_ms": round(res.elapsed_ms, 2),
            }
        )

    # 2. Multi-format sample benchmark documents
    sample_dir = ROOT / "benchmarks" / "sample_docs"
    if sample_dir.exists():
        for doc_path in sorted(sample_dir.iterdir()):
            if not doc_path.is_file():
                continue
            try:
                raw_text = extract_text_from_file(str(doc_path))
            except Exception as exc:
                print(f"[SKIP] {doc_path.name}: {exc}")
                continue
            res = prism.compress(raw_text, return_stats=True)
            t_cl100k = compute_token_stats(raw_text, res.text, tokenizer="cl100k_base")
            t_o200k = compute_token_stats(raw_text, res.text, tokenizer="o200k_base")
            rows.append(
                {
                    "category": "sample_doc",
                    "name": doc_path.name,
                    "origin_chars": res.origin_chars,
                    "compressed_chars": res.compressed_chars,
                    "char_reduction_pct": round(res.reduction_pct, 2),
                    "origin_tokens_cl100k": t_cl100k["origin_tokens"],
                    "compressed_tokens_cl100k": t_cl100k["compressed_tokens"],
                    "token_reduction_cl100k_pct": round(t_cl100k["token_reduction_rate"], 2),
                    "origin_tokens_o200k": t_o200k["origin_tokens"],
                    "compressed_tokens_o200k": t_o200k["compressed_tokens"],
                    "token_reduction_o200k_pct": round(t_o200k["token_reduction_rate"], 2),
                    "elapsed_ms": round(res.elapsed_ms, 2),
                }
            )

    out_csv = ROOT / "results" / "token_metrics_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'Name':<42} | {'Char Cut':>9} | {'cl100k Cut':>10} | {'o200k Cut':>10} | {'Time(ms)':>8}")
    print("-" * 92)
    for r in rows:
        print(
            f"{r['name'][:42]:<42} | "
            f"{r['char_reduction_pct']:>8.2f}% | "
            f"{r['token_reduction_cl100k_pct']:>9.2f}% | "
            f"{r['token_reduction_o200k_pct']:>9.2f}% | "
            f"{r['elapsed_ms']:>8.1f}"
        )
    print(f"\n[+] Saved token metrics summary to: {out_csv}")


if __name__ == "__main__":
    main()
