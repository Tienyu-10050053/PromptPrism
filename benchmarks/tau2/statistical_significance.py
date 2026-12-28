"""Statistical significance analysis for PromptPrism τ²-bench evaluations.

Computes on paired 150-task (50 Retail + 50 Airline + 50 Telecom) outcomes:
  1. Exact two-sided McNemar's test (binomial exact p-value + Edwards chi2)
  2. 10,000-resample Paired Bootstrap 95% CI for Pass@1 and ΔPass@1
  3. Wilcoxon signed-rank test on paired end-to-end latency (shared-success tasks)
     and per-task compression overhead

Usage:
    python benchmarks/tau2/statistical_significance.py \
        --ref calibrated_60_40:/path/to/tau_all_domains_calibrated_60_40_details.csv \
        --group raw:/path/to/tau_all_domains_raw_details.csv \
        --group llmlingua2_r085:/path/to/tau_all_domains_llmlingua2_details.csv \
        --out-dir results/tau2_qwen27b_iq4
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest, chi2, wilcoxon


def load_task_records(csv_path: Path) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Load per-task (domain, task_id) -> {success, duration_sec, comp_overhead_sec}."""
    records: Dict[Tuple[str, str], Dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dom = str(row["domain"]).strip().lower()
            tid = str(row["task_id"]).strip()
            succ_raw = str(row["success"]).strip().lower()
            succ = 1 if succ_raw in ("true", "1", "1.0", "yes") else 0
            dur = float(row.get("duration_sec") or 0.0)
            ovh = float(row.get("comp_overhead_sec") or 0.0)
            records[(dom, tid)] = {
                "success": succ,
                "duration_sec": dur,
                "comp_overhead_sec": ovh,
            }
    return records


def mcnemar_exact_and_chi2(a: np.ndarray, b: np.ndarray) -> Tuple[int, int, int, int, float, float]:
    """Return (both_pass, a_only_b_fail, a_fail_b_only, both_fail, exact_p, chi2_p)."""
    n11 = int(np.sum((a == 1) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))  # ref pass, baseline fail
    n01 = int(np.sum((a == 0) & (b == 1)))  # ref fail, baseline pass
    n00 = int(np.sum((a == 0) & (b == 0)))
    disc = n10 + n01
    if disc == 0:
        return n11, n10, n01, n00, 1.0, 1.0
    exact_p = float(binomtest(min(n10, n01), disc, p=0.5, alternative="two-sided").pvalue)
    chi2_stat = ((abs(n10 - n01) - 1.0) ** 2) / disc if abs(n10 - n01) > 0 else 0.0
    chi2_p = float(1.0 - chi2.cdf(chi2_stat, df=1))
    return n11, n10, n01, n00, exact_p, chi2_p


def bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Paired bootstrap 95% CIs for mean(a), mean(b), and mean(a - b) in percentage points."""
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_resamples, n))
    a_means = a[idx].mean(axis=1) * 100.0
    b_means = b[idx].mean(axis=1) * 100.0
    diffs = a_means - b_means
    return (
        (float(np.percentile(a_means, 2.5)), float(np.percentile(a_means, 97.5))),
        (float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))),
        (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
    )


def wilcoxon_paired_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value (returns 1.0 if all diffs are zero)."""
    diffs = x - y
    if len(diffs) < 2 or np.allclose(diffs, 0.0):
        return 1.0
    res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    return float(res.pvalue)


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "*** (p < 0.001)"
    if p < 0.01:
        return "** (p < 0.01)"
    if p < 0.05:
        return "* (p < 0.05)"
    return "n.s."


def parse_named_path(spec: str) -> Tuple[str, Path]:
    if ":" not in spec:
        raise ValueError(f"Expected 'label:path', got: {spec}")
    # Split on first colon only so Windows drive letters (D:\...) stay intact
    label, path_str = spec.split(":", 1)
    return label.strip(), Path(path_str.strip())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired McNemar's test, Bootstrap 95% CI, and Wilcoxon latency tests for τ²-bench."
    )
    parser.add_argument("--ref", required=True, help="Reference group as 'label:path_to_details.csv'")
    parser.add_argument(
        "--group",
        action="append",
        required=True,
        help="Comparison group as 'label:path_to_details.csv' (repeatable)",
    )
    parser.add_argument("--resamples", type=int, default=10000, help="Bootstrap resamples (default: 10000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for CSV & report")
    args = parser.parse_args()

    ref_label, ref_path = parse_named_path(args.ref)
    ref_recs = load_task_records(ref_path)
    keys = sorted(ref_recs.keys())
    n_tasks = len(keys)
    ref_succ = np.array([ref_recs[k]["success"] for k in keys], dtype=np.int32)
    ref_dur = np.array([ref_recs[k]["duration_sec"] for k in keys], dtype=np.float64)
    ref_ovh = np.array([ref_recs[k]["comp_overhead_sec"] for k in keys], dtype=np.float64)

    rows = []
    report_lines = [
        "==========================================================================================",
        f"PromptPrism τ²-bench Statistical Significance Report (N = {n_tasks} paired tasks)",
        f"Reference Group : {ref_label} | Pass@1 = {ref_succ.mean()*100:.2f}% ({int(ref_succ.sum())}/{n_tasks})",
        f"Methods         : Exact Two-Sided McNemar's Test | Paired Bootstrap ({args.resamples}x, 95% CI)",
        "                  Wilcoxon Signed-Rank Test (Shared-Success Latency & Compression Overhead)",
        "==========================================================================================",
        "",
    ]

    for g_spec in args.group:
        g_label, g_path = parse_named_path(g_spec)
        g_recs = load_task_records(g_path)
        common_keys = [k for k in keys if k in g_recs]
        if len(common_keys) != n_tasks:
            raise ValueError(f"Task mismatch for {g_label}: {len(common_keys)} vs {n_tasks}")

        g_succ = np.array([g_recs[k]["success"] for k in keys], dtype=np.int32)
        g_dur = np.array([g_recs[k]["duration_sec"] for k in keys], dtype=np.float64)
        g_ovh = np.array([g_recs[k]["comp_overhead_sec"] for k in keys], dtype=np.float64)

        n11, n10, n01, n00, exact_p, chi2_p = mcnemar_exact_and_chi2(ref_succ, g_succ)
        ref_ci, g_ci, diff_ci = bootstrap_ci(ref_succ, g_succ, n_resamples=args.resamples, seed=args.seed)

        delta_pp = (ref_succ.mean() - g_succ.mean()) * 100.0

        # Shared-success paired latency Wilcoxon test
        shared_mask = (ref_succ == 1) & (g_succ == 1)
        n_shared = int(shared_mask.sum())
        if n_shared >= 5:
            ref_shared_lat = float(ref_dur[shared_mask].mean())
            g_shared_lat = float(g_dur[shared_mask].mean())
            lat_delta_pct = (ref_shared_lat - g_shared_lat) / g_shared_lat * 100.0 if g_shared_lat > 0 else 0.0
            lat_p = wilcoxon_paired_p(ref_dur[shared_mask], g_dur[shared_mask])
        else:
            ref_shared_lat = g_shared_lat = lat_delta_pct = 0.0
            lat_p = 1.0

        # Compression overhead Wilcoxon test (all 150 tasks, skip if baseline has 0 overhead e.g. Raw)
        ovh_p = wilcoxon_paired_p(ref_ovh, g_ovh) if g_ovh.sum() > 0 else float("nan")

        rows.append(
            {
                "reference_group": ref_label,
                "baseline_group": g_label,
                "n_tasks": n_tasks,
                "ref_pass_pct": round(float(ref_succ.mean() * 100.0), 2),
                "ref_ci95_low": round(ref_ci[0], 2),
                "ref_ci95_high": round(ref_ci[1], 2),
                "base_pass_pct": round(float(g_succ.mean() * 100.0), 2),
                "base_ci95_low": round(g_ci[0], 2),
                "base_ci95_high": round(g_ci[1], 2),
                "delta_pass_pp": round(float(delta_pp), 2),
                "delta_ci95_low": round(diff_ci[0], 2),
                "delta_ci95_high": round(diff_ci[1], 2),
                "both_pass_n11": n11,
                "ref_only_n10": n10,
                "base_only_n01": n01,
                "both_fail_n00": n00,
                "mcnemar_exact_p": round(exact_p, 6),
                "mcnemar_chi2_p": round(chi2_p, 6),
                "pass_significance": sig_stars(exact_p),
                "shared_success_n": n_shared,
                "ref_shared_lat_s": round(ref_shared_lat, 2),
                "base_shared_lat_s": round(g_shared_lat, 2),
                "shared_lat_delta_pct": round(lat_delta_pct, 2),
                "wilcoxon_shared_lat_p": round(lat_p, 6),
                "ref_total_ovh_s": round(float(ref_ovh.sum()), 2),
                "base_total_ovh_s": round(float(g_ovh.sum()), 2),
                "wilcoxon_ovh_p": "" if np.isnan(ovh_p) else round(ovh_p, 6),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "statistical_significance.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    header = (
        f"{'Baseline Group':<22} | {'Base Pass@1 (95% CI)':<23} | {'ΔPass@1 (95% CI)':<24} | "
        f"{'b/c':<7} | {'McNemar p':<10} | {'Sig':<15} | {'Shared Lat Δ (Wilcoxon p)'}"
    )
    report_lines.append(header)
    report_lines.append("-" * len(header))
    for r in rows:
        base_str = f"{r['base_pass_pct']:5.1f}% [{r['base_ci95_low']:4.1f}, {r['base_ci95_high']:4.1f}]"
        diff_str = f"{r['delta_pass_pp']:+5.1f}% [{r['delta_ci95_low']:+5.1f}, {r['delta_ci95_high']:+5.1f}]"
        bc_str = f"{r['ref_only_n10']:2d}/{r['base_only_n01']:<2d}"
        p_str = f"{r['mcnemar_exact_p']:.4g}"
        lat_str = f"{r['shared_lat_delta_pct']:+5.1f}% (n={r['shared_success_n']}, p={r['wilcoxon_shared_lat_p']:.4g})"
        report_lines.append(
            f"{r['baseline_group']:<22} | {base_str:<23} | {diff_str:<24} | "
            f"{bc_str:<7} | {p_str:<10} | {r['pass_significance']:<15} | {lat_str}"
        )

    out_txt = args.out_dir / "statistical_significance_report.txt"
    out_txt.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n".join(report_lines))
    print(f"\n[+] Saved CSV   : {out_csv}")
    print(f"[+] Saved Report: {out_txt}")


if __name__ == "__main__":
    main()
