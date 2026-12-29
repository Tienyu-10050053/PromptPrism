"""BFCL v3 Multi-Tool Schema Compression Figure & Statistical Significance Generator
(benchmarks/bfcl/plot_bfcl_charts.py)

Reads tracked BFCL benchmark outputs under `results/bfcl_qwen27b-iq4_latest/` and:
  1. Computes paired McNemar exact tests, 10,000x Bootstrap 95% CIs, and Wilcoxon
     signed-rank latency tests -> `results/bfcl_qwen27b-iq4_latest/bfcl_statistical_significance.csv`
  2. Generates a publication-grade 300 DPI 2-panel figure ->
     `results/figures/bfcl_schema_compression_benchmark.png`
"""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = PROJECT_ROOT / "results" / "bfcl_qwen27b-iq4_latest"
OUT_FIG = PROJECT_ROOT / "results" / "figures" / "bfcl_schema_compression_benchmark.png"
OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_RAW    = "#546E7A"
C_MINIFY = "#3B82F6"
C_LINGUA = "#D64550"
C_RULE   = "#EA7317"
C_PP     = "#0F9D58"
C_DARK   = "#0F172A"
C_GRID   = "#E2E8F0"


def compute_and_save_stats() -> pd.DataFrame:
    groups = ["raw", "json_minify", "llmlingua2_r085", "llmlingua2_r055", "promptprism", "rule_only_pyrepr", "promptprism_pyrepr"]
    dfs = {g: pd.read_csv(RES_DIR / f"bfcl_details_{g}.csv").set_index("task_id") for g in groups}

    pairs = [
        ("promptprism", "raw"),
        ("promptprism", "json_minify"),
        ("promptprism", "llmlingua2_r085"),
        ("promptprism", "llmlingua2_r055"),
        ("promptprism_pyrepr", "rule_only_pyrepr"),
        ("promptprism_pyrepr", "raw"),
    ]
    rows = []
    rng = np.random.default_rng(42)
    for ref_g, base_g in pairs:
        da, db = dfs[ref_g], dfs[base_g]
        idx = sorted(set(da.index) & set(db.index))
        a = da.loc[idx, "strict_ast_ok"].to_numpy(dtype=int)
        b = db.loc[idx, "strict_ast_ok"].to_numpy(dtype=int)
        n11 = int(np.sum((a == 1) & (b == 1)))
        n10 = int(np.sum((a == 1) & (b == 0)))
        n01 = int(np.sum((a == 0) & (b == 1)))
        n00 = int(np.sum((a == 0) & (b == 0)))
        disc = n10 + n01
        p_mcn = float(binomtest(min(n10, n01), disc, p=0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0

        bidx = rng.integers(0, len(idx), size=(10000, len(idx)))
        diffs = (a[bidx].mean(axis=1) - b[bidx].mean(axis=1)) * 100.0
        ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

        la = da.loc[idx, "e2e_latency_sec"].to_numpy(dtype=float)
        lb = db.loc[idx, "e2e_latency_sec"].to_numpy(dtype=float)
        p_wil = float(wilcoxon(la, lb).pvalue)
        lat_delta = (la.mean() - lb.mean()) / lb.mean() * 100.0

        sig = "*** (p < 0.001)" if p_mcn < 0.001 else ("** (p < 0.01)" if p_mcn < 0.01 else ("* (p < 0.05)" if p_mcn < 0.05 else "n.s."))
        rows.append({
            "reference_group": ref_g,
            "baseline_group": base_g,
            "n_tasks": len(idx),
            "ref_strict_ast_pct": round(a.mean() * 100.0, 2),
            "base_strict_ast_pct": round(b.mean() * 100.0, 2),
            "delta_ast_pp": round((a.mean() - b.mean()) * 100.0, 2),
            "delta_ci95_low": round(ci_lo, 2),
            "delta_ci95_high": round(ci_hi, 2),
            "both_pass_n11": n11,
            "ref_only_n10": n10,
            "base_only_n01": n01,
            "both_fail_n00": n00,
            "mcnemar_exact_p": f"{p_mcn:.3e}",
            "ast_significance": sig,
            "ref_e2e_s": round(la.mean(), 3),
            "base_e2e_s": round(lb.mean(), 3),
            "e2e_delta_pct": round(lat_delta, 2),
            "wilcoxon_e2e_p": f"{p_wil:.3e}",
        })

    out_csv = RES_DIR / "bfcl_statistical_significance.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[✓] Saved BFCL stats CSV: {out_csv}")
    return pd.DataFrame(rows)


def plot_bfcl_figure() -> None:
    df = pd.read_csv(RES_DIR / "bfcl_summary.csv").set_index("group")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 4.9), dpi=300,
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.24}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ---------------------------------------------------------------
    # Panel (a): Standard JSON Multi-Tool BFCL (5 Groups)
    # ---------------------------------------------------------------
    order_a = ["raw", "json_minify", "llmlingua2_r085", "llmlingua2_r055", "promptprism"]
    labels_a = [
        "Raw\n(Verbose JSON)",
        "JSON Minify\n(Whitespace Only)",
        "LLMLingua-2\nr=0.85 (GPU)",
        "LLMLingua-2\nr=0.55 (GPU)",
        "PromptPrism\n(CPU -> TS DSL)",
    ]
    ast_a = [float(df.loc[g, "strict_ast_acc_pct"]) for g in order_a]
    cut_a = [float(df.loc[g, "schema_cut_cl100k_pct"]) for g in order_a]
    e2e_a = [float(df.loc[g, "avg_e2e_latency_sec"]) for g in order_a]

    x = np.arange(len(order_a))
    w = 0.36
    cols_ast = [C_RAW, C_MINIFY, C_LINGUA, "#991B1B", C_PP]
    cols_cut = ["#CBD5E1", "#93C5FD", "#FCA5A5", "#F87171", "#6EE7B7"]

    b_ast = ax1.bar(x - w / 2, ast_a, w, color=cols_ast, edgecolor="#FFFFFF", lw=1.0, zorder=3, label="Strict AST Accuracy (%)")
    b_cut = ax1.bar(x + w / 2, cut_a, w, color=cols_cut, edgecolor="#475569", lw=0.7, hatch="//", zorder=3, label="Schema Real Token Cut (%, cl100k)")

    ax1.axhline(ast_a[0], color=C_RAW, linestyle="--", lw=1.0, alpha=0.65, zorder=2)

    for i, b in enumerate(b_ast):
        h = b.get_height()
        col = "#065F46" if i == 4 else ("#991B1B" if i in (2, 3) else C_DARK)
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color=col)
    for i, b in enumerate(b_cut):
        h = b.get_height()
        lbl = "0.0%" if h == 0 else f"-{h:.1f}%"
        col = "#065F46" if i == 4 else "#334155"
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.4, lbl, ha="center", va="bottom",
                 fontsize=8.1, fontweight="bold" if i == 4 else "normal", color=col)

    ax1.annotate(
        f"Best Token Cut (-56.2%, +19.0 pp vs Minify)\nLossless AST (94.5% vs 95.0%, p=1.00)\n7.4% Faster E2E vs Raw (2.97s vs 3.21s, p<1e-15)",
        xy=(4 - w / 2, 102.5), xytext=(2.25, 114.0), ha="center", va="center",
        fontsize=7.7, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec=C_PP, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=C_PP, lw=1.3, connectionstyle="arc3,rad=-0.10"),
        zorder=6,
    )
    ax1.annotate(
        "-49.5% to -55.0% Collapse\n(p < 1e-27 vs PromptPrism)",
        xy=(2.5 - w / 2, 48.0), xytext=(2.55, 72.0), ha="center", va="center",
        fontsize=7.5, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.26", fc="#FEF2F2", ec=C_LINGUA, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_LINGUA, lw=1.1),
        zorder=6,
    )

    ax1.set_title("(a) BFCL v3 Multi-Tool (Standard JSON, N=200)", fontsize=10.8, fontweight="bold", color=C_DARK, pad=10)
    ax1.set_ylabel("Percentage (%)", fontsize=9.6, fontweight="bold", color=C_DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.2, fontweight="bold", color=C_DARK)
    ax1.set_ylim(0, 128)
    ax1.grid(axis="y", linestyle="--", lw=0.6, color=C_GRID, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # ---------------------------------------------------------------
    # Panel (b): Non-Standard Python repr() ONNX Ablation (N=200)
    # ---------------------------------------------------------------
    metrics_b = ["Strict AST\nAccuracy", "Func Name\nAccuracy", "Schema Real\nToken Cut"]
    v_rule = [
        float(df.loc["rule_only_pyrepr", "strict_ast_acc_pct"]),
        float(df.loc["rule_only_pyrepr", "func_name_acc_pct"]),
        float(df.loc["rule_only_pyrepr", "schema_cut_cl100k_pct"]),
    ]
    v_onnx = [
        float(df.loc["promptprism_pyrepr", "strict_ast_acc_pct"]),
        float(df.loc["promptprism_pyrepr", "func_name_acc_pct"]),
        float(df.loc["promptprism_pyrepr", "schema_cut_cl100k_pct"]),
    ]
    xb = np.arange(len(metrics_b))
    wb = 0.34
    br = ax2.bar(xb - wb / 2, v_rule, wb, color=C_RULE, edgecolor="#FFFFFF", lw=1.0, zorder=3, label="Rule-Only (use_neural=False)")
    bo = ax2.bar(xb + wb / 2, v_onnx, wb, color=C_PP,   edgecolor="#FFFFFF", lw=1.0, zorder=3, label="Rule + ONNX Int8 (Pure CPU, 0 MB VRAM)")

    for i, b in enumerate(br):
        h = b.get_height()
        txt = f"-{h:.1f}%" if i == 2 else f"{h:.1f}%"
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.4, txt, ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color="#B45309")
    for i, b in enumerate(bo):
        h = b.get_height()
        txt = f"-{h:.1f}%" if i == 2 else f"{h:.1f}%"
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.4, txt, ha="center", va="bottom",
                 fontsize=8.4, fontweight="bold", color="#065F46")

    ax2.annotate(
        "+20.0% Strict AST\n(42 wins vs 2 losses)\nMcNemar p = 1.13e-10",
        xy=(0 + wb / 2, 102.0), xytext=(0.55, 117.0), ha="center", va="center",
        fontsize=7.6, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=C_PP, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=C_PP, lw=1.2, connectionstyle="arc3,rad=0.12"),
        zorder=6,
    )
    ax2.annotate(
        "+37.4 pp\nToken Cut",
        xy=(2 + wb / 2, 51.5), xytext=(2.05, 76.0), ha="center", va="center",
        fontsize=7.8, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.26", fc="#ECFDF5", ec=C_PP, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=C_PP, lw=1.2),
        zorder=6,
    )

    ax2.set_title("(b) ONNX Ablation on Python repr() Schemas (N=200)", fontsize=10.6, fontweight="bold", color=C_DARK, pad=10)
    ax2.set_ylabel("Percentage (%)", fontsize=9.6, fontweight="bold", color=C_DARK)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(metrics_b, fontsize=8.6, fontweight="bold", color=C_DARK)
    ax2.set_ylim(0, 128)
    ax2.grid(axis="y", linestyle="--", lw=0.6, color=C_GRID, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    plt.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.14)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved BFCL figure: {OUT_FIG}")


def main() -> None:
    compute_and_save_stats()
    plot_bfcl_figure()


if __name__ == "__main__":
    main()
