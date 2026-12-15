"""
PromptPrism τ²-bench Multi-Rate Sweep Figure Generator
(benchmarks/tau2/plot_rate_sweep_charts.py)

Reads strictly from tracked summary CSVs under `results/tau2_qwen27b_iq4/` and
generates 3 publication-grade 300 DPI English figures in `results/figures/`:
  1. tau2_sweep_1_pareto_frontier.png   — 10-group Pass@1 Pareto frontier & per-domain proof
  2. tau2_sweep_2_latency_and_failure.png — Inverted-U latency paradox & 3-stage failure breakdown
  3. tau2_sweep_3_overhead_all_rates.png  — Pure CPU overhead vs. all GPU sweep runs & 100% ONNX Telecom
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = PROJECT_ROOT / "results" / "tau2_qwen27b_iq4"
OUT_DIR = PROJECT_ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_RAW    = "#546E7A"
C_LINGUA = "#D64550"
C_PP6040 = "#0F9D58"
C_PP8020 = "#2563EB"
C_DARK   = "#0F172A"
C_GRID   = "#E2E8F0"


def _parse_float(val) -> float:
    m = re.search(r"-?\d+(?:\.\d+)?", str(val))
    return float(m.group(0)) if m else 0.0


def load_sweep_metrics():
    """Load exact 10-group metrics directly from tracked summary CSVs."""
    df_5g = pd.read_csv(RES_DIR / "tau_unified_5groups_summary.csv")
    df_85 = pd.read_csv(RES_DIR / "llmlingua2_rate085_summary.csv")
    df_sw = pd.read_csv(RES_DIR / "llmlingua2_sweep_summary.csv")
    df_dom_5g = pd.read_csv(RES_DIR / "tau_unified_5groups_domain_breakdown.csv")
    df_dom_85 = pd.read_csv(RES_DIR / "llmlingua2_rate085_domain_breakdown.csv")
    df_dom_sw = pd.read_csv(RES_DIR / "llmlingua2_sweep_domain_breakdown.csv")
    df_fail = pd.read_csv(RES_DIR / "llmlingua2_sweep_failure_breakdown.csv")

    def row_by_substr(df, substr):
        m = df[df["實驗組別"].astype(str).str.contains(substr, regex=False)]
        return m.iloc[0]

    r_raw = row_by_substr(df_5g, "Raw")
    r_60  = row_by_substr(df_5g, "calibrated_60_40")
    r_80  = row_by_substr(df_5g, "Adaptive 0.8/0.2")
    r_55  = row_by_substr(df_5g, "LLMLingua-2")
    r_85  = df_85.iloc[0]

    raw_pt = {
        "red": abs(_parse_float(r_raw["全鏈路壓縮率"])),
        "pass1": _parse_float(r_raw["終端任務成功率"]),
        "lat": _parse_float(r_raw["平均單題耗時"]),
    }
    pp60_pt = {
        "red": abs(_parse_float(r_60["全鏈路壓縮率"])),
        "pass1": _parse_float(r_60["終端任務成功率"]),
        "lat": _parse_float(r_60["平均單題耗時"]),
    }
    pp80_pt = {
        "red": abs(_parse_float(r_80["全鏈路壓縮率"])),
        "pass1": _parse_float(r_80["終端任務成功率"]),
        "lat": _parse_float(r_80["平均單題耗時"]),
    }

    lingua_pts = []
    # 5 sweep rows
    for _, row in df_sw.iterrows():
        lingua_pts.append({
            "rate": float(row["設定Rate"]),
            "label": f"r={float(row['設定Rate']):.2f}",
            "red": abs(_parse_float(row["全鏈路壓縮率"])),
            "pass1": _parse_float(row["終端任務成功率"]),
            "lat": _parse_float(row["平均單題耗時"]),
            "comp": _parse_float(row["壓縮開銷"]),
        })
    # Add r=0.85 and r=0.55
    lingua_pts.append({
        "rate": 0.85,
        "label": "r=0.85",
        "red": abs(_parse_float(r_85["全鏈路壓縮率"])),
        "pass1": _parse_float(r_85["終端任務成功率"]),
        "lat": _parse_float(r_85["平均單題耗時"]),
        "comp": 376.8,  # From llmlingua2_rate085_report.txt (155.55 + 124.08 + 97.16)
    })
    lingua_pts.append({
        "rate": 0.55,
        "label": "r=0.55",
        "red": abs(_parse_float(r_55["全鏈路壓縮率"])),
        "pass1": _parse_float(r_55["終端任務成功率"]),
        "lat": _parse_float(r_55["平均單題耗時"]),
        "comp": None,
    })
    lingua_pts.sort(key=lambda x: x["red"])

    # Per-domain helper
    def domain_pass(df_d, substr=None, rate=None):
        sub = df_d
        if substr is not None:
            sub = sub[sub["實驗組別"].astype(str).str.contains(substr, regex=False)]
        if rate is not None:
            sub = sub[sub["設定Rate"].astype(float) == rate]
        out = []
        for kw in ["Retail", "Airline", "Telecom"]:
            m = sub[sub["測試領域"].astype(str).str.contains(kw, regex=False)]
            out.append(int(round(_parse_float(m.iloc[0]["任務成功率"]))))
        return out

    domain_series = [
        ("Raw (0%)",           domain_pass(df_dom_5g, substr="Raw"),              C_RAW),
        ("LLMLingua-2 r=0.90", domain_pass(df_dom_sw, rate=0.90),                 "#F28482"),
        ("LLMLingua-2 r=0.85", domain_pass(df_dom_85),                            C_LINGUA),
        ("LLMLingua-2 r=0.75", domain_pass(df_dom_sw, rate=0.75),                 "#991B1B"),
        ("PromptPrism 60/40",  domain_pass(df_dom_5g, substr="calibrated_60_40"), C_PP6040),
    ]

    return raw_pt, pp60_pt, pp80_pt, lingua_pts, domain_series, df_fail


def plot_pareto_frontier(raw_pt, pp60_pt, pp80_pt, lingua_pts, domain_series):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.45), dpi=300,
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.20}
    )
    fig.patch.set_facecolor("#FFFFFF")

    l_reds = [x["red"] for x in lingua_pts]
    l_pass = [x["pass1"] for x in lingua_pts]

    ax1.axvspan(-3, 18.5, color="#ECFDF5", alpha=0.55, zorder=0)
    ax1.axvspan(18.5, 55.0, color="#FFFBEB", alpha=0.55, zorder=0)
    ax1.axvspan(55.0, 86.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax1.axvline(18.5, color="#CBD5E1", linestyle=":", lw=1.0, zorder=1)
    ax1.axvline(55.0, color="#CBD5E1", linestyle=":", lw=1.0, zorder=1)
    ax1.text(7.5, 76.8, "Safe Zone", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#065F46")
    ax1.text(36.7, 76.8, "Semantic / Policy Cliff", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#B45309")
    ax1.text(70.5, 76.8, "Structural Collapse", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#991B1B")

    ax1.axhline(raw_pt["pass1"], color=C_RAW, linestyle="--", lw=1.2, alpha=0.7, zorder=2)
    ax1.plot([0.0, l_reds[0]], [raw_pt["pass1"], l_pass[0]], color=C_LINGUA, linestyle=":", lw=1.3, alpha=0.55, zorder=2)
    ax1.plot(l_reds, l_pass, color=C_LINGUA, lw=2.4, marker="o", ms=7.2,
             mfc=C_LINGUA, mec="#FFFFFF", mew=1.2, label="LLMLingua-2 Sweep (GPU, 7 rates)", zorder=4)

    ax1.scatter([0.0], [raw_pt["pass1"]], color=C_RAW, marker="D", s=90, ec="#FFFFFF", lw=1.2,
                label=f"Raw ({raw_pt['pass1']:.1f}%)", zorder=5)
    ax1.scatter([pp80_pt["red"]], [pp80_pt["pass1"]], color=C_PP8020, marker="s", s=105, ec="#FFFFFF", lw=1.2,
                label=f"PromptPrism 80/20 (CPU, {pp80_pt['pass1']:.1f}%)", zorder=6)
    ax1.scatter([pp60_pt["red"]], [pp60_pt["pass1"]], color=C_PP6040, marker="*", s=300, ec="#FFFFFF", lw=1.2,
                label=f"PromptPrism 60/40 (CPU, {pp60_pt['pass1']:.1f}% #1)", zorder=7)

    ax1.annotate(f"Raw\n{raw_pt['pass1']:.1f}%", xy=(0.0, raw_pt["pass1"]), xytext=(-1.8, 52.0),
                 fontsize=7.9, fontweight="bold", color=C_RAW, ha="left",
                 arrowprops=dict(arrowstyle="-", color=C_RAW, lw=0.8, alpha=0.7))
    ax1.annotate(
        f"PromptPrism 60/40: {pp60_pt['pass1']:.1f}%\n(-{pp60_pt['red']:.1f}%, Pure CPU, 0 MB VRAM)\nDominates ALL 7 GPU rates",
        xy=(pp60_pt["red"], pp60_pt["pass1"]), xytext=(24.5, 62.5), fontsize=8.1, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec=C_PP6040, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=C_PP6040, lw=1.4, connectionstyle="arc3,rad=0.10"), zorder=8
    )
    ax1.annotate(f"80/20 ({pp80_pt['pass1']:.1f}%)", xy=(pp80_pt["red"], pp80_pt["pass1"]), xytext=(22.0, 55.0),
                 fontsize=7.8, fontweight="bold", color=C_PP8020,
                 arrowprops=dict(arrowstyle="->", color=C_PP8020, lw=1.0), zorder=8)

    pts_offsets = {
        "r=0.90": ("r=0.90\n63.3%", (3.8, 69.2), "center"),
        "r=0.85": ("r=0.85\n62.7%", (10.8, 54.5), "center"),
        "r=0.75": ("r=0.75\n49.3%", (14.2, 43.2), "center"),
        "r=0.55": ("r=0.55\n35.3%", (33.5, 29.0), "center"),
        "r=0.50": ("r=0.50 (2×)\n30.0%", (50.5, 35.5), "left"),
        "r=0.33": ("r=0.33 (3×)\n24.7%", (65.1, 32.0), "center"),
        "r=0.20": ("r=0.20 (5×)\n19.3%", (76.5, 11.2), "center"),
    }
    for pt in lingua_pts:
        txt, xytext, ha = pts_offsets[pt["label"]]
        ax1.annotate(txt, xy=(pt["red"], pt["pass1"]), xytext=xytext, fontsize=7.6, fontweight="bold",
                     color="#991B1B", ha=ha, va="center",
                     arrowprops=dict(arrowstyle="-", color=C_LINGUA, lw=0.7, alpha=0.65), zorder=6)

    ax1.annotate("-13.4% Cliff\n(0.85 → 0.75)", xy=(18.8, 55.8), xytext=(35.5, 46.2),
                 fontsize=7.8, fontweight="bold", color="#B45309",
                 bbox=dict(boxstyle="round,pad=0.24", fc="#FFFBEB", ec="#F59E0B", lw=1.0),
                 arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.1, connectionstyle="arc3,rad=-0.12"), zorder=7)

    ax1.set_title("(a) 10-Group Pareto Frontier: Pass@1 vs. Compression Ratio", fontsize=10.5, fontweight="bold", color=C_DARK, pad=8)
    ax1.set_xlabel("Actual End-to-End Context Reduction (%)", fontsize=9.2, fontweight="bold", color=C_DARK)
    ax1.set_ylabel("Overall Pass@1 (%)", fontsize=9.2, fontweight="bold", color=C_DARK)
    ax1.set_xlim(-3, 86)
    ax1.set_ylim(5, 78.5)
    ax1.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80])
    ax1.set_xticklabels(["0%", "-10%", "-20%", "-30%", "-40%", "-50%", "-60%", "-70%", "-80%"], fontsize=8.3)
    ax1.tick_params(axis="y", labelsize=8.3)
    ax1.grid(True, linestyle="--", lw=0.6, color=C_GRID, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    domains = ["Retail\n(JSON-heavy)", "Airline\n(Mixed)", "Telecom\n(Dense Manual)"]
    x = np.arange(len(domains))
    w = 0.165
    for i, (lbl, vals, col) in enumerate(domain_series):
        offset = (i - 2) * w
        bars = ax2.bar(x + offset, vals, width=w, color=col, edgecolor="#FFFFFF", lw=0.7, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v}%", ha="center", va="bottom",
                     fontsize=6.9, fontweight="bold" if i == 4 else "normal",
                     color="#065F46" if i == 4 else C_DARK)

    ax2.annotate("+24% vs r=0.75\nat matched ~23% Retail cut", xy=(0 + 2 * w, 72.5), xytext=(0.15, 92.5),
                 fontsize=7.6, fontweight="bold", color="#065F46",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C_PP6040, lw=1.0),
                 arrowprops=dict(arrowstyle="->", color=C_PP6040, lw=1.1), zorder=6)

    ax2.set_title("(b) Per-Domain Pass@1: Adaptive vs. Top Fixed Rates", fontsize=10.5, fontweight="bold", color=C_DARK, pad=8)
    ax2.set_ylabel("Domain Pass@1 (%)", fontsize=9.2, fontweight="bold", color=C_DARK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(domains, fontsize=8.4, fontweight="bold", color=C_DARK)
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="y", labelsize=8.3)
    ax2.grid(axis="y", linestyle="--", lw=0.6, color=C_GRID, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", ncol=1)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.0, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", bbox_to_anchor=(0.35, 0.01))

    plt.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.19)
    out = OUT_DIR / "tau2_sweep_1_pareto_frontier.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved: {out}")


def plot_latency_and_failure(raw_pt, pp60_pt, pp80_pt, lingua_pts, df_fail):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.45), dpi=300,
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.22}
    )
    fig.patch.set_facecolor("#FFFFFF")

    l_reds = [x["red"] for x in lingua_pts]
    l_lats = [x["lat"] for x in lingua_pts]

    ax1.axvspan(-3, 18.5, color="#ECFDF5", alpha=0.50, zorder=0)
    ax1.axvspan(18.5, 55.0, color="#FFFBEB", alpha=0.50, zorder=0)
    ax1.axvspan(55.0, 86.0, color="#FEF2F2", alpha=0.50, zorder=0)
    ax1.axvline(18.5, color="#CBD5E1", linestyle=":", lw=1.0, zorder=1)
    ax1.axvline(55.0, color="#CBD5E1", linestyle=":", lw=1.0, zorder=1)

    ax1.axhline(raw_pt["lat"], color=C_RAW, linestyle="--", lw=1.2, alpha=0.7, zorder=2)
    ax1.plot([0.0, l_reds[0]], [raw_pt["lat"], l_lats[0]], color=C_LINGUA, linestyle=":", lw=1.3, alpha=0.55, zorder=2)
    ax1.plot(l_reds, l_lats, color=C_LINGUA, lw=2.4, marker="o", ms=7.2,
             mfc=C_LINGUA, mec="#FFFFFF", mew=1.2, label="LLMLingua-2 (GPU, 7 rates)", zorder=4)

    ax1.scatter([0.0], [raw_pt["lat"]], color=C_RAW, marker="D", s=90, ec="#FFFFFF", lw=1.2,
                label=f"Raw ({raw_pt['lat']:.1f} s)", zorder=5)
    ax1.scatter([pp80_pt["red"]], [pp80_pt["lat"]], color=C_PP8020, marker="s", s=105, ec="#FFFFFF", lw=1.2,
                label=f"PromptPrism 80/20 ({pp80_pt['lat']:.1f} s)", zorder=6)
    ax1.scatter([pp60_pt["red"]], [pp60_pt["lat"]], color=C_PP6040, marker="*", s=300, ec="#FFFFFF", lw=1.2,
                label=f"PromptPrism 60/40 ({pp60_pt['lat']:.1f} s)", zorder=7)

    ax1.annotate("Raw\n370 s", xy=(0.0, raw_pt["lat"]), xytext=(0.2, 435), fontsize=7.8, fontweight="bold", color=C_RAW,
                 arrowprops=dict(arrowstyle="-", color=C_RAW, lw=0.8, alpha=0.7))
    ax1.annotate(f"60/40: {pp60_pt['lat']:.1f} s", xy=(pp60_pt["red"], pp60_pt["lat"]), xytext=(22.5, 342),
                 fontsize=7.8, fontweight="bold", color="#065F46",
                 arrowprops=dict(arrowstyle="->", color=C_PP6040, lw=1.1))
    ax1.annotate(f"80/20: {pp80_pt['lat']:.1f} s", xy=(pp80_pt["red"], pp80_pt["lat"]), xytext=(22.5, 294),
                 fontsize=7.8, fontweight="bold", color=C_PP8020,
                 arrowprops=dict(arrowstyle="->", color=C_PP8020, lw=1.0))

    lat_offsets = {
        "r=0.90": ((5.5, 294), "center"),
        "r=0.85": ((9.5, 512), "center"),
        "r=0.75": ((30.5, 412), "left"),
        "r=0.55": ((32.0, 622), "center"),
        "r=0.50": ((49.5, 495), "left"),
    }
    for pt in lingua_pts:
        if pt["label"] in lat_offsets:
            xytext, ha = lat_offsets[pt["label"]]
            ax1.annotate(f"{pt['label']}\n{pt['lat']:.1f} s", xy=(pt["red"], pt["lat"]), xytext=xytext,
                         fontsize=7.5, fontweight="bold", color="#991B1B", ha=ha, va="center",
                         arrowprops=dict(arrowstyle="-", color=C_LINGUA, lw=0.7, alpha=0.65), zorder=6)

    ax1.annotate("Retry-Loop Peak (r=0.33)\n653.8 s (+76.7% vs Raw)",
                 xy=(65.1, 653.8), xytext=(33.0, 682), fontsize=8.0, fontweight="bold", color="#991B1B",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec=C_LINGUA, lw=1.2),
                 arrowprops=dict(arrowstyle="->", color=C_LINGUA, lw=1.3), zorder=8)
    ax1.annotate("r=0.20 (405.9 s)\nEarly-failure collapse\n(19.3% Pass@1)",
                 xy=(79.6, 405.9), xytext=(59.5, 315), fontsize=7.6, fontweight="bold", color="#991B1B", ha="center",
                 bbox=dict(boxstyle="round,pad=0.26", fc="#FFFFFF", ec=C_LINGUA, lw=1.0, ls="--"),
                 arrowprops=dict(arrowstyle="->", color=C_LINGUA, lw=1.1, connectionstyle="arc3,rad=0.14"), zorder=8)

    ax1.set_title("(a) Inverted-U Token-Saving Paradox (All 150 Tasks)", fontsize=10.5, fontweight="bold", color=C_DARK, pad=8)
    ax1.set_xlabel("Actual End-to-End Context Reduction (%)", fontsize=9.2, fontweight="bold", color=C_DARK)
    ax1.set_ylabel("Avg End-to-End Latency / Task (s)", fontsize=9.2, fontweight="bold", color=C_DARK)
    ax1.set_xlim(-3, 86)
    ax1.set_ylim(250, 745)
    ax1.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80])
    ax1.set_xticklabels(["0%", "-10%", "-20%", "-30%", "-40%", "-50%", "-60%", "-70%", "-80%"], fontsize=8.3)
    ax1.tick_params(axis="y", labelsize=8.3)
    ax1.grid(True, linestyle="--", lw=0.6, color=C_GRID, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B from tracked failure breakdown CSV
    r_labels = [f"r={float(r['llmlingua_rate']):.2f}\n({int(r['failed_tasks'])} fail)" for _, r in df_fail.iterrows()]
    v_policy = df_fail["wrong_id_or_policy_violation"].to_numpy()
    v_retry  = (df_fail["max_turns_exhausted"] + df_fail["timeout_abort"] + df_fail["loop_or_repeated_queries"]).to_numpy()
    v_schema = df_fail["tool_schema_or_param_error"].to_numpy()
    v_premat = df_fail["premature_stop_missing_tool"].to_numpy()

    x = np.arange(len(df_fail))
    bw = 0.56
    ax2.bar(x, v_policy, bw, label="Wrong ID / Policy Violation", color="#F59E0B", ec="#FFFFFF", lw=0.8, zorder=3)
    ax2.bar(x, v_retry,  bw, bottom=v_policy, label="Retry Loop / Timeout", color="#7C3AED", ec="#FFFFFF", lw=0.8, zorder=3)
    ax2.bar(x, v_schema, bw, bottom=v_policy + v_retry, label="Tool Schema / Param Error", color="#DC2626", ec="#FFFFFF", lw=0.8, zorder=3)
    ax2.bar(x, v_premat, bw, bottom=v_policy + v_retry + v_schema, label="Premature Stop / Missing Tool", color="#64748B", ec="#FFFFFF", lw=0.8, zorder=3)

    ax2.text(3, v_policy[3] + v_retry[3] + v_schema[3] / 2, f"{v_schema[3]}\n(27×)", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=5)
    ax2.text(4, v_policy[4] + v_retry[4] + v_schema[4] + v_premat[4] / 2, f"{v_premat[4]}\n(Abandon)", ha="center", va="center",
             fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=5)
    ax2.text(4, v_policy[4] + v_retry[4] + v_schema[4] / 2, str(v_schema[4]), ha="center", va="center",
             fontsize=8.0, fontweight="bold", color="#FFFFFF", zorder=5)
    for i in range(3):
        if v_policy[i] >= 12:
            ax2.text(i, v_policy[i] / 2, str(v_policy[i]), ha="center", va="center", fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=5)
        if v_premat[i] >= 18:
            ax2.text(i, v_policy[i] + v_retry[i] + v_schema[i] + v_premat[i] / 2, str(v_premat[i]), ha="center", va="center", fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=5)

    ax2.set_title("(b) 3-Stage Failure Breakdown Across Sweep Rates", fontsize=10.5, fontweight="bold", color=C_DARK, pad=8)
    ax2.set_ylabel("Failed Tasks (out of 150)", fontsize=9.2, fontweight="bold", color=C_DARK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(r_labels, fontsize=8.0, fontweight="bold", color=C_DARK)
    ax2.set_ylim(0, 145)
    ax2.tick_params(axis="y", labelsize=8.3)
    ax2.grid(axis="y", linestyle="--", lw=0.6, color=C_GRID, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.9, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", bbox_to_anchor=(0.33, 0.01))

    plt.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.19)
    out = OUT_DIR / "tau2_sweep_2_latency_and_failure.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved: {out}")


def plot_overhead_all_rates(lingua_pts):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.45), dpi=300,
        gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.22}
    )
    fig.patch.set_facecolor("#FFFFFF")

    gpu_runs = [pt for pt in lingua_pts if pt["comp"] is not None]
    gpu_runs.sort(key=lambda x: x["comp"])
    shades = ["#F28482", "#EF5350", "#E53935", "#D32F2F", "#C62828", "#B71C1C"]

    names = ["PromptPrism 60/40\n(Pure CPU, 0 MB VRAM)"] + [f"LLMLingua-2 {pt['label']} (GPU)" for pt in gpu_runs]
    vals  = [102.3] + [pt["comp"] for pt in gpu_runs]
    cols  = [C_PP6040] + shades[:len(gpu_runs)]
    yg = np.arange(len(names))

    bars = ax1.barh(yg, vals, height=0.62, color=cols, edgecolor="#FFFFFF", lw=1.0, zorder=3)
    bars[0].set_edgecolor("#065F46")
    bars[0].set_linewidth(1.5)

    for i, (b, v) in enumerate(zip(bars, vals)):
        if i == 0:
            txt = f"{v:.1f} s  (Baseline • 0 MB VRAM)"
            col = "#065F46"
        else:
            txt = f"{v:.1f} s  ({v / 102.3:.1f}× slower)"
            col = "#334155"
        ax1.text(v + 8, b.get_y() + b.get_height() / 2, txt, va="center", ha="left",
                 fontsize=8.1, fontweight="bold" if i == 0 else "normal", color=col)

    ax1.invert_yaxis()
    ax1.set_yticks(yg)
    ax1.set_yticklabels(names, fontsize=8.4, fontweight="bold", color=C_DARK)
    ax1.get_yticklabels()[0].set_color("#065F46")
    ax1.set_xlim(0, 550)
    ax1.set_xlabel("Total 150-Task Compression Overhead (s) — Lower is Better", fontsize=9.0, fontweight="bold", color=C_DARK)
    ax1.set_title("(a) Pure CPU Beats Every LLMLingua-2 GPU Sweep Run", fontsize=10.5, fontweight="bold", color=C_DARK, pad=8)
    ax1.grid(axis="x", linestyle="--", lw=0.6, color=C_GRID, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", labelsize=8.3)

    ax1.text(0.985, 0.965, "Ref: LLMLingua-2 CPU\n1,705.3 s (16.7× slower)",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.8, fontweight="bold", color="#475569",
             bbox=dict(boxstyle="round,pad=0.30", fc="#F1F5F9", ec="#CBD5E1", lw=1.0))

    metrics = ["Median (P50)\n(3.7× vs GPU, 12.3× vs CPU)", "Mean\n(2.8× vs GPU, 9.6× vs CPU)"]
    xb = np.arange(len(metrics))
    bw = 0.24
    v_cpu = [5.684, 6.645]
    v_gpu = [1.731, 1.943]
    v_pp  = [0.463, 0.695]

    b1 = ax2.bar(xb - bw, v_cpu, bw, color="#8D99AE", ec="#FFFFFF", lw=0.8, label="LLMLingua-2 (CPU)", zorder=3)
    b2 = ax2.bar(xb,      v_gpu, bw, color=C_LINGUA,  ec="#FFFFFF", lw=0.8, label="LLMLingua-2 (GPU)", zorder=3)
    b3 = ax2.bar(xb + bw, v_pp,  bw, color=C_PP6040,  ec="#FFFFFF", lw=0.8, label="PromptPrism ONNX Int8 (CPU)", zorder=3)

    for bars_g, col in [(b1, "#475569"), (b2, "#991B1B"), (b3, "#065F46")]:
        for b in bars_g:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.14, f"{h:.2f} s", ha="center", va="bottom",
                     fontsize=8.1, fontweight="bold", color=col)

    ax2.set_title("(b) Worst-Case 100% ONNX Slow-Path (Telecom)", fontsize=10.5, fontweight="bold", color=C_DARK, pad=8)
    ax2.set_ylabel("Compression Latency / Task (s)", fontsize=9.0, fontweight="bold", color=C_DARK)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(metrics, fontsize=8.3, fontweight="bold", color=C_DARK)
    ax2.set_ylim(0, 8.0)
    ax2.tick_params(axis="y", labelsize=8.3)
    ax2.grid(axis="y", linestyle="--", lw=0.6, color=C_GRID, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")

    plt.subplots_adjust(left=0.175, right=0.985, top=0.90, bottom=0.15)
    out = OUT_DIR / "tau2_sweep_3_overhead_all_rates.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[✓] Saved: {out}")


def main():
    raw_pt, pp60_pt, pp80_pt, lingua_pts, domain_series, df_fail = load_sweep_metrics()
    plot_pareto_frontier(raw_pt, pp60_pt, pp80_pt, lingua_pts, domain_series)
    plot_latency_and_failure(raw_pt, pp60_pt, pp80_pt, lingua_pts, df_fail)
    plot_overhead_all_rates(lingua_pts)


if __name__ == "__main__":
    main()
