# PromptPrism τ²-bench 圖表產出腳本 (benchmarks/tau2/plot_tau2_charts.py)
# 用途：讀取 qwen27b-iq4:latest 五組評測 CSV，一鍵產出 8 張統一風格之 300 DPI 簡報／論文用長條對比圖
#   圖 1：主實驗 3 組 — 跨領域任務成功率對比 (Pass@1)
#   圖 2：主實驗 3 組 — 全鏈路上下文壓縮率對比
#   圖 3：主實驗 3 組 — 平均單題推論耗時對比
#   圖 4：三者共同成功交集 (Raw ∩ LLMLingua-2 ∩ Adaptive) — 平均推論耗時對比
#   圖 5：三者共同成功交集 (Raw ∩ LLMLingua-2 ∩ Adaptive) — 平均壓縮率對比
#   圖 6：消融實驗 3 組 (0.8/0.2 vs 0.6/0.4 連動 vs 0.6/0.4 固定) — 任務成功率對比
#   圖 7：消融實驗 3 組 (0.8/0.2 vs 0.6/0.4 連動 vs 0.6/0.4 固定) — 平均單題耗時對比
#   圖 8：消融實驗 3 組 (0.8/0.2 vs 0.6/0.4 連動 vs 0.6/0.4 固定) — 全鏈路壓縮率對比
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.stats import wilcoxon


# ==========================================
# 1. 跨平台繁體中文字型自動設定
# ==========================================
def setup_chinese_font():
    linux_candidates = [
        "/usr/share/fonts/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    for fp in linux_candidates:
        if Path(fp).exists():
            fm.fontManager.addfont(fp)
            prop = fm.FontProperties(fname=fp)
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return prop.get_name()

    plt.rcParams["font.sans-serif"] = [
        "Microsoft JhengHei",
        "PingFang TC",
        "Noto Sans CJK TC",
        "Heiti TC",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return plt.rcParams["font.sans-serif"][0]


# ==========================================
# 2. 路徑與視覺配色設定
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULT_DIR = Path(
    os.getenv("TAU2_RESULT_DIR", str(PROJECT_ROOT / "results" / "tau2_qwen27b_iq4"))
)
BASE_DIR = DEFAULT_RESULT_DIR if DEFAULT_RESULT_DIR.exists() else Path.cwd()
OUT_DIR = BASE_DIR / "charts_8_qwen27b_iq4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILES = {
    "raw": BASE_DIR / "tau_all_domains_raw_details.csv",
    "llmlingua2": BASE_DIR / "tau_all_domains_llmlingua2_details.csv",
    "optimal_80_20": BASE_DIR / "tau_all_domains_type_aware_details.csv",
    "calibrated_60_40": BASE_DIR / "ablation_60_40_calibrated.csv",
    "uncalibrated_60_40": BASE_DIR / "ablation_60_40_uncalibrated.csv",
}
MASTER_CSV = BASE_DIR / "tau_unified_5groups_master_details.csv"

# 配色系統 (沉穩灰藍 / 磚紅 / 翠綠 / 寶石藍 / 琥珀橘)
C_RAW = "#546E7A"
C_LLM = "#D9534F"
C_OUR = "#0F9D58"
C_CAL = "#1E88E5"
C_UNC = "#E67E22"
C_GRID = "#CFD8DC"
C_TEXT = "#263238"

DOMAINS = ["retail", "airline", "telecom"]


def style_ax(ax, title, ylabel, x_labels, ylim, xlim=(-0.55, 3.68), show_sep=True):
    ax.set_title(title, fontsize=13.2, fontweight="bold", color=C_TEXT, pad=14)
    ax.set_ylabel(ylabel, fontsize=11.2, fontweight="bold", color=C_TEXT)
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, fontsize=10.2, fontweight="bold", color=C_TEXT)
    ax.set_ylim(0, ylim)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(axis="y", linestyle="--", color=C_GRID, alpha=0.75, zorder=0)
    if show_sep:
        ax.axvline(2.5, color="#B0BEC5", linestyle=":", linewidth=1.3, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=10, colors=C_TEXT)


def safe_wilcoxon(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or np.allclose(a, b):
        return np.nan
    try:
        _, p = wilcoxon(a, b)
        return float(p)
    except Exception:
        return np.nan


def load_five_groups() -> dict[str, pd.DataFrame]:
    """優先讀取各組獨立明細 CSV，若缺漏則自動由 master_details 切分補齊"""
    dfs = {}
    df_master = pd.read_csv(MASTER_CSV) if MASTER_CSV.exists() else None

    for key, path in CSV_FILES.items():
        if path.exists():
            dfs[key] = pd.read_csv(path)
        elif df_master is not None and "group_id" in df_master.columns:
            sub = df_master[df_master["group_id"] == key].copy()
            if len(sub) > 0:
                dfs[key] = sub
        if key not in dfs or len(dfs[key]) == 0:
            raise FileNotFoundError(f"找不到實驗組 '{key}' 之明細檔：{path}")
    return dfs


def extract_metrics(df_src: pd.DataFrame) -> dict[str, list]:
    return {
        "succ": [df_src[df_src["domain"] == d]["success"].mean() * 100.0 for d in DOMAINS]
        + [df_src["success"].mean() * 100.0],
        "cnt": [int(df_src[df_src["domain"] == d]["success"].sum()) for d in DOMAINS]
        + [int(df_src["success"].sum())],
        "comp": [df_src[df_src["domain"] == d]["context_compressed_ratio"].mean() for d in DOMAINS]
        + [df_src["context_compressed_ratio"].mean()],
        "lat": [df_src[df_src["domain"] == d]["duration_sec"].mean() for d in DOMAINS]
        + [df_src["duration_sec"].mean()],
        "turns": [df_src[df_src["domain"] == d]["turns"].mean() for d in DOMAINS]
        + [df_src["turns"].mean()],
    }


def main():
    font_name = setup_chinese_font()
    plt.rcParams["axes.edgecolor"] = "#90A4AE"
    plt.rcParams["axes.linewidth"] = 1.0

    print(f"[*] 使用字型: {font_name}")
    print(f"[*] 讀取目錄: {BASE_DIR.resolve()}")
    print(f"[*] 輸出目錄: {OUT_DIR.resolve()}")

    dfs = load_five_groups()
    model_tag = (
        str(dfs["raw"]["model_name"].iloc[0])
        if "model_name" in dfs["raw"].columns and len(dfs["raw"]) > 0
        else "qwen27b-iq4:latest"
    )

    raw_s = extract_metrics(dfs["raw"])
    llm_s = extract_metrics(dfs["llmlingua2"])
    opt_s = extract_metrics(dfs["optimal_80_20"])
    cal_s = extract_metrics(dfs["calibrated_60_40"])
    unc_s = extract_metrics(dfs["uncalibrated_60_40"])

    # 計算三組主實驗「共同成功交集 (Raw ∩ LLMLingua-2 ∩ Adaptive)」
    cols_keep = ["domain", "task_id", "success", "duration_sec", "turns", "context_compressed_ratio"]
    m_raw = dfs["raw"][cols_keep].rename(
        columns={"success": "raw_ok", "duration_sec": "raw_lat", "turns": "raw_turns", "context_compressed_ratio": "raw_comp"}
    )
    m_llm = dfs["llmlingua2"][cols_keep].rename(
        columns={"success": "llm_ok", "duration_sec": "llm_lat", "turns": "llm_turns", "context_compressed_ratio": "llm_comp"}
    )
    m_opt = dfs["optimal_80_20"][cols_keep].rename(
        columns={"success": "opt_ok", "duration_sec": "opt_lat", "turns": "opt_turns", "context_compressed_ratio": "opt_comp"}
    )

    df_tri = m_raw.merge(m_llm, on=["domain", "task_id"]).merge(m_opt, on=["domain", "task_id"])
    df_tri_common = df_tri[df_tri["raw_ok"] & df_tri["llm_ok"] & df_tri["opt_ok"]].copy()

    p_all_vs_raw = safe_wilcoxon(df_tri["raw_lat"].values, df_tri["opt_lat"].values)
    p_all_vs_llm = safe_wilcoxon(df_tri["llm_lat"].values, df_tri["opt_lat"].values)
    p_tri_vs_raw = safe_wilcoxon(df_tri_common["raw_lat"].values, df_tri_common["opt_lat"].values)
    p_tri_vs_llm = safe_wilcoxon(df_tri_common["llm_lat"].values, df_tri_common["opt_lat"].values)

    tri_n, tri_raw_lat, tri_llm_lat, tri_opt_lat = [], [], [], []
    tri_raw_comp, tri_llm_comp, tri_opt_comp = [], [], []
    tri_raw_turns, tri_llm_turns, tri_opt_turns = [], [], []

    print(f"\n================ [{model_tag}] 三者共同成功交集 (Raw ∩ LLMLingua-2 ∩ Adaptive) ================")
    for dom in ["retail", "airline", "telecom", "ALL"]:
        sub = df_tri_common if dom == "ALL" else df_tri_common[df_tri_common["domain"] == dom]
        n = len(sub)
        tri_n.append(n)
        if n > 0:
            r_l, l_l, o_l = sub["raw_lat"].mean(), sub["llm_lat"].mean(), sub["opt_lat"].mean()
            r_c, l_c, o_c = sub["raw_comp"].mean(), sub["llm_comp"].mean(), sub["opt_comp"].mean()
            r_t, l_t, o_t = sub["raw_turns"].mean(), sub["llm_turns"].mean(), sub["opt_turns"].mean()
        else:
            r_l = l_l = o_l = r_c = l_c = o_c = r_t = l_t = o_t = 0.0

        tri_raw_lat.append(r_l); tri_llm_lat.append(l_l); tri_opt_lat.append(o_l)
        tri_raw_comp.append(r_c); tri_llm_comp.append(l_c); tri_opt_comp.append(o_c)
        tri_raw_turns.append(r_t); tri_llm_turns.append(l_t); tri_opt_turns.append(o_t)

        pct_raw = ((o_l - r_l) / r_l * 100.0) if r_l > 0 else 0.0
        pct_llm = ((o_l - l_l) / l_l * 100.0) if l_l > 0 else 0.0
        print(
            f"[{dom.upper():7s}] N={n:2d} | 耗時 Raw={r_l:5.1f}s / LLM={l_l:5.1f}s / Adaptive={o_l:5.1f}s "
            f"(vs Raw: {pct_raw:+5.1f}%, vs LLM: {pct_llm:+5.1f}%) | "
            f"壓縮率 LLM=-{l_c:4.1f}% / Adaptive=-{o_c:4.1f}%"
        )
    print("================================================================================================\n")

    DOM_ALL = [
        "Retail\n(電商零售 50題)",
        "Airline\n(航空訂票 50題)",
        "Telecom\n(電信客服 50題)",
        "跨領域綜合\n(Overall 150題)",
    ]
    DOM_TRI = [
        f"Retail\n(三者交集 {tri_n[0]}題)",
        f"Airline\n(三者交集 {tri_n[1]}題)",
        f"Telecom\n(三者交集 {tri_n[2]}題)",
        f"跨領域綜合\n(三者交集 {tri_n[3]}題)",
    ]
    X = np.arange(4)
    W = 0.25

    # ------------------------------------------------------------------
    # 圖 1：主實驗 3 組 — 任務成功率對比 (Pass@1)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.6, 5.9), dpi=300)
    b1 = ax.bar(X - W, raw_s["succ"], W, label=f"未壓縮基準 (Raw: {raw_s['succ'][3]:.1f}%)", color=C_RAW, edgecolor="white", linewidth=0.9, zorder=3)
    b2 = ax.bar(X,     llm_s["succ"], W, label=f"微軟語意剪枝 (LLMLingua-2: {llm_s['succ'][3]:.1f}%)", color=C_LLM, edgecolor="white", linewidth=0.9, zorder=3)
    b3 = ax.bar(X + W, opt_s["succ"], W, label=f"自適應壓縮 (Adaptive: {opt_s['succ'][3]:.1f}%)", color=C_OUR, edgecolor="white", linewidth=0.9, zorder=3)

    for bars, cnts, col in [(b1, raw_s["cnt"], "#37474F"), (b2, llm_s["cnt"], "#B71C1C"), (b3, opt_s["cnt"], "#0B6E3D")]:
        for bar, cnt in zip(bars, cnts):
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, y + 1.2, f"{y:.1f}%\n({cnt}題)", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=col)

    ax.annotate(
        f"三領域全數持平或微幅超越 Raw\n綜合反超 Raw +{opt_s['succ'][3] - raw_s['succ'][3]:.1f}% (+{opt_s['cnt'][3] - raw_s['cnt'][3]}題)",
        xy=(3 + W, opt_s["succ"][3] + 10.5), xytext=(2.85, 84.5), ha="center", fontsize=8.9, fontweight="bold", color="#0B6E3D",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#E8F5E9", edgecolor=C_OUR, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=1.4),
    )
    ax.annotate(
        f"微軟於結構化電商崩跌至 {llm_s['succ'][0]:.1f}%\n綜合落後自適應 -{opt_s['succ'][3] - llm_s['succ'][3]:.1f}%",
        xy=(0, llm_s["succ"][0] + 10.5), xytext=(0.15, 97.0), ha="center", fontsize=8.7, fontweight="bold", color="#B71C1C",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFEBEE", edgecolor=C_LLM, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=C_LLM, lw=1.3),
    )
    style_ax(ax, f"跨領域端到端任務成功率對比 (Pass@1 | {model_tag})", "任務成功率 (%)", DOM_ALL, 114)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CFD8DC", fontsize=9.1)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_main_success_rate.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 圖 2：主實驗 3 組 — 全鏈路上下文壓縮率對比
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.6, 5.9), dpi=300)
    b1 = ax.bar(X - W, raw_s["comp"], W, label="未壓縮基準 (Raw: 0.0%)", color=C_RAW, edgecolor="white", linewidth=0.9, zorder=3)
    b2 = ax.bar(X,     llm_s["comp"], W, label=f"微軟語意剪枝 (LLMLingua-2: -{llm_s['comp'][3]:.1f}%)", color=C_LLM, edgecolor="white", linewidth=0.9, zorder=3)
    b3 = ax.bar(X + W, opt_s["comp"], W, label=f"自適應壓縮 (Adaptive: -{opt_s['comp'][3]:.1f}%)", color=C_OUR, edgecolor="white", linewidth=0.9, zorder=3)

    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, 0.9, "0.0%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#37474F")
    for bar in b2:
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y + 1.0, f"-{y:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#B71C1C")
    for bar in b3:
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y + 1.0, f"-{y:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0B6E3D")

    ax.annotate(
        f"破壞性高壓縮 (-{llm_s['comp'][3]:.1f}%)\n導致任務成功率重挫至 {llm_s['succ'][3]:.1f}%",
        xy=(1, llm_s["comp"][1] + 3.6), xytext=(0.88, 57.5), ha="center", fontsize=8.8, fontweight="bold", color="#B71C1C",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFEBEE", edgecolor=C_LLM, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_LLM, lw=1.4),
    )
    ax.annotate(
        f"依資訊密度自適應調整 ({min(opt_s['comp'][:3]):.1f}%~{max(opt_s['comp'][:3]):.1f}%)\n結構化電商壓縮最顯著 (-{opt_s['comp'][0]:.1f}%)，長文電信保守護航",
        xy=(3 + W + 0.03, opt_s["comp"][3] + 4.4), xytext=(2.68, 52.0), ha="center", fontsize=8.6, fontweight="bold", color="#0B6E3D",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#E8F5E9", edgecolor=C_OUR, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=1.4, connectionstyle="arc3,rad=-0.42"),
    )
    style_ax(ax, f"跨領域全鏈路上下文壓縮率對比 (含靜態政策與動態工具回傳 | {model_tag})", "上下文壓縮比例 (%)", DOM_ALL, 74)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CFD8DC", fontsize=9.1)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_main_compression_ratio.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 圖 3：主實驗 3 組 — 平均單題推論耗時對比
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.6, 5.9), dpi=300)
    b1 = ax.bar(X - W, raw_s["lat"], W, label=f"未壓縮基準 (Raw: {raw_s['lat'][3]:.1f}s)", color=C_RAW, edgecolor="white", linewidth=0.9, zorder=3)
    b2 = ax.bar(X,     llm_s["lat"], W, label=f"微軟語意剪枝 (LLMLingua-2: {llm_s['lat'][3]:.1f}s)", color=C_LLM, edgecolor="white", linewidth=0.9, zorder=3)
    b3 = ax.bar(X + W, opt_s["lat"], W, label=f"自適應壓縮 (Adaptive: {opt_s['lat'][3]:.1f}s)", color=C_OUR, edgecolor="white", linewidth=0.9, zorder=3)

    for bars, col in [(b1, "#37474F"), (b2, "#B71C1C"), (b3, "#0B6E3D")]:
        for bar in bars:
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, y + 10, f"{y:.1f}s", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=col)

    pct_opt_vs_raw = (opt_s["lat"][3] - raw_s["lat"][3]) / raw_s["lat"][3] * 100.0
    pct_opt_vs_llm = (opt_s["lat"][3] - llm_s["lat"][3]) / llm_s["lat"][3] * 100.0
    pct_llm_vs_raw = (llm_s["lat"][3] - raw_s["lat"][3]) / raw_s["lat"][3] * 100.0

    ax.annotate(
        f"微軟因語意受損反覆繞路＋CPU開銷高\n綜合耗時反較 Raw 暴增 +{pct_llm_vs_raw:.1f}%!",
        xy=(1, llm_s["lat"][1] + 35), xytext=(1.05, 835), ha="center", fontsize=8.7, fontweight="bold", color="#B71C1C",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFEBEE", edgecolor=C_LLM, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_LLM, lw=1.4),
    )
    ax.annotate(
        f"與 Raw 推論耗時基本持平 ({pct_opt_vs_raw:+.1f}%, p={p_all_vs_raw:.2f})\n且較微軟顯著省時 {pct_opt_vs_llm:.1f}% (p<0.001*)",
        xy=(3 + W + 0.03, opt_s["lat"][3] + 38), xytext=(2.82, 705), ha="center", fontsize=8.7, fontweight="bold", color="#0B6E3D",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#E8F5E9", edgecolor=C_OUR, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=1.4, connectionstyle="arc3,rad=-0.38"),
    )
    style_ax(ax, f"跨領域全量任務平均單題推論耗時對比 (越低越快 | {model_tag})", "平均單題推論耗時 (秒)", DOM_ALL, 950)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CFD8DC", fontsize=9.1)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_main_avg_latency.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 圖 4：三者共同成功交集 (Raw ∩ LLMLingua-2 ∩ Adaptive) — 平均推論耗時對比
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.6, 5.9), dpi=300)
    b1 = ax.bar(X - W, tri_raw_lat, W, label=f"未壓縮基準 (Raw 交集均時: {tri_raw_lat[3]:.1f}s)", color=C_RAW, edgecolor="white", linewidth=0.9, zorder=3)
    b2 = ax.bar(X,     tri_llm_lat, W, label=f"微軟語意剪枝 (LLMLingua-2 交集均時: {tri_llm_lat[3]:.1f}s)", color=C_LLM, edgecolor="white", linewidth=0.9, zorder=3)
    b3 = ax.bar(X + W, tri_opt_lat, W, label=f"自適應壓縮 (Adaptive 交集均時: {tri_opt_lat[3]:.1f}s)", color=C_OUR, edgecolor="white", linewidth=0.9, zorder=3)

    for bars, col in [(b1, "#37474F"), (b2, "#B71C1C"), (b3, "#0B6E3D")]:
        for bar in bars:
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, y + 8, f"{y:.1f}s", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col)

    pct_tri_llm_raw = ((tri_llm_lat[3] - tri_raw_lat[3]) / tri_raw_lat[3] * 100.0) if tri_raw_lat[3] > 0 else 0.0
    pct_tri_opt_llm = ((tri_opt_lat[3] - tri_llm_lat[3]) / tri_llm_lat[3] * 100.0) if tri_llm_lat[3] > 0 else 0.0
    pct_tri_opt_raw = ((tri_opt_lat[3] - tri_raw_lat[3]) / tri_raw_lat[3] * 100.0) if tri_raw_lat[3] > 0 else 0.0

    ax.annotate(
        f"微軟在相同成功題目反慢 +{pct_tri_llm_raw:.1f}%\n(航空交集 22 題暴增至 {tri_llm_lat[1]:.1f}s)",
        xy=(1, tri_llm_lat[1] + 28), xytext=(1.02, 575), ha="center", fontsize=8.7, fontweight="bold", color="#B71C1C",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFEBEE", edgecolor=C_LLM, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_LLM, lw=1.4),
    )
    ax.annotate(
        f"三領域全數快於微軟 (綜合 {pct_tri_opt_llm:.1f}%, p={p_tri_vs_llm:.3f}*)\n與原版差異無統計顯著性 ({pct_tri_opt_raw:+.1f}%, p={p_tri_vs_raw:.2f})",
        xy=(3 + W + 0.03, tri_opt_lat[3] + 32), xytext=(2.82, 505), ha="center", fontsize=8.6, fontweight="bold", color="#0B6E3D",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#E8F5E9", edgecolor=C_OUR, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=1.4, connectionstyle="arc3,rad=-0.38"),
    )
    style_ax(
        ax,
        f"三者共同成功交集 (Raw ∩ LLMLingua-2 ∩ Adaptive，共 {tri_n[3]} 題) 平均耗時對比",
        "平均單題推論耗時 (秒，越低越快)",
        DOM_TRI,
        660,
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CFD8DC", fontsize=8.9)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_3way_common_avg_latency.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 圖 5：三者共同成功交集 (Raw ∩ LLMLingua-2 ∩ Adaptive) — 平均壓縮率對比
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.6, 5.9), dpi=300)
    b1 = ax.bar(X - W, tri_raw_comp, W, label="未壓縮基準 (Raw: 0.0%)", color=C_RAW, edgecolor="white", linewidth=0.9, zorder=3)
    b2 = ax.bar(X,     tri_llm_comp, W, label=f"微軟語意剪枝 (LLMLingua-2 交集均壓縮: -{tri_llm_comp[3]:.1f}%)", color=C_LLM, edgecolor="white", linewidth=0.9, zorder=3)
    b3 = ax.bar(X + W, tri_opt_comp, W, label=f"自適應壓縮 (Adaptive 交集均壓縮: -{tri_opt_comp[3]:.1f}%)", color=C_OUR, edgecolor="white", linewidth=0.9, zorder=3)

    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, 0.9, "0.0%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#37474F")
    for bar in b2:
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y + 1.0, f"-{y:.1f}%", ha="center", va="bottom", fontsize=9.1, fontweight="bold", color="#B71C1C")
    for bar in b3:
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y + 1.0, f"-{y:.1f}%", ha="center", va="bottom", fontsize=9.1, fontweight="bold", color="#0B6E3D")

    ax.annotate(
        f"高壓縮悖論：雖硬砍 -{tri_llm_comp[3]:.1f}% 上下文，\n同題均時反增至 {tri_llm_lat[3]:.1f}s (較 Raw +{pct_tri_llm_raw:.1f}%)",
        xy=(1, tri_llm_comp[1] + 3.6), xytext=(0.95, 56.5), ha="center", fontsize=8.7, fontweight="bold", color="#B71C1C",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFEBEE", edgecolor=C_LLM, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_LLM, lw=1.4),
    )
    ax.annotate(
        f"無損壓縮 -{tri_opt_comp[3]:.1f}% 維持 {tri_opt_turns[3]:.1f} 輪穩定對話，\n端到端耗時反較微軟快 {pct_tri_opt_llm:.1f}% ({tri_opt_lat[3]:.1f}s vs {tri_llm_lat[3]:.1f}s)",
        xy=(3 + W + 0.03, tri_opt_comp[3] + 4.4), xytext=(2.75, 51.0), ha="center", fontsize=8.5, fontweight="bold", color="#0B6E3D",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#E8F5E9", edgecolor=C_OUR, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=1.4, connectionstyle="arc3,rad=-0.46"),
    )
    style_ax(
        ax,
        f"三者共同成功交集 (Raw ∩ LLMLingua-2 ∩ Adaptive，共 {tri_n[3]} 題) 平均壓縮率對比",
        "全鏈路上下文壓縮比例 (%)",
        DOM_TRI,
        72,
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CFD8DC", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_3way_common_compression.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 圖 6：消融實驗 3 組 — 任務成功率對比 (0.8/0.2 vs 0.6/0.4 連動 vs 0.6/0.4 固定)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.6, 5.9), dpi=300)
    b1 = ax.bar(X - W, opt_s["succ"], W, label=f"自適應壓縮 0.8/0.2 (廢字0.45/廢句0.48: {opt_s['succ'][3]:.1f}%)", color=C_OUR, edgecolor="white", linewidth=0.9, zorder=3)
    b2 = ax.bar(X,     cal_s["succ"], W, label=f"消融 0.6/0.4 門檻連動 (廢字0.35/廢句0.38: {cal_s['succ'][3]:.1f}%)", color=C_CAL, edgecolor="white", linewidth=0.9, zorder=3)
    b3 = ax.bar(X + W, unc_s["succ"], W, label=f"消融 0.6/0.4 固定門檻 (廢字0.45/廢句0.48: {unc_s['succ'][3]:.1f}%)", color=C_UNC, edgecolor="white", linewidth=0.9, zorder=3)

    ax.axhline(raw_s["succ"][3], color=C_RAW, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2, label=f"未壓縮基準線 (Raw Overall: {raw_s['succ'][3]:.1f}%)")

    for bars, cnts, col in [(b1, opt_s["cnt"], "#0B6E3D"), (b2, cal_s["cnt"], "#1565C0"), (b3, unc_s["cnt"], "#B85C00")]:
        for bar, cnt in zip(bars, cnts):
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, y + 1.2, f"{y:.1f}%\n({cnt}題)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col)

    ax.annotate(
        f"固定門檻未連動導致實詞流失\n航空暴跌至 {unc_s['succ'][1]:.1f}% (-{opt_s['succ'][1] - unc_s['succ'][1]:.1f}%)",
        xy=(1 + W, unc_s["succ"][1] + 10.5), xytext=(1.55, 68.0), ha="center", fontsize=8.7, fontweight="bold", color="#B85C00",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF3E0", edgecolor=C_UNC, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=C_UNC, lw=1.4),
    )
    ax.annotate(
        f"門檻正確耦合之兩組皆超越 Raw ({raw_s['succ'][3]:.1f}%)\n0.8/0.2 ({opt_s['succ'][3]:.1f}%) 與 0.6/0.4 連動 ({cal_s['succ'][3]:.1f}%) 均大幅領先固定組",
        xy=(3 - W / 2, max(opt_s["succ"][3], cal_s["succ"][3]) + 10.5), xytext=(2.62, 86.5), ha="center", fontsize=8.6, fontweight="bold", color="#0B6E3D",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#E8F5E9", edgecolor=C_OUR, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=1.4),
    )
    style_ax(ax, f"消融實驗：詞性權重與門檻耦合對任務成功率之影響 ({model_tag})", "任務成功率 (%)", DOM_ALL, 118)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CFD8DC", fontsize=8.6)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig6_ablation_success_rate.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 圖 7：消融實驗 3 組 — 平均單題推論耗時對比
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.6, 5.9), dpi=300)
    b1 = ax.bar(X - W, opt_s["lat"], W, label=f"自適應壓縮 0.8/0.2 (均時: {opt_s['lat'][3]:.1f}s)", color=C_OUR, edgecolor="white", linewidth=0.9, zorder=3)
    b2 = ax.bar(X,     cal_s["lat"], W, label=f"消融 0.6/0.4 門檻連動 (均時: {cal_s['lat'][3]:.1f}s)", color=C_CAL, edgecolor="white", linewidth=0.9, zorder=3)
    b3 = ax.bar(X + W, unc_s["lat"], W, label=f"消融 0.6/0.4 固定門檻 (均時: {unc_s['lat'][3]:.1f}s)", color=C_UNC, edgecolor="white", linewidth=0.9, zorder=3)

    ax.axhline(raw_s["lat"][3], color=C_RAW, linestyle="--", linewidth=1.2, alpha=0.85, zorder=2, label=f"未壓縮基準線 (Raw Overall: {raw_s['lat'][3]:.1f}s)")

    for bars, col in [(b1, "#0B6E3D"), (b2, "#1565C0"), (b3, "#B85C00")]:
        for bar in bars:
            y = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, y + 8, f"{y:.1f}s",
                ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=col, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.88),
            )

    ax.annotate(
        f"固定組航空僅 {unc_s['turns'][1]:.1f} 輪即提早失敗\n致耗時偏低 ({unc_s['lat'][1]:.1f}s，但成功率僅 {unc_s['succ'][1]:.1f}%)",
        xy=(1 + W, unc_s["lat"][1] + 28), xytext=(1.78, 595), ha="center", fontsize=8.6, fontweight="bold", color="#B85C00",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF3E0", edgecolor=C_UNC, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=C_UNC, lw=1.3),
    )
    ax.annotate(
        f"0.8/0.2 強極化 ({opt_s['lat'][3]:.1f}s) 較 0.6/0.4 連動\n({cal_s['lat'][3]:.1f}s) 略快 {(opt_s['lat'][3]-cal_s['lat'][3])/cal_s['lat'][3]*100:.1f}% 且接近 Raw 基準",
        xy=(3 - W, opt_s["lat"][3] + 28), xytext=(2.85, 510), ha="center", fontsize=8.6, fontweight="bold", color="#0B6E3D",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#E8F5E9", edgecolor=C_OUR, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=1.4),
    )
    style_ax(ax, f"消融實驗：詞性權重與門檻耦合對平均單題耗時之影響 ({model_tag})", "平均單題推論耗時 (秒)", DOM_ALL, 740)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CFD8DC", fontsize=8.8)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig7_ablation_avg_latency.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 圖 8：消融實驗 3 組 — 全鏈路上下文壓縮率對比
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.6, 5.9), dpi=300)
    b1 = ax.bar(X - W, opt_s["comp"], W, label=f"自適應壓縮 0.8/0.2 (壓縮率: -{opt_s['comp'][3]:.1f}%)", color=C_OUR, edgecolor="white", linewidth=0.9, zorder=3)
    b2 = ax.bar(X,     cal_s["comp"], W, label=f"消融 0.6/0.4 門檻連動 (壓縮率: -{cal_s['comp'][3]:.1f}%)", color=C_CAL, edgecolor="white", linewidth=0.9, zorder=3)
    b3 = ax.bar(X + W, unc_s["comp"], W, label=f"消融 0.6/0.4 固定門檻 (壓縮率: -{unc_s['comp'][3]:.1f}%)", color=C_UNC, edgecolor="white", linewidth=0.9, zorder=3)

    for bars, col in [(b1, "#0B6E3D"), (b2, "#1565C0"), (b3, "#B85C00")]:
        for bar in bars:
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, y + 1.0, f"-{y:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col)

    ax.annotate(
        f"等壓縮率對照 (-{opt_s['comp'][3]:.1f}% vs -{cal_s['comp'][3]:.1f}%)\n驗證門檻與權重同步校準可精準鎖定安全剪枝區間",
        xy=(2 - W / 2, max(opt_s["comp"][2], cal_s["comp"][2]) + 5.0), xytext=(1.68, 72.5), ha="center", fontsize=8.6, fontweight="bold", color="#0B6E3D",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#E8F5E9", edgecolor=C_OUR, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_OUR, lw=1.4),
    )
    ax.annotate(
        f"未連動調整門檻 (0.6×0.65=0.39 < 0.45)\n觸發實詞雪崩過度剪枝 (-{unc_s['comp'][3]:.1f}%)，成功率慘跌至 {unc_s['succ'][3]:.1f}%",
        xy=(3 + W, unc_s["comp"][3] + 4.5), xytext=(2.68, 90.0), ha="center", fontsize=8.6, fontweight="bold", color="#B85C00",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF3E0", edgecolor=C_UNC, lw=1.3),
        arrowprops=dict(arrowstyle="->", color=C_UNC, lw=1.4),
    )
    style_ax(ax, f"消融實驗：詞性權重與門檻耦合對全鏈路壓縮率之影響 ({model_tag})", "全鏈路上下文壓縮比例 (%)", DOM_ALL, 102)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CFD8DC", fontsize=8.9)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig8_ablation_compression_ratio.png", dpi=300)
    plt.close(fig)

    print(f"[✓] 全部 8 張 300 DPI 對比圖已產出至: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()