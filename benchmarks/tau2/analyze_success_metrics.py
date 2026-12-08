"""
從既有評測 CSV 明細檔中，自動提煉：
1. 【表一】成功完成任務 (Success-Only) vs. 失敗任務 (Failure-Only) 輪次與耗時分流統計
2. 【表二】鎖定以「450題基準總表_raw (原始未壓縮表現)」為基準之共同成功題目交集 (Paired Intersection) 與額外攻克難題對照表
"""

import os
from pathlib import Path
import pandas as pd

# ==============================================================================
# 1. 評測資料夾與 CSV 路徑設定 (可透過環境變數 TAU2_RESULT_DIR 覆寫)
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = Path(
    os.getenv("TAU2_RESULT_DIR", str(PROJECT_ROOT / "results" / "tau2_qwen27b_iq4"))
)

CSV_SOURCES = {
    # 1：從 450 題總表讀取 Raw、LLMLingua-2 與早期 Type-Aware
    "450題基準總表": BASE_DIR / "Tua2_Bench_v2" / "tau_all_runs_master_details.csv",
    # 2：各組獨立跑完的 150 題明細檔
    "自適應_0.8_0.2(最佳)": BASE_DIR / "權重1.0_0.8_0.2_0.0僅自適應" / "tau_all_domains_type_aware_details.csv",
    "自適應_0.6_0.4(連動)": BASE_DIR / "權重1.0_0.6_0.4_0.2僅自適應_參數連動調整" / "tau_all_domains_type_aware_details.csv",
    "自適應_0.6_0.4(固定)": BASE_DIR / "權重1.0_0.6_0.4_0.2僅自適應_單參數調整" / "tau_all_domains_type_aware_details.csv",
    # 若目前「比對結果」資料夾下就有檔案，也會自動嘗試讀取
    "當前比對結果目錄": BASE_DIR / "比對結果" / "tau_all_runs_master_details.csv",
}

# ★ 強制鎖定表二交集基準為「未壓縮原始表現 (Raw)」
TARGET_REF_GROUP = "450題基準總表_raw"


def load_all_datasets() -> pd.DataFrame:
    frames = []
    for label, path in CSV_SOURCES.items():
        if not path.exists():
            parent = path.parent
            if parent.exists():
                sub_csvs = list(parent.glob("tau_details_*.csv"))
                if sub_csvs:
                    df_sub = pd.concat([pd.read_csv(f) for f in sub_csvs], ignore_index=True)
                    if label not in ("450題基準總表", "當前比對結果目錄"):
                        df_sub["group_label"] = label
                    else:
                        df_sub["group_label"] = f"{label}_" + df_sub["mode"].astype(str)
                    frames.append(df_sub)
                    print(f"[✓] 已從子檔案載入【{label}】({len(df_sub)} 筆紀錄)")
            continue

        df = pd.read_csv(path)
        if "mode" in df.columns and label in ("450題基準總表", "當前比對結果目錄"):
            mode_order = ["raw", "llmlingua2", "type_aware"]
            existing_modes = sorted(
                df["mode"].unique(),
                key=lambda x: mode_order.index(x) if x in mode_order else 99,
            )
            for m_val in existing_modes:
                df_copy = df[df["mode"] == m_val].copy()
                df_copy["group_label"] = f"{label}_{m_val}"
                frames.append(df_copy)
                print(f"[✓] 已載入【{label} - {m_val}】({len(df_copy)} 筆紀錄)")
        else:
            df["group_label"] = label
            frames.append(df)
            print(f"[✓] 已載入【{label}】({len(df)} 筆紀錄)")

    if not frames:
        raise FileNotFoundError("找不到任何 CSV 明細檔！請檢查 CSV_SOURCES 路徑是否正確。")
    return pd.concat(frames, ignore_index=True)


def summarize_subset(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    domains = ["retail", "airline", "telecom", "ALL (跨領域綜合)"]

    for grp, df_grp in df.groupby("group_label", sort=False):
        for dom in domains:
            df_d = df_grp if dom.startswith("ALL") else df_grp[df_grp["domain"] == dom]
            if len(df_d) == 0:
                continue

            df_succ = df_d[df_d["success"] == True]
            df_fail = df_d[df_d["success"] == False]

            rows.append({
                "實驗組別": grp,
                "領域": dom,
                "總題數": len(df_d),
                "成功題數": f"{len(df_succ)} ({len(df_succ)/len(df_d)*100:.1f}%)",
                # --- 整體平均 (All Tasks) ---
                "整體平均輪次": round(df_d["turns"].mean(), 1),
                "整體平均耗時(s)": round(df_d["duration_sec"].mean(), 1),
                "整體中位數耗時(s)": round(df_d["duration_sec"].median(), 1),
                # --- 僅成功任務 (Success-Only) ---
                "成功任務_平均輪次": round(df_succ["turns"].mean(), 1) if len(df_succ) > 0 else 0.0,
                "成功任務_平均耗時(s)": round(df_succ["duration_sec"].mean(), 1) if len(df_succ) > 0 else 0.0,
                "成功任務_中位數耗時(s)": round(df_succ["duration_sec"].median(), 1) if len(df_succ) > 0 else 0.0,
                "成功任務_單輪耗時(s)": round(df_succ["avg_turn_sec"].mean(), 2) if len(df_succ) > 0 else 0.0,
                # --- 僅失敗任務 (Failure-Only) ---
                "失敗任務_平均輪次": round(df_fail["turns"].mean(), 1) if len(df_fail) > 0 else 0.0,
                "失敗任務_平均耗時(s)": round(df_fail["duration_sec"].mean(), 1) if len(df_fail) > 0 else 0.0,
            })

    return pd.DataFrame(rows)


def compute_paired_intersection_vs_raw(df: pd.DataFrame, ref_group: str) -> pd.DataFrame:
    """鎖定以 Raw 為基準，計算跨領域與各領域之『共同成功交集 (Paired Intersection)』及『額外攻克難題 (Rescued Tasks)』"""
    if ref_group not in df["group_label"].unique():
        raw_cands = [g for g in df["group_label"].unique() if "raw" in str(g).lower()]
        if not raw_cands:
            raise ValueError(f"找不到基準組 {ref_group}，現有組別: {df['group_label'].unique()}")
        ref_group = raw_cands[0]

    df_ref_all = df[df["group_label"] == ref_group]
    domains = ["ALL (跨領域綜合)", "retail", "airline", "telecom"]
    paired_rows = []

    for dom in domains:
        df_ref_d = df_ref_all if dom.startswith("ALL") else df_ref_all[df_ref_all["domain"] == dom]
        df_ref_succ = df_ref_d[df_ref_d["success"] == True]
        ref_succ_keys = set(zip(df_ref_succ["domain"], df_ref_succ["task_id"]))

        for grp, df_grp_all in df.groupby("group_label", sort=False):
            if grp == ref_group:
                continue

            df_grp_d = df_grp_all if dom.startswith("ALL") else df_grp_all[df_grp_all["domain"] == dom]
            df_grp_succ = df_grp_d[df_grp_d["success"] == True]
            grp_succ_keys = set(zip(df_grp_succ["domain"], df_grp_succ["task_id"]))

            # 1. 雙方共同成功交集 (Both Succeeded)
            common_keys = ref_succ_keys & grp_succ_keys
            # 2. Raw 失敗但對照組成功攻克之難題 (Rescued Hard Tasks)
            rescued_keys = grp_succ_keys - ref_succ_keys
            # 3. Raw 成功但對照組失敗之退步題 (Lost Tasks)
            lost_keys = ref_succ_keys - grp_succ_keys

            if not common_keys:
                continue

            sub_ref = df_ref_succ[
                df_ref_succ.apply(lambda r: (r["domain"], r["task_id"]) in common_keys, axis=1)
            ]
            sub_grp = df_grp_succ[
                df_grp_succ.apply(lambda r: (r["domain"], r["task_id"]) in common_keys, axis=1)
            ]
            sub_rescued = df_grp_succ[
                df_grp_succ.apply(lambda r: (r["domain"], r["task_id"]) in rescued_keys, axis=1)
            ]

            r_mean_t = sub_ref["duration_sec"].mean()
            g_mean_t = sub_grp["duration_sec"].mean()
            r_med_t = sub_ref["duration_sec"].median()
            g_med_t = sub_grp["duration_sec"].median()

            mean_diff_pct = (g_mean_t - r_mean_t) / r_mean_t * 100 if r_mean_t > 0 else 0.0
            med_diff_pct = (g_med_t - r_med_t) / r_med_t * 100 if r_med_t > 0 else 0.0

            paired_rows.append({
                "領域": dom,
                "對照組別 (vs. Raw)": grp,
                "共同成功題數": len(common_keys),
                "Raw_交集輪次": round(sub_ref["turns"].mean(), 1),
                "對照組_交集輪次": round(sub_grp["turns"].mean(), 1),
                "Raw_交集均時(s)": round(r_mean_t, 1),
                "對照組_交集均時(s)": round(g_mean_t, 1),
                "均時變化(%)": f"{mean_diff_pct:+.1f}%",
                "Raw_交集中位數(s)": round(r_med_t, 1),
                "對照組_交集中位數(s)": round(g_med_t, 1),
                "中位數變化(%)": f"{med_diff_pct:+.1f}%",
                "額外救活難題數": len(rescued_keys),
                "額外難題平均輪次": round(sub_rescued["turns"].mean(), 1) if len(sub_rescued) > 0 else 0.0,
                "流失題數": len(lost_keys),
            })

    return pd.DataFrame(paired_rows)


if __name__ == "__main__":
    df_all = load_all_datasets()

    # 表一：成功 vs 失敗分流統計
    df_summary = summarize_subset(df_all)
    print("\n" + "=" * 125)
    print("【表一：整體平均 vs. 僅成功任務 (Success-Only) vs. 僅失敗任務 (Failure-Only) 對照總表】")
    print("=" * 125)
    print(df_summary.to_string(index=False))

    out_csv_1 = BASE_DIR / "tau_success_vs_failure_breakdown.csv"
    df_summary.to_csv(out_csv_1, index=False, encoding="utf-8-sig")
    print(f"\n[✓] 已匯出表一至: {out_csv_1.resolve()}")

    # 表二：鎖定以 Raw 為基準之共同成功交集
    df_paired_raw = compute_paired_intersection_vs_raw(df_all, ref_group=TARGET_REF_GROUP)
    print("\n" + "=" * 145)
    print(f"【表二：以『{TARGET_REF_GROUP} (原始未壓縮)』為基準之共同成功題目交集 (Paired Intersection) 與額外救活難題對照表】")
    print("=" * 145)
    print(df_paired_raw.to_string(index=False))

    out_csv_2 = BASE_DIR / "tau_paired_intersection_vs_raw.csv"
    df_paired_raw.to_csv(out_csv_2, index=False, encoding="utf-8-sig")
    print(f"\n[✓] 已匯出表二至: {out_csv_2.resolve()}")