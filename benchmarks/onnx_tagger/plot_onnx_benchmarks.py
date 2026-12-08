# PromptPrism ONNX 基準評測圖表繪製腳本 (benchmarks/onnx_tagger/plot_onnx_benchmarks.py)
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. 視覺風格與字型配置 (復刻 Excel 極簡直條圖風)
# ==========================================
plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",  # Windows 首選
    "SimHei",
    "Noto Sans CJK TC",
    "WenQuanYi Micro Hei",  # Linux / WSL
    "sans-serif",
]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 4 組模型配色（灰/淡灰對比舊模型，鮮明藍/翠綠凸顯新模型）
PALETTE = {
    "舊模型 (英文原生)": "#64748B",  # 沉穩鐵灰
    "舊模型 (雙語對抗)": "#94A3B8",  # 柔和淺灰
    "新模型 (英文原生)": "#0284C7",  # 晴空湛藍
    "新模型 (雙語對抗)": "#10B981",  # 翡翠鮮綠
}

# ==========================================
# 2. 四大類別全量 3,700 題真實評測資料庫
# ==========================================
BENCHMARKS = [
    {
        "id": "1_CODE",
        "title": "CODE 基準評測 (1,000 題：HumanEval + MBPP)",
        "categories": [
            "裸切直接合法率\n(Strict AST)",
            "容錯修復合法率\n(Recovered AST)",
            "函式結構保留率\n(Def Retained)",
        ],
        "data": {
            "舊模型 (英文原生)": [95.0, 96.0, 96.0],
            "舊模型 (雙語對抗)": [13.0, 96.0, 96.0],
            "新模型 (英文原生)": [86.0, 95.0, 95.0],
            "新模型 (雙語對抗)": [85.0, 96.0, 96.0],
        },
    },
    {
        "id": "2_SCHEMA",
        "title": "SCHEMA 基準評測 (1,000 題：Berkeley BFCL 全集)",
        "categories": [
            "裸切直接合法率\n(Strict JSON)",
            "容錯修復合法率\n(Recovered JSON)",
            "必填參數保留率\n(Required Keys)",
        ],
        "data": {
            "舊模型 (英文原生)": [0.0, 1.0, 1.0],
            "舊模型 (雙語對抗)": [0.0, 0.0, 0.0],
            "新模型 (英文原生)": [88.0, 99.0, 99.0],
            "新模型 (雙語對抗)": [92.0, 98.0, 98.0],
        },
    },
    {
        "id": "3_DATA",
        "title": "DATA 基準評測 (1,000 題：Stanford WTQ 維基表格)",
        "categories": [
            "裸切直接合法率\n(Strict Table)",
            "容錯修復合法率\n(Recovered Table)",
            "表頭欄位保留率\n(Header Retained)",
        ],
        "data": {
            "舊模型 (英文原生)": [0.0, 0.0, 0.0],
            "舊模型 (雙語對抗)": [0.0, 0.0, 0.0],
            "新模型 (英文原生)": [82.0, 97.0, 91.0],
            "新模型 (雙語對抗)": [89.0, 98.0, 92.0],
        },
    },
    {
        "id": "4_NARRATIVE",
        "title": (
            "NARRATIVE 基準評測 (700 題：MeetingBank 500 + VCSUM 200)"
        ),
        "categories": [
            "純散文放行率\n(Clean Pass)",
            "假結構抑制率\n(Background Purity)",
            "假程式碼抵抗率\n(Anti-Code)",
        ],
        "data": {
            "舊模型 (英文原生)": [0.0, 0.0, 0.0],
            "舊模型 (雙語對抗)": [4.0, 92.2, 99.0],
            "新模型 (英文原生)": [95.2, 99.4, 100.0],
            "新模型 (雙語對抗)": [95.0, 99.7, 100.0],
        },
    },
]


# ==========================================
# 3. 繪製單張群組直條圖
# ==========================================
def plot_single_grouped_bar(suite: dict, save_path: Path):
  fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=300)

  cats = suite["categories"]
  x = np.arange(len(cats))
  n_series = len(suite["data"])
  bar_width = 0.18

  # 逐一繪製 4 組模型長條柱
  for idx, (label, values) in enumerate(suite["data"].items()):
    offset = (idx - (n_series - 1) / 2) * bar_width
    color = PALETTE[label]
    rects = ax.bar(
        x + offset,
        values,
        bar_width,
        label=label,
        color=color,
        edgecolor="none",
    )

    # 在柱頂自動標註百分比數值
    for rect in rects:
      h = rect.get_height()
      if h > 0:
        val_str = f"{h:.1f}%" if h % 1 != 0 else f"{int(h)}%"
        ax.annotate(
            val_str,
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=color,
        )

  # 圖表標題與軸刻度樣式
  ax.set_title(suite["title"], fontsize=13, fontweight="bold", pad=16)
  ax.set_xticks(x)
  ax.set_xticklabels(cats, fontsize=10.5)
  ax.set_ylabel("指標達成率 (%)", fontsize=10.5)
  ax.set_ylim(0, 115)

  # 徹底去除上方、左側、右側外框，僅保留底層水平基準線
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["left"].set_visible(False)
  ax.spines["bottom"].set_color("#D1D5DB")
  ax.spines["bottom"].set_linewidth(1.2)

  # 僅保留水平網格線 (同範例圖)
  ax.grid(axis="y", linestyle="-", color="#E5E7EB", linewidth=1.0)
  ax.set_axisbelow(True)

  # 圖例置於圖表正下方水平橫排 (無邊框)
  ax.legend(
      loc="upper center",
      bbox_to_anchor=(0.5, -0.16),
      ncol=4,
      frameon=False,
      fontsize=9.5,
  )

  plt.tight_layout()
  plt.savefig(save_path, bbox_inches="tight")
  plt.close()
  print(f"[✓] 已成功產出群組直條圖: {save_path.name}")


def main():
  print("=" * 80)
  print(">>> 正在生成四大類別極簡群組直條圖 (Grouped Column Charts)...")
  print(f">>> 檔案儲存路徑: {OUTPUT_DIR.resolve()}")
  print("=" * 80)

  for suite in BENCHMARKS:
    target_path = OUTPUT_DIR / f"{suite['id']}_群組直條圖.png"
    plot_single_grouped_bar(suite, target_path)

  print("\n" + "=" * 80)
  print("[✓] 四張群組直條圖已全數生成完畢！")


if __name__ == "__main__":
  main()