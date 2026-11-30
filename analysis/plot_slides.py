# -*- coding: utf-8 -*-
"""
plot_slides.py
==============
產生實驗簡報（實驗簡報_V4 起）使用的所有圖表，以及「最後 10 epoch 斜率」的計算範例表。

輸入（需先執行 analysis/analyze_history.py）：
    results/analysis/<dataset>-mobilenet_v2-<init>-history-converted.csv   每個 epoch 的紀錄（已換算 loss 與百分比）
    results/analysis/summary-mobilenet_v2.csv                               最佳 VA、論文 VA 等彙總

輸出（results/analysis/figures/）：
    curves-ucmerced.png、curves-aid.png、curves-pattern.png   驗證準確率與驗證 loss 收斂曲線（簡報第 10–12 頁）
    slope-example.png                                         最後 10 epoch 線性回歸示意（簡報第 14 頁）
    slope-example.csv                                         斜率逐步計算表（簡報第 14 頁）
    vs-paper.png                                              本組最佳 VA 與論文 VA 對照（簡報第 15 頁）
    fan-diagram.png                                           fan_in／fan_out 示意圖（三層隱藏層，簡報第 6 頁）
    （paper-fig7-mobilenetv2.png、paper-fig8.png 為論文原圖截圖，不由本程式產生）

執行方式（在 NKUST_Weight_Initialization 資料夾內）：
    python analysis/analyze_history.py
    python analysis/plot_slides.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "results", "analysis")
OUT = os.path.join(A, "figures")
os.makedirs(OUT, exist_ok=True)

# 中文字型：依序嘗試 Windows、Mac 常見字型；都沒有時 matplotlib 會用預設字型（中文可能顯示成方框）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False     # 負號用一般減號，避免中文字型缺字
plt.rcParams["font.size"] = 11

DATASETS = {"ucmerced": "UC-Merced", "aid": "AID", "pattern": "PatternNet"}
PAPER_TABLE = {"ucmerced": "表 5", "aid": "表 6", "pattern": "表 8"}
INITS = {"he": ("He", "#2469AA"), "xavier": ("Xavier", "#1E7F6D"), "custom": ("Proposed", "#C46A12")}
GRID, NAVY, GRAY = "#E1E7EE", "#122744", "#B8C2CC"


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def history(ds, init):
    rows = read_csv(os.path.join(A, f"{ds}-mobilenet_v2-{init}-history-converted.csv"))
    ep = np.array([int(r["epoch"]) + 1 for r in rows])          # epoch 改成 1 起算
    acc = np.array([float(r["val_acc_pct"]) for r in rows])      # 驗證準確率（%）
    ce = np.array([float(r["val_ce"]) for r in rows])            # 驗證 loss（每張影像平均交叉熵）
    return ep, acc, ce


def style(ax):
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 101)
    ax.set_xticks([1, 20, 40, 60, 80, 100])


# ------------------------------------------------------------------ 1. 收斂曲線
def plot_curves(ds):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 3.55))
    top = 0
    for init, (name, col) in INITS.items():
        ep, acc, ce = history(ds, init)
        a1.plot(ep, acc, color=col, lw=1.8, label=name)          # 原始值，不平滑
        a2.plot(ep, ce, color=col, lw=1.8, label=name)
        i = int(np.argmax(acc))                                   # 最佳 epoch（第一次出現的最高值，與程式存模型的規則相同）
        a1.scatter(ep[i], acc[i], color=col, s=36, zorder=5, edgecolor="white", lw=.8)
        top = max(top, acc.max())
    a1.set_title("驗證準確率", fontsize=12, color=NAVY, fontweight="bold")
    a1.set_ylabel("%"); a1.set_xlabel("Epoch")
    a1.set_ylim(0, 100 if top > 60 else np.ceil(top / 5) * 5 + 5)
    a2.set_title("驗證 loss（每張影像平均交叉熵）", fontsize=12, color=NAVY, fontweight="bold")
    a2.set_ylabel("Cross-entropy"); a2.set_xlabel("Epoch"); a2.set_ylim(bottom=0)
    for ax in (a1, a2):
        style(ax)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=10.5)   # 圖例放在圖下方，避免遮住曲線
    fig.text(.995, .02, "圓點：各方法的最佳 epoch", ha="right", fontsize=9, color="#5B6C7E")
    fig.tight_layout(rect=(0, .08, 1, 1))
    path = os.path.join(OUT, f"curves-{ds}.png")
    fig.savefig(path, dpi=200); plt.close(fig)
    return path


# ------------------------------------------------------------------ 2. 與論文對照
def plot_vs_paper():
    summ = {(r["dataset"], r["init"]): r for r in read_csv(os.path.join(A, "summary-mobilenet_v2.csv"))}
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 2.6), sharey=True)
    x = np.arange(3); w = .36
    for ax, (ds, dname) in zip(axes, DATASETS.items()):
        ours = [float(summ[(ds, i)]["best_VA_%"]) for i in INITS]
        paper = [float(summ[(ds, i)]["paper_VA_%"]) for i in INITS]
        b1 = ax.bar(x - w / 2, ours, w, color=NAVY, label="本組（最佳 VA）")
        b2 = ax.bar(x + w / 2, paper, w, color=GRAY, label="論文")
        ax.bar_label(b1, labels=[f"{v + 1e-9:.1f}" for v in ours], fontsize=9, padding=2)   # +1e-9：0.05 進位
        ax.bar_label(b2, labels=[f"{v + 1e-9:.1f}" for v in paper], fontsize=9, padding=2, color="#5B6C7E")
        ax.set_xticks(x, [n for n, _ in INITS.values()])
        ax.set_title(f"{dname}（論文{PAPER_TABLE[ds]}）", fontsize=12, color=NAVY, fontweight="bold")
        ax.set_ylim(0, 110); ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("驗證準確率（%）")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9.5)
    fig.tight_layout()
    path = os.path.join(OUT, "vs-paper.png")
    fig.savefig(path, dpi=200); plt.close(fig)
    return path


# ------------------------------------------------------------------ 3. 斜率計算範例
def slope_example(ds="ucmerced", init="xavier", k=10):
    """
    最後 k 個 epoch 的最小平方法斜率：
        b = Σ (x_i − x̄)(y_i − ȳ) / Σ (x_i − x̄)²
    x_i：epoch（1 起算），y_i：該 epoch 的驗證準確率（%）。
    analyze_history.py 用 np.polyfit(epoch, y, 1)，結果相同（epoch 從 0 或 1 起算不影響斜率）。
    """
    ep, acc, _ = history(ds, init)
    x, y = ep[-k:].astype(float), acc[-k:]
    xb, yb = x.mean(), y.mean()
    dx, dy = x - xb, y - yb
    b = (dx * dy).sum() / (dx ** 2).sum()
    assert abs(b - np.polyfit(x, y, 1)[0]) < 1e-9          # 與 polyfit 交叉核對
    a = yb - b * xb                                         # 截距，只用於畫回歸線

    rows = [{"x_i": int(xi), "y_i": round(yi, 2), "x_i-x_bar": round(d1, 1), "y_i-y_bar": round(d2, 2),
             "(x_i-x_bar)(y_i-y_bar)": round(d1 * d2, 2), "(x_i-x_bar)^2": round(d1 ** 2, 2)}
            for xi, yi, d1, d2 in zip(x, y, dx, dy)]
    with open(os.path.join(OUT, "slope-example.csv"), "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        wr.writerow({"x_i": "合計", "(x_i-x_bar)(y_i-y_bar)": round((dx * dy).sum(), 2), "(x_i-x_bar)^2": round((dx ** 2).sum(), 2)})

    fig, ax = plt.subplots(figsize=(5.6, 2.05))
    ax.scatter(x, y, color=INITS[init][1], s=28, zorder=3, label="y_i（驗證準確率）")
    ax.plot(x, a + b * x, color=NAVY, lw=1.6, label=f"回歸線，斜率 b = {b:+.2f} %／epoch")
    ax.axhline(yb, color="#9AA7B4", lw=1, ls="--", label=rf"$\bar{{y}}$ = {yb:.2f}%")
    ax.set_xticks(x.astype(int)); ax.set_xlabel("Epoch（x_i）", fontsize=9); ax.set_ylabel("%", fontsize=9)
    ax.tick_params(labelsize=8.5)
    ax.grid(axis="y", color=GRID, lw=.8); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3)   # 圖例放在圖上方外側
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "slope-example.png"), dpi=200); plt.close(fig)
    return x, y, xb, yb, dx, dy, b


# ------------------------------------------------------------------ 4. fan 示意圖
def plot_fan_diagram():
    """
    全連接網路：輸入層 3 → 隱藏層 1（4）→ 隱藏層 2（5）→ 隱藏層 3（4）→ 輸出層 3。
    以 W2（隱藏層 1 → 隱藏層 2）為例：
      fan_in  ＝ 一個「輸出端」神經元（隱藏層 2）接收幾條連線 ＝ 上一層神經元數 ＝ 4
      fan_out ＝ 一個「輸入端」神經元（隱藏層 1）送出幾條連線 ＝ 下一層神經元數 ＝ 5
    與 init.py 的 _to_fan() 一致：Linear 權重形狀 (輸出數, 輸入數) → fan_in = 輸入數、fan_out = 輸出數。
    每一層權重有自己的 fan，所以初始化範圍逐層不同。
    """
    sizes = [3, 4, 5, 4, 3]
    names = ["輸入層", "隱藏層 1", "隱藏層 2", "隱藏層 3", "輸出層"]
    xs = np.arange(len(sizes)) * 1.6
    pos = [[(x, (n - 1) / 2 - j) for j in range(n)] for x, n in zip(xs, sizes)]
    IN, OUTC = "#C46A12", "#2469AA"            # 橘：fan_in 連線；藍：fan_out 連線
    tgt, src = (2, 2), (1, 1)                  # 被觀察的神經元：隱藏層 2 第 3 個、隱藏層 1 第 2 個
    fig, ax = plt.subplots(figsize=(5.6, 2.45))
    for l in range(len(sizes) - 1):            # 先畫所有連線（淡灰）
        for a in pos[l]:
            for b in pos[l + 1]:
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#D5DDE5", lw=.7, zorder=1)
    for a in pos[1]:                           # fan_in：連進隱藏層 2 某神經元的 4 條線
        b = pos[2][tgt[1]]; ax.plot([a[0], b[0]], [a[1], b[1]], color=IN, lw=2, zorder=2)
    for b in pos[2]:                           # fan_out：隱藏層 1 某神經元連出去的 5 條線
        a = pos[1][src[1]]; ax.plot([a[0], b[0]], [a[1], b[1]], color=OUTC, lw=2, zorder=2, ls=(0, (4, 2)))
    for l, layer in enumerate(pos):
        for j, (x, y) in enumerate(layer):
            face = "#FFFFFF"
            if (l, j) == tgt: face = IN
            if (l, j) == src: face = OUTC
            ax.scatter(x, y, s=150, color=face, edgecolor=NAVY, lw=1, zorder=3)
        ax.text(xs[l], -2.75, f"{names[l]}（{sizes[l]}）", ha="center", fontsize=8.5, color=NAVY)
    for l in range(len(sizes) - 1):            # 每層權重標籤
        ax.text((xs[l] + xs[l + 1]) / 2, 2.65, f"W{l + 1}：{sizes[l]}→{sizes[l + 1]}", ha="center", fontsize=8,
                color=NAVY if l == 1 else "#7A8896", fontweight="bold" if l == 1 else "normal")
    ax.text(xs[2] + .25, pos[2][tgt[1]][1] + .45, "fan_in = 4", color=IN, fontsize=9, fontweight="bold")
    ax.text(xs[1] - .2, pos[1][src[1]][1] + .55, "fan_out = 5", color=OUTC, fontsize=9, fontweight="bold", ha="right")
    ax.set_xlim(-.6, xs[-1] + .6); ax.set_ylim(-3.05, 3.0); ax.axis("off")
    fig.tight_layout(pad=.2)
    path = os.path.join(OUT, "fan-diagram.png")
    fig.savefig(path, dpi=220); plt.close(fig)
    return path


if __name__ == "__main__":
    print("[INFO]  已輸出", plot_fan_diagram())
    for ds in DATASETS:
        print("[INFO]  已輸出", plot_curves(ds))
    print("[INFO]  已輸出", plot_vs_paper())
    x, y, xb, yb, dx, dy, b = slope_example()
    print(f"[INFO]  斜率範例（UC-Merced、Xavier）：x̄ = {xb}、ȳ = {yb:.4f}、Σ(dx·dy) = {(dx * dy).sum():.4f}、Σdx² = {(dx ** 2).sum()}、b = {b:.4f}")
