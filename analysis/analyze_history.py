# -*- coding: utf-8 -*-
"""
analyze_history.py
==================
讀取 results/log/*-history.csv（每個 epoch 一列），完成三件事：
  1. 畫收斂曲線：train/val loss、train/val accuracy，三種初始化疊在同一張圖。
  2. 畫泛化差距圖：同一種初始化的 train acc 與 val acc 放在一起比較。
  3. 計算收斂與表現指標，輸出 CSV 與 Markdown 表格，並和論文表 5、表 6 對照。

只需要 numpy、pandas、matplotlib，不需要 PyTorch 與資料集，Mac 和 Windows 都能執行。

執行方式（在 NKUST_Weight_Initialization 資料夾內）：
    python analysis/analyze_history.py
    python analysis/analyze_history.py --datasets ucmerced aid --model mobilenet_v2 --epochs 100 --batch_size 32

輸出位置：results/analysis/
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")                      # 不開視窗，直接存檔（伺服器、Mac、Windows 都適用）
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# 0. 路徑：以本檔所在位置推回專案根目錄，從哪裡執行都可以
# ------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, "results", "log")
OUT_DIR = os.path.join(ROOT, "results", "analysis")
PAPER_CSV = os.path.join(ROOT, "analysis", "paper_table.csv")

# ------------------------------------------------------------------
# 1. 各資料集的基本資訊
#    n_classes：類別數 C，用來畫「亂猜基準線」：accuracy = 1/C、loss = ln(C)
#    n_train / n_val：splitfolders 以 80/20 切分後的張數，用來把 loss 換回標準尺度（見 to_mean_ce）
# ------------------------------------------------------------------
DATASET_INFO = {
    "ucmerced": dict(n_classes=21, n_train=1680, n_val=420),     # 21 類 × 100 張
    "aid":      dict(n_classes=30, n_train=8000, n_val=2000),    # 30 類，共 10,000 張
    "pattern":  dict(n_classes=38, n_train=24320, n_val=6080),   # 38 類 × 800 張
}

# 初始化方法：程式碼名稱 → 圖例名稱與固定顏色（三張圖顏色一致，方便口頭說明）
INITS = {
    "he":     dict(label="He",                color="#1f77b4"),
    "xavier": dict(label="Xavier",            color="#ff7f0e"),
    "custom": dict(label="Proposed (custom)", color="#2ca02c"),
}


# ------------------------------------------------------------------
# 2. 工具函式
# ------------------------------------------------------------------
def to_mean_ce(logged_loss, n_samples, batch_size):
    """
    把 training.py 記錄的 loss 換回「每張影像的平均交叉熵」。

    training.py 的寫法：
        loss_train += loss.item()          # loss.item() 已經是「一個 batch 的平均」
        avg_loss = loss_train / N          # 又除以總張數 N
    所以記錄值 = (各 batch 平均的總和) / N，比真正的平均小約 batch_size 倍。

    還原：各 batch 平均的總和 = 記錄值 × N；
          再除以 batch 數 ceil(N / B)，就得到每個 batch 平均的平均 ≈ 每張影像的平均交叉熵。
    例：UC-Merced 訓練集 N = 1680、B = 32 → batch 數 53，倍率 = 1680 / 53 ≈ 31.7。
    """
    n_batches = int(np.ceil(n_samples / batch_size))
    return np.asarray(logged_loss) * n_samples / n_batches


def gaussian_smooth(y, sigma):
    """
    高斯平滑（論文 §5.2 提到 Fig. 7 的曲線用 Gaussian filter 平滑過）。
    sigma 單位是 epoch；sigma = 0 代表不平滑。邊界用反射延伸，避免頭尾被拉低。
    只用於「畫圖」，所有統計值都用原始數值計算。
    """
    y = np.asarray(y, dtype=float)
    if sigma <= 0:
        return y
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(y, r, mode="reflect")
    return np.convolve(pad, k, mode="valid")


def check_sample_count(acc, n):
    """
    檢查 accuracy × N 是否接近整數（答對張數必為整數），用來確認 DATASET_INFO 的張數正確。
    回傳最大偏差，> 0.05 代表張數可能設錯。
    """
    x = np.asarray(acc) * n
    return float(np.max(np.abs(x - np.round(x))))


def parse_name(path):
    """檔名格式：<dataset>-<model>-<init>-epochs-<E>-history.csv"""
    parts = os.path.basename(path).split("-")
    return dict(dataset=parts[0], model=parts[1], init=parts[2], epochs=int(parts[4]))


def load_runs(dataset, model, epochs, batch_size):
    """讀取同一資料集、同一模型、同一 epochs 的三種初始化紀錄，並加上換算後的欄位。"""
    info = DATASET_INFO[dataset]
    runs = {}
    for init in INITS:
        path = os.path.join(LOG_DIR, f"{dataset}-{model}-{init}-epochs-{epochs}-history.csv")
        if not os.path.exists(path):
            print(f"[WARN]  找不到 {os.path.basename(path)}，略過")
            continue
        df = pd.read_csv(path)
        # 換算 loss 為每張影像平均交叉熵（ce = cross entropy）
        df["train_ce"] = to_mean_ce(df["loss"], info["n_train"], batch_size)
        df["val_ce"] = to_mean_ce(df["val_loss"], info["n_val"], batch_size)
        # 準確率換成百分比，報告比較好讀
        df["train_acc_pct"] = df["accuracy"] * 100
        df["val_acc_pct"] = df["val_accuracy"] * 100
        # 張數檢查
        dev = max(check_sample_count(df["accuracy"], info["n_train"]),
                  check_sample_count(df["val_accuracy"], info["n_val"]))
        if dev > 0.05:
            print(f"[WARN]  {dataset}/{init}: accuracy × N 偏離整數 {dev:.3f}，請確認 DATASET_INFO 的張數")
        runs[init] = df
    return runs


# ------------------------------------------------------------------
# 3. 指標計算
# ------------------------------------------------------------------
def run_metrics(df, common_threshold_pct, last_k=10):
    """
    單一實驗（一個資料集 × 一個模型 × 一種初始化）的指標。所有準確率單位都是百分比。
    """
    va = df["val_acc_pct"].to_numpy()
    ta = df["train_acc_pct"].to_numpy()
    ep = df["epoch"].to_numpy()

    i_best = int(np.argmax(va))                  # 第一次出現最高 val acc 的位置（程式碼存的就是這個 checkpoint）
    tail = va[-last_k:]                          # 最後 k 個 epoch
    slope = np.polyfit(ep[-last_k:], tail, 1)[0]  # 最後 k 個 epoch 的線性趨勢（百分點 / epoch）

    reach = np.where(va >= common_threshold_pct)[0]
    epochs_to_thr = int(ep[reach[0]]) + 1 if len(reach) else np.nan   # +1：epoch 從 0 起算，換成「第幾個 epoch」

    own90 = np.where(va >= 0.9 * va[i_best])[0]
    epochs_to_90_own = int(ep[own90[0]]) + 1

    return {
        # --- 表現 ---
        "best_VA_%": va[i_best],                               # 最佳驗證準確率（論文的 VA）
        "best_epoch": int(ep[i_best]) + 1,                     # 在第幾個 epoch 達到（1 起算）
        "train_acc_at_best_%": ta[i_best],                     # 同一個 epoch 的訓練準確率
        "gap_at_best_pp": ta[i_best] - va[i_best],             # 泛化差距（百分點），> 0 代表訓練比驗證好
        "final_VA_%": va[-1],                                  # 最後一個 epoch 的 val acc
        f"last{last_k}_mean_VA_%": tail.mean(),                # 最後 k 個 epoch 平均：比單一最高值穩定
        f"last{last_k}_std_VA_pp": tail.std(ddof=1),           # 最後 k 個 epoch 的波動（不是多次訓練的標準差）
        # --- 收斂 ---
        "mean_VA_all_epochs_%": va.mean(),                     # 整條曲線的平均高度 = 曲線下面積 / epoch 數，越高代表越早爬升
        f"epochs_to_{common_threshold_pct:.1f}%": epochs_to_thr,  # 達到共同門檻所需 epoch 數，越少收斂越快
        "epochs_to_90%_own_best": epochs_to_90_own,            # 達到自身最佳值 90% 所需 epoch 數
        f"slope_last{last_k}_pp_per_epoch": slope,             # 最後 k 個 epoch 的斜率，明顯 > 0 代表還沒收斂
        "train_CE_first": df["train_ce"].iloc[0],              # 第 1 個 epoch 的訓練交叉熵
        "train_CE_last": df["train_ce"].iloc[-1],              # 最後一個 epoch 的訓練交叉熵
        "val_CE_min": df["val_ce"].min(),                      # 最低驗證交叉熵
        "train_CE_drop_%": (1 - df["train_ce"].iloc[-1] / df["train_ce"].iloc[0]) * 100,  # 訓練 loss 下降百分比
    }


# ------------------------------------------------------------------
# 4. 繪圖
# ------------------------------------------------------------------
def plot_curves(runs, dataset, model, sigma, out_png):
    """2 × 2 收斂曲線：train loss / val loss / train acc / val acc。細線＝原始值，粗線＝高斯平滑。"""
    C = DATASET_INFO[dataset]["n_classes"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    panels = [("train_ce", "Training loss (mean cross-entropy)", axes[0, 0]),
              ("val_ce", "Validation loss (mean cross-entropy)", axes[0, 1]),
              ("train_acc_pct", "Training accuracy (%)", axes[1, 0]),
              ("val_acc_pct", "Validation accuracy (%)", axes[1, 1])]
    for col, ylabel, ax in panels:
        for init, df in runs.items():
            st = INITS[init]
            x = df["epoch"] + 1
            ax.plot(x, df[col], color=st["color"], alpha=0.25, lw=0.8)                # 原始
            ax.plot(x, gaussian_smooth(df[col], sigma), color=st["color"], lw=2,       # 平滑
                    label=st["label"])
            if col == "val_acc_pct":                                                   # 標出最佳 epoch
                i = int(np.argmax(df[col]))
                ax.scatter(x.iloc[i], df[col].iloc[i], color=st["color"], s=45, zorder=5,
                           edgecolor="black", linewidth=0.6)
                ax.annotate(f"{df[col].iloc[i]:.1f}% @ ep {i + 1}", (x.iloc[i], df[col].iloc[i]),
                            textcoords="offset points", xytext=(-60, 8), fontsize=8, color=st["color"])
        # 亂猜基準線：完全沒學到東西時，loss = ln(C)，accuracy = 1/C
        if "ce" in col:
            ax.axhline(np.log(C), ls="--", color="gray", lw=1, label=f"Random guess ln({C}) = {np.log(C):.2f}")
        else:
            ax.axhline(100 / C, ls="--", color="gray", lw=1, label=f"Random guess 1/{C} = {100 / C:.1f}%")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))      # 上方留白，避免最佳點標註貼到邊框
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    axes[0, 0].legend(fontsize=8, loc="best")
    axes[1, 1].legend(fontsize=8, loc="best")
    note = f"thin = raw, thick = Gaussian smoothed (sigma = {sigma} epochs)" if sigma > 0 else "raw values"
    fig.suptitle(f"Convergence curves: {dataset} / {model}  ({note})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_gap(runs, dataset, model, sigma, out_png):
    """每種初始化一張小圖：train acc 與 val acc，中間塗色的寬度就是泛化差距。"""
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (init, df) in zip(axes, runs.items()):
        x = df["epoch"] + 1
        tr = gaussian_smooth(df["train_acc_pct"], sigma)
        va = gaussian_smooth(df["val_acc_pct"], sigma)
        ax.plot(x, tr, color="black", lw=1.8, label="Train")
        ax.plot(x, va, color=INITS[init]["color"], lw=1.8, label="Validation")
        ax.fill_between(x, tr, va, color="gray", alpha=0.15)
        ax.set_title(INITS[init]["label"])
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle(f"Train vs validation accuracy: {dataset} / {model}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_vs_paper(table, dataset, model, out_png):
    """本組最佳 VA 與論文 VA 的長條圖對照。"""
    sub = table[(table["dataset"] == dataset) & (table["model"] == model)]
    if sub["paper_VA_%"].isna().all():
        return
    labels = [INITS[i]["label"] for i in sub["init"]]
    x = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    b1 = ax.bar(x - 0.18, sub["best_VA_%"], 0.36, label="Ours (best VA)", color="#4c72b0")
    b2 = ax.bar(x + 0.18, sub["paper_VA_%"], 0.36, label="Paper (VA)", color="#c0c0c0")
    ax.bar_label(b1, fmt="%.1f", fontsize=8)
    ax.bar_label(b2, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title(f"Best validation accuracy vs paper: {dataset} / {model}")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------
# 5. 主程式
# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="畫收斂曲線並計算指標")
    ap.add_argument("--datasets", nargs="+", default=None, help="預設：自動找 log 資料夾裡有的資料集")
    ap.add_argument("--model", default="mobilenet_v2")
    ap.add_argument("--epochs", type=int, default=100, help="只分析這個 epochs 的紀錄（排除 1 epoch 試跑）")
    ap.add_argument("--batch_size", type=int, default=32, help="訓練時用的 batch size，用於還原 loss 尺度")
    ap.add_argument("--sigma", type=float, default=2.0, help="畫圖用的高斯平滑強度（epoch），0 = 不平滑")
    ap.add_argument("--last_k", type=int, default=10, help="計算尾段平均、波動、斜率用的最後 k 個 epoch")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.datasets is None:
        names = [parse_name(p) for p in glob.glob(os.path.join(LOG_DIR, "*-history.csv"))]
        args.datasets = sorted({n["dataset"] for n in names
                                if n["model"] == args.model and n["epochs"] == args.epochs})
    paper = pd.read_csv(PAPER_CSV) if os.path.exists(PAPER_CSV) else None

    rows = []
    for ds in args.datasets:
        if ds not in DATASET_INFO:
            print(f"[WARN]  DATASET_INFO 沒有 {ds}，請先補上類別數與張數")
            continue
        runs = load_runs(ds, args.model, args.epochs, args.batch_size)
        if not runs:
            continue
        # 共同門檻：三種初始化中「最差的最佳 VA」的 90%，保證每一組都達得到，才能比較誰先到
        thr = 0.9 * min(df["val_acc_pct"].max() for df in runs.values())
        for init, df in runs.items():
            m = run_metrics(df, thr, args.last_k)
            # 欄名統一（門檻數字每個資料集不同）
            m = {("epochs_to_common_thr" if k.startswith("epochs_to_") and "own" not in k else k): v
                 for k, v in m.items()}
            m["dataset"], m["model"], m["init"], m["common_thr_%"] = ds, args.model, init, thr
            if paper is not None:
                p = paper[(paper["dataset"] == ds) & (paper["model"] == args.model) & (paper["init"] == init)]
                m["paper_VA_%"] = p["VA"].iloc[0] * 100 if len(p) else np.nan
                m["diff_vs_paper_pp"] = m["best_VA_%"] - m["paper_VA_%"]
            rows.append(m)
            # 每組實驗另存一份含換算欄位的 CSV，方便自行畫圖
            df.to_csv(os.path.join(OUT_DIR, f"{ds}-{args.model}-{init}-history-converted.csv"), index=False)

        plot_curves(runs, ds, args.model, args.sigma, os.path.join(OUT_DIR, f"curves-{ds}-{args.model}.png"))
        plot_gap(runs, ds, args.model, args.sigma, os.path.join(OUT_DIR, f"gap-{ds}-{args.model}.png"))
        print(f"[INFO]  {ds}: 曲線圖已輸出")

    table = pd.DataFrame(rows)
    front = ["dataset", "model", "init", "best_VA_%", "best_epoch", "paper_VA_%", "diff_vs_paper_pp"]
    table = table[[c for c in front if c in table] + [c for c in table if c not in front]]
    for ds in table["dataset"].unique():
        plot_vs_paper(table, ds, args.model, os.path.join(OUT_DIR, f"vs-paper-{ds}-{args.model}.png"))

    csv_path = os.path.join(OUT_DIR, f"summary-{args.model}.csv")
    table.round(4).to_csv(csv_path, index=False)

    # 報告用精簡表（Markdown，可直接貼進筆記或轉成投影片表格）
    show = ["dataset", "init", "best_VA_%", "best_epoch", "paper_VA_%", "diff_vs_paper_pp",
            "final_VA_%", f"last{args.last_k}_mean_VA_%", f"last{args.last_k}_std_VA_pp",
            "mean_VA_all_epochs_%", "epochs_to_common_thr", "common_thr_%",
            f"slope_last{args.last_k}_pp_per_epoch", "gap_at_best_pp",
            "train_CE_first", "train_CE_last", "train_CE_drop_%"]
    md = table[[c for c in show if c in table]].copy()
    md["init"] = md["init"].map(lambda k: INITS[k]["label"])
    md_path = os.path.join(OUT_DIR, f"summary-{args.model}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md.round(2).to_markdown(index=False) if hasattr(md, "to_markdown") else md.round(2).to_string(index=False))
        f.write("\n")
    print(md.round(2).to_string(index=False))
    print(f"\n[INFO]  已輸出：{csv_path}\n[INFO]  已輸出：{md_path}\n[INFO]  圖檔資料夾：{OUT_DIR}")


if __name__ == "__main__":
    main()
