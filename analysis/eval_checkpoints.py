# -*- coding: utf-8 -*-
"""
eval_checkpoints.py
===================
載入 results/checkpoints/ 裡「驗證準確率最高」的模型，重新在驗證集上預測一次，計算：
  - Accuracy（＝論文 VA）與 95% 信賴區間
  - macro / weighted 的 Precision、Recall（＝論文 AA）、F1
  - Cohen's kappa、Top-5 accuracy、標準尺度的平均交叉熵
  - 每類別的 P / R / F1、混淆矩陣（CSV＋熱圖）
  - 三種初始化兩兩之間的 McNemar 檢定（同一批驗證影像，看差異是否只是運氣）

需要：PyTorch、torchvision、資料集已切分在 data/splitted/<dataset>/val（也就是訓練用的那台 Windows）。
為什麼只評估一次？模型在 eval 模式、驗證集沒有隨機增強，所以每次結果都相同；
原程式 evaluation_summary 評估 10 次再平均，數值不會改變。

執行方式（在 NKUST_Weight_Initialization 資料夾內，Windows CMD）：
    python analysis\\eval_checkpoints.py --dataset_name ucmerced --model_name mobilenet_v2 --epochs 100
    python analysis\\eval_checkpoints.py --dataset_name aid      --model_name mobilenet_v2 --epochs 100

輸出位置：results/eval/
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

# 專案根目錄：datasets.py 用相對路徑 data/...，所以要切到根目錄執行
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
os.chdir(ROOT)

from metrics_utils import summarize, mcnemar_exact   # noqa: E402

INIT_LABEL = {"he": "He", "xavier": "Xavier", "custom": "Proposed"}


def build_val_loader(dataset_name, batch_size, image_size, num_workers):
    """
    自己建立驗證集 DataLoader，關鍵是 shuffle=False：
      - 原程式的 val loader 是 shuffle=True，順序每次不同；
      - McNemar 檢定需要「同一張影像」在不同模型上的對錯，所以順序必須固定。
    前處理與 datasets.py 的 'val' 完全相同：Resize → ToTensor → Normalize(0.5)。
    """
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from torchvision.datasets import ImageFolder
    from datasets import RemoteSensingDataset

    # 先建立原本的物件：若尚未切分會自動切分，並取得切分資料夾路徑
    ds = RemoteSensingDataset(dataset_name, batch_size, image_size, printing=False)
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    val_set = ImageFolder(os.path.join(ds.splitted_data_path, "val"), transform=tf)
    loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return loader, val_set


def predict(model, loader, device):
    """回傳每張影像的 softmax 機率（N × C）與真實標籤（N）。"""
    import torch
    model.eval()                                   # 關閉 Dropout、BatchNorm 使用固定統計量
    probs, labels = [], []
    with torch.no_grad():                          # 評估不需要梯度，省記憶體也較快
        for x, y in loader:
            out = model(x.to(device))
            probs.append(torch.softmax(out, dim=1).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def plot_cm(cm, classes, title, out_png):
    """列正規化的混淆矩陣：每一列加總為 1，對角線就是各類別的 Recall。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    row = cm.sum(axis=1, keepdims=True)
    cmn = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row != 0)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(0.42 * n + 3, 0.42 * n + 2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(n), classes, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for i in range(n):                             # 對角線標數字，其他格太多會擠
        ax.text(i, i, f"{cmn[i, i]:.2f}", ha="center", va="center", fontsize=6,
                color="white" if cmn[i, i] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, label="Fraction of true class")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="重新評估最佳 checkpoint 並計算完整指標")
    ap.add_argument("--dataset_name", required=True)
    ap.add_argument("--model_name", default="mobilenet_v2")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--inits", nargs="+", default=["he", "xavier", "custom"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    import torch
    from networks import pretrained_network

    device = torch.device("cuda:0" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = os.path.join("results", "eval")
    os.makedirs(out_dir, exist_ok=True)

    loader, val_set = build_val_loader(args.dataset_name, args.batch_size, args.image_size, args.num_workers)
    classes = val_set.classes
    C = len(classes)
    print(f"[INFO]  device = {device}，驗證集 {len(val_set)} 張，{C} 類")

    rows, correct = [], {}
    for init in args.inits:
        tag = f"{args.dataset_name}-{args.model_name}-{init}-epochs-{args.epochs}"
        ckpt = os.path.join("results", "checkpoints", f"{tag}-best-model.pt")
        if not os.path.exists(ckpt):
            print(f"[WARN]  找不到 {ckpt}，略過")
            continue
        # weight_initialization=None：只建立相同架構，權重馬上被 checkpoint 覆蓋，初始化方式不影響結果
        model = pretrained_network(args.model_name, C, None)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.to(device)

        probs, y = predict(model, loader, device)
        y_pred = probs.argmax(axis=1)
        metrics, cm, (p, r, f, s) = summarize(y, y_pred, C, probs)
        metrics.update(dataset=args.dataset_name, model=args.model_name, init=init)
        rows.append(metrics)
        correct[init] = (y_pred == y)

        # 每類別報告：找出最好與最差的類別，報告時可舉例
        pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f, "support": s}) \
            .sort_values("f1", ascending=False).round(4) \
            .to_csv(os.path.join(out_dir, f"{tag}-per_class.csv"), index=False)
        pd.DataFrame(cm, index=classes, columns=classes) \
            .to_csv(os.path.join(out_dir, f"{tag}-confusion.csv"))
        # 每張影像的預測，可回頭檢查哪些圖被分錯
        pd.DataFrame({"file": [os.path.relpath(pth, ROOT) for pth, _ in val_set.samples],
                      "true": [classes[i] for i in y], "pred": [classes[i] for i in y_pred],
                      "correct": y_pred == y}) \
            .to_csv(os.path.join(out_dir, f"{tag}-predictions.csv"), index=False)
        plot_cm(cm, classes, f"{args.dataset_name} / {args.model_name} / {INIT_LABEL.get(init, init)}",
                os.path.join(out_dir, f"{tag}-cm.png"))
        print(f"[INFO]  {init}: accuracy = {metrics['accuracy']:.4f}，macro F1 = {metrics['macro_f1']:.4f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- 彙總表 ----
    df = pd.DataFrame(rows)
    front = ["dataset", "model", "init", "accuracy", "acc_ci95_low", "acc_ci95_high",
             "macro_precision", "macro_recall", "macro_f1", "kappa", "top5_accuracy", "mean_cross_entropy"]
    df = df[front + [c for c in df.columns if c not in front]]
    summ = os.path.join(out_dir, f"{args.dataset_name}-{args.model_name}-epochs-{args.epochs}-summary.csv")
    df.round(4).to_csv(summ, index=False)
    print(df.round(4).to_string(index=False))

    # ---- McNemar：兩兩比較 ----
    tests = []
    for a, b in itertools.combinations(correct, 2):
        n01, n10, pval = mcnemar_exact(correct[a], correct[b])
        tests.append({"A": INIT_LABEL.get(a, a), "B": INIT_LABEL.get(b, b),
                      "A_right_B_wrong": n01, "A_wrong_B_right": n10, "p_value": pval,
                      "significant_at_0.05": pval < 0.05})
    tst = pd.DataFrame(tests)
    tpath = os.path.join(out_dir, f"{args.dataset_name}-{args.model_name}-epochs-{args.epochs}-mcnemar.csv")
    tst.to_csv(tpath, index=False)
    print("\nMcNemar 檢定（同一驗證集上兩模型對錯的差異）：")
    print(tst.to_string(index=False))
    print(f"\n[INFO]  輸出資料夾：{os.path.abspath(out_dir)}")


if __name__ == "__main__":       # Windows 的 DataLoader（num_workers > 0）必須有這一行
    main()
