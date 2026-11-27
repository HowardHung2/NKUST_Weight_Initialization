# -*- coding: utf-8 -*-
"""
count_dataset.py
================
統計三個資料集「原始資料夾」與「切分後 train / val」的影像張數，並檢查影像尺寸。

會輸出：
  1. 每個資料集：類別數、總張數、每類最少／最多張數、影像尺寸（寬 × 高）出現次數
  2. 每個類別的張數（原始、train、val、val 比例）
  3. CSV：results/dataset_stats/<dataset>-per_class.csv 與 summary.csv

不需要 PyTorch，只需要 pandas 與 Pillow（requierement.txt 已包含）。
注意：影像檔只記錄像素數，記錄不到「每個像素代表幾公尺」，
      所以空間解析度無法從檔案算出，只能引用原始資料集論文。

執行方式（Windows CMD，在 Weight-Initialization-main 資料夾內）：
    python analysis\\count_dataset.py
只數張數、不讀尺寸（較快）：
    python analysis\\count_dataset.py --no_size
"""
import argparse
import os
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 專案根目錄

# 與 datasets.py 相同的路徑設定：(原始影像資料夾, 切分後資料夾)
DATASETS = {
    "ucmerced": ("data/uncompressed/UCMerced_LandUse/Images", "data/splitted/ucmerced"),
    "aid":      ("data/uncompressed/AID/data",                "data/splitted/aid"),
    "pattern":  ("data/uncompressed/PatternNet/PatternNet/images", "data/splitted/pattern"),
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def list_images(folder):
    """回傳 {類別名稱: [影像路徑, ...]}；類別＝第一層子資料夾名稱（ImageFolder 也是這樣定義標籤）。"""
    out = {}
    if not os.path.isdir(folder):
        return out
    for cls in sorted(os.listdir(folder)):
        d = os.path.join(folder, cls)
        if os.path.isdir(d):
            out[cls] = [os.path.join(d, f) for f in sorted(os.listdir(d))
                        if os.path.splitext(f)[1].lower() in IMG_EXT]
    return out


def image_sizes(paths):
    """讀每張影像的寬 × 高（Pillow 只讀檔頭，不解碼整張圖，速度快）。"""
    from PIL import Image
    c = Counter()
    for p in paths:
        try:
            with Image.open(p) as im:
                c[f"{im.size[0]}x{im.size[1]}"] += 1
        except Exception:                      # 壞檔或非影像檔
            c["無法讀取"] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--no_size", action="store_true", help="不讀影像尺寸")
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "results", "dataset_stats")
    os.makedirs(out_dir, exist_ok=True)
    summary = []

    for name in args.datasets:
        raw_rel, split_rel = DATASETS[name]
        raw = list_images(os.path.join(ROOT, raw_rel))
        tr = list_images(os.path.join(ROOT, split_rel, "train"))
        va = list_images(os.path.join(ROOT, split_rel, "val"))
        print("=" * 70)
        print(f"[{name}]  原始資料夾：{raw_rel}")
        if not raw:
            print("  找不到原始影像資料夾，略過")
            continue

        # ---- 每類張數 ----
        rows = []
        for cls, files in raw.items():
            n_tr, n_va = len(tr.get(cls, [])), len(va.get(cls, []))
            rows.append({"class": cls, "raw": len(files), "train": n_tr, "val": n_va,
                         "val_ratio": round(n_va / (n_tr + n_va), 4) if n_tr + n_va else None})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out_dir, f"{name}-per_class.csv"), index=False, encoding="utf-8-sig")
        print(df.to_string(index=False))

        # ---- 彙總 ----
        n_raw = int(df["raw"].sum())
        info = {"dataset": name, "n_classes": len(df), "n_images": n_raw,
                "min_per_class": int(df["raw"].min()), "max_per_class": int(df["raw"].max()),
                "n_train": int(df["train"].sum()), "n_val": int(df["val"].sum())}
        # 切分後總數應等於原始總數；類別資料夾也應一致
        info["split_matches_raw"] = (info["n_train"] + info["n_val"] == n_raw) and set(tr) == set(raw) == set(va)
        if not args.no_size:
            sizes = image_sizes([p for fs in raw.values() for p in fs])
            info["image_sizes"] = "; ".join(f"{k}: {v}" for k, v in sizes.most_common())
        exts = Counter(os.path.splitext(p)[1].lower() for fs in raw.values() for p in fs)
        info["file_types"] = "; ".join(f"{k}: {v}" for k, v in exts.most_common())
        summary.append(info)
        print("\n  " + "\n  ".join(f"{k}: {v}" for k, v in info.items()))

    if summary:
        pd.DataFrame(summary).to_csv(os.path.join(out_dir, "summary.csv"), index=False, encoding="utf-8-sig")
        print("\n[INFO]  已輸出到", out_dir)


if __name__ == "__main__":
    main()
