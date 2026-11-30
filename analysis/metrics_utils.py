# -*- coding: utf-8 -*-
"""
metrics_utils.py
================
分類指標的純 numpy 實作（不需要 PyTorch、scikit-learn），供 eval_checkpoints.py 使用。

為什麼不用原本的 utils.performance_report？
  1. training.evaluate() 傳入 mode='Macro'（大寫 M），但函式只認小寫 'macro'，
     所以實際回傳的是「加權平均（weighted）」，不是論文說的 macro。
  2. 若某類別從未被預測，Precision 的分母為 0，會產生 nan，F1 也跟著變 nan。
本檔把兩種平均都算出來，並把 0/0 定義為 0（和 scikit-learn 的 zero_division=0 相同）。

符號：
  C       類別數
  cm[i,j] 真實類別 i、被預測成 j 的張數（列＝真實，欄＝預測）
  TP_k    cm[k,k]，第 k 類答對張數
  Precision_k = TP_k / 第 k 欄總和   （模型說是 k 的影像中，有多少真的是 k）
  Recall_k    = TP_k / 第 k 列總和   （真的是 k 的影像中，有多少被找出來）
  F1_k        = 2 P_k R_k / (P_k + R_k)
"""
import math

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def _safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def per_class_report(cm):
    """回傳每一類的 precision、recall、f1、support（陣列）。"""
    tp = np.diag(cm).astype(float)
    pred_sum = cm.sum(axis=0)        # 每一欄：被預測成該類的張數
    true_sum = cm.sum(axis=1)        # 每一列：真實屬於該類的張數（support）
    p = _safe_div(tp, pred_sum)
    r = _safe_div(tp, true_sum)
    f = _safe_div(2 * p * r, p + r)
    return p, r, f, true_sum


def wilson_ci(k, n, z=1.96):
    """
    準確率 k/n 的 95% Wilson 信賴區間。
    意義：驗證集只有 n 張，就算模型不變，換一批同分布的影像，準確率也會有抽樣誤差。
    """
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    den = 1 + z ** 2 / n
    mid = (ph + z ** 2 / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return (mid - half, mid + half)


def cohen_kappa(cm):
    """
    Cohen's kappa：扣掉「碰巧猜對」後的一致程度，遙測分類常用。
    kappa = (p_o − p_e) / (1 − p_e)，p_o = 準確率，p_e = Σ_k (列和_k × 欄和_k) / N²
    """
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def summarize(y_true, y_pred, n_classes, probs=None):
    """
    一次算出報告需要的指標。
    probs：每張影像對每一類的 softmax 機率（N × C），有提供才算 top-5 與交叉熵。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, n_classes)
    p, r, f, s = per_class_report(cm)
    n = int(cm.sum())
    k = int(np.trace(cm))
    lo, hi = wilson_ci(k, n)
    out = {
        "n_val": n,
        "accuracy": k / n,                               # Overall Accuracy（OA）＝論文的 VA
        "acc_ci95_low": lo,
        "acc_ci95_high": hi,
        "macro_precision": p.mean(),                     # 每類等權平均（論文 P）
        "macro_recall": r.mean(),                        # 每類等權平均（論文 R；也就是 AA，平均每類準確率）
        "macro_f1": f.mean(),                            # 每類 F1 的平均
        "weighted_precision": (p * s).sum() / s.sum(),   # 依各類張數加權（原程式實際回傳的是這組）
        "weighted_recall": (r * s).sum() / s.sum(),
        "weighted_f1": (f * s).sum() / s.sum(),
        "kappa": cohen_kappa(cm),
        "n_classes_never_predicted": int((cm.sum(axis=0) == 0).sum()),  # 模型從來沒選過的類別數
    }
    if probs is not None:
        probs = np.asarray(probs, float)
        top5 = np.argsort(-probs, axis=1)[:, :5]
        out["top5_accuracy"] = float((top5 == y_true[:, None]).any(axis=1).mean())
        # 每張影像的交叉熵 −ln p(正確類別)，取平均＝標準的 mean cross-entropy
        out["mean_cross_entropy"] = float(-np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1)).mean())
    return out, cm, (p, r, f, s)


def mcnemar_exact(correct_a, correct_b):
    """
    McNemar 精確檢定：同一份驗證集上，比較兩個模型的對錯是否有顯著差異。
      b = A 對、B 錯 的張數
      c = A 錯、B 對 的張數
    虛無假設：b 與 c 機率相同（兩模型一樣好）。兩人都對或都錯的影像不提供差異資訊。
    p 值 = 2 × P(Binomial(b + c, 0.5) ≤ min(b, c))，上限 1。
    適用前提：兩個模型評估的是「同一批、同一順序」的影像。
    """
    a = np.asarray(correct_a, bool)
    b_ = np.asarray(correct_b, bool)
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return b, c, min(1.0, 2 * tail)
