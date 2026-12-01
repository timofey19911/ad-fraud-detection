from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

FRAUD_MISS_COST = 25.0
FALSE_BAN_COST = 15.0


def recall_at_max_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) > 0 else 0.0


def lift_and_recall_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k_fraction: float = 0.10,
) -> tuple[float, float, float]:
    n_top = max(1, int(len(y_true) * k_fraction))
    top_idx = np.argsort(y_score)[::-1][:n_top]
    base_rate = float(y_true.mean())
    prec_k = float(y_true[top_idx].mean())
    rec_k = float(y_true[top_idx].sum() / max(1, y_true.sum()))
    lift_k = prec_k / base_rate if base_rate > 0 else 0.0
    return lift_k, rec_k, prec_k


def net_savings_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    fraud_miss_cost: float = FRAUD_MISS_COST,
    false_ban_cost: float = FALSE_BAN_COST,
) -> tuple[float, float]:
    """
    Считаем чистую экономию (prevented loss) относительно отсутствия антифрода:
    - Каждый пойманный фрод (TP) экономит fraud_miss_cost (25 у.е.)
    - Каждый ошибочный бан честного объявления (FP) стоит false_ban_cost (15 у.е.)
    """
    pred = y_score >= threshold
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    savings = tp * fraud_miss_cost - fp * false_ban_cost
    return float(savings), float(pred.mean())


def find_optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_thr = 0.5
    best_sav = -1e18
    for thr in thresholds:
        sav, _ = net_savings_at_threshold(y_true, y_score, float(thr))
        if sav > best_sav:
            best_sav = sav
            best_thr = float(thr)
    return best_thr, best_sav


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    pr_auc = float(average_precision_score(y_true, y_score))
    roc_auc = float(roc_auc_score(y_true, y_score))
    brier = float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0)))
    rec_fpr1 = recall_at_max_fpr(y_true, y_score, max_fpr=0.01)
    lift_05, rec_05, prec_05 = lift_and_recall_at_k(y_true, y_score, k_fraction=0.05)
    lift_10, rec_10, _ = lift_and_recall_at_k(y_true, y_score, k_fraction=0.10)

    if threshold is None:
        thr, savings = find_optimal_threshold(y_true, y_score)
        _, blocked_share = net_savings_at_threshold(y_true, y_score, thr)
    else:
        thr = float(threshold)
        savings, blocked_share = net_savings_at_threshold(y_true, y_score, thr)

    y_pred = (y_score >= thr).astype(int)
    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier": brier,
        "recall_at_fpr1": rec_fpr1,
        "prec_at_5pct": prec_05,
        "recall_at_10pct": rec_10,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": thr,
        "net_savings": savings,
        "blocked_share": blocked_share,
    }
