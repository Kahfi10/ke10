"""Clinical classification metrics, probability calibration (ECE/Brier), and DeLong/McNemar tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 5,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if yt.size == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    ece = 0.0
    n = float(yt.size)
    for i in range(len(bins) - 1):
        if i == len(bins) - 2:
            in_bin = (yp >= bins[i]) & (yp <= bins[i + 1])
        else:
            in_bin = (yp >= bins[i]) & (yp < bins[i + 1])
        cnt = int(np.sum(in_bin))
        if cnt == 0:
            continue
        acc = float(np.mean(yt[in_bin]))
        conf = float(np.mean(yp[in_bin]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    n_ece_bins: int = 5,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, F1, Sensitivity, Specificity, Brier, and ECE."""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if yt.size == 0:
        return {
            k: float("nan")
            for k in ("auroc", "auprc", "f1", "sensitivity", "specificity", "accuracy", "brier", "ece")
        }

    unique_cls = np.unique(yt)
    auroc = float(roc_auc_score(yt, yp)) if len(unique_cls) == 2 else float("nan")
    auprc = float(average_precision_score(yt, yp)) if len(unique_cls) == 2 else float("nan")

    y_pred = (yp >= threshold).astype(np.int32)
    tp = int(np.sum((y_pred == 1) & (yt == 1)))
    tn = int(np.sum((y_pred == 0) & (yt == 0)))
    fp = int(np.sum((y_pred == 1) & (yt == 0)))
    fn = int(np.sum((y_pred == 0) & (yt == 1)))

    sens = float(tp / max(tp + fn, 1)) if (tp + fn) > 0 else float("nan")
    spec = float(tn / max(tn + fp, 1)) if (tn + fp) > 0 else float("nan")
    acc = float((tp + tn) / max(yt.size, 1))
    f1 = float(f1_score(yt, y_pred, zero_division=0))
    brier = float(brier_score_loss(yt, yp))
    ece = compute_ece(yt, yp, n_bins=min(n_ece_bins, max(3, yt.size // 4)))

    return {
        "auroc": round(auroc, 4) if np.isfinite(auroc) else float("nan"),
        "auprc": round(auprc, 4) if np.isfinite(auprc) else float("nan"),
        "f1": round(f1, 4),
        "sensitivity": round(sens, 4) if np.isfinite(sens) else float("nan"),
        "specificity": round(spec, 4) if np.isfinite(spec) else float("nan"),
        "accuracy": round(acc, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4) if np.isfinite(ece) else float("nan"),
    }


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute midranks for ties in Sun & Xu (2014) fast DeLong."""
    order = np.argsort(x)
    sorted_x = x[order]
    n = x.size
    midranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = midranks
    return out


def _fast_delong(preds_2d: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute correlated AUCs and DeLong covariance matrix across k models."""
    m = int(label_1_count)
    n = preds_2d.shape[1] - m
    pos_preds = preds_2d[:, :m]
    neg_preds = preds_2d[:, m:]
    k = preds_2d.shape[0]

    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midrank(pos_preds[r])
        ty[r] = _compute_midrank(neg_preds[r])
        tz[r] = _compute_midrank(preds_2d[r])

    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01, bias=False) if m > 1 else np.zeros((k, k), dtype=np.float64)
    sy = np.cov(v10, bias=False) if n > 1 else np.zeros((k, k), dtype=np.float64)
    if k == 1:
        sx = np.atleast_2d(sx)
        sy = np.atleast_2d(sy)
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_roc_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
) -> dict[str, float]:
    """Run two-sided correlated DeLong test comparing ROC AUC of model A vs model B."""
    yt = np.asarray(y_true, dtype=np.int32)
    pa = np.asarray(prob_a, dtype=np.float64)
    pb = np.asarray(prob_b, dtype=np.float64)
    if yt.size < 4 or len(np.unique(yt)) < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "z_stat": 0.0, "p_value": 1.0}

    pos_idx = np.flatnonzero(yt == 1)
    neg_idx = np.flatnonzero(yt == 0)
    order = np.concatenate([pos_idx, neg_idx])
    stacked = np.vstack([pa[order], pb[order]])
    aucs, cov = _fast_delong(stacked, label_1_count=len(pos_idx))
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-12:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = diff / float(np.sqrt(var))
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {
        "auc_a": round(float(aucs[0]), 4),
        "auc_b": round(float(aucs[1]), 4),
        "z_stat": round(z_stat, 4),
        "p_value": round(p_val, 5),
    }


def mcnemar_paired_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run paired McNemar exact/chi2 test on binary classifications of A vs B."""
    yt = np.asarray(y_true, dtype=np.int32)
    ca = (np.asarray(prob_a, dtype=np.float64) >= threshold).astype(np.int32) == yt
    cb = (np.asarray(prob_b, dtype=np.float64) >= threshold).astype(np.int32) == yt
    b = int(np.sum(ca & (~cb)))  # A right, B wrong
    c = int(np.sum((~ca) & cb))  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return {"b_a_right": b, "c_b_right": c, "p_value": 1.0}
    if n_disc < 25:
        pval = float(stats.binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    else:
        chi2_stat = ((abs(b - c) - 1.0) ** 2) / float(n_disc)
        pval = float(stats.chi2.sf(chi2_stat, df=1))
    return {"b_a_right": b, "c_b_right": c, "p_value": round(pval, 5)}
