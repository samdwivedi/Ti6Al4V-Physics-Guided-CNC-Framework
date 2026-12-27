"""Evaluation metrics and rank/linear correlation utilities."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    p_features: int = 4,
    zero_floor: float = 1e-6,
) -> Dict[str, float]:
    """Compute RMSE, MAE, MSE, R2, Adjusted R2, and zero-safe MAPE (%)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    err = yp - yt
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-12))
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / max(1, (n - p_features - 1)))
    denom = np.clip(np.abs(yt), zero_floor, None)
    mape = float(100.0 * np.mean(np.abs((yt - yp) / denom)))
    return {
        "RMSE": rmse,
        "MAE": mae,
        "MSE": mse,
        "R2": r2,
        "Adj_R2": adj_r2,
        "MAPE": mape,
    }


def compute_correlation_matrices(
    df: pd.DataFrame, columns: list[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Pearson and Spearman correlation matrices alongside two-sided p-values."""
    k = len(columns)
    pear_r = np.ones((k, k), dtype=float)
    pear_p = np.zeros((k, k), dtype=float)
    spear_r = np.ones((k, k), dtype=float)
    spear_p = np.zeros((k, k), dtype=float)

    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            xi = df[columns[i]].values.astype(float)
            xj = df[columns[j]].values.astype(float)
            pr, pp = stats.pearsonr(xi, xj)
            sr, sp = stats.spearmanr(xi, xj)
            pear_r[i, j], pear_p[i, j] = float(pr), float(pp)
            spear_r[i, j], spear_p[i, j] = float(sr), float(sp)

    return (
        pd.DataFrame(pear_r, index=columns, columns=columns),
        pd.DataFrame(pear_p, index=columns, columns=columns),
        pd.DataFrame(spear_r, index=columns, columns=columns),
        pd.DataFrame(spear_p, index=columns, columns=columns),
    )
