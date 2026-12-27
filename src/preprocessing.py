"""Leakage-free fold-wise preprocessing utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np


class FoldStandardScaler:
    """Z-score scaler strictly fitted inside each cross-validation training fold."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "FoldStandardScaler":
        X_arr = np.asarray(X_train, dtype=float)
        self.mean_ = X_arr.mean(axis=0)
        self.std_ = X_arr.std(axis=0) + self.eps
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FoldStandardScaler must be fitted before calling transform().")
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)


def standardize_fit_transform(
    X_tr: np.ndarray, X_te: np.ndarray, eps: float = 1e-8
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit Z-score statistics on X_tr only and transform both X_tr and X_te."""
    scaler = FoldStandardScaler(eps=eps)
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    return X_tr_s, X_te_s, scaler.mean_, scaler.std_
