"""Baseline machine-learning regressors: RBF-SVR, Random Forest, and LSBoost.

All three models preserve the exact recovered implementations and hyperparameters
documented in Report Sections 4.3.3–4.3.5 (Table 5).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


class RBFSVR:
    """Support Vector Regression with Radial Basis Function kernel and quadratic epsilon loss."""

    def __init__(
        self,
        C: float = 5.0,
        gamma: float = 0.25,
        epsilon: float = 0.1,
        maxiter: int = 200,
    ) -> None:
        self.C = C
        self.gamma = gamma
        self.epsilon = epsilon
        self.maxiter = maxiter

    def _kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        return np.exp(-self.gamma * cdist(X1, X2, "sqeuclidean"))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RBFSVR":
        self.X_tr = np.asarray(X, dtype=float).copy()
        y_arr = np.asarray(y, dtype=float)
        self.y_mean = float(np.mean(y_arr))
        self.y_std = float(np.std(y_arr) + 1e-8)
        yn = (y_arr - self.y_mean) / self.y_std
        K = self._kernel(self.X_tr, self.X_tr)
        n = len(yn)

        def obj(params: np.ndarray) -> float:
            a = params[:n]
            b = params[n]
            err = np.abs(K @ a + b - yn) - self.epsilon
            viol = np.where(err > 0.0, err, 0.0)
            return float(0.5 * (a @ (K @ a)) + self.C * np.sum(viol ** 2))

        res = minimize(obj, np.zeros(n + 1), method="BFGS", options={"maxiter": self.maxiter})
        self.a = res.x[:n]
        self.b = float(res.x[n])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        return (self._kernel(X_arr, self.X_tr) @ self.a + self.b) * self.y_std + self.y_mean


class CARTTree:
    """Variance-minimizing CART regression tree."""

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_leaf: int = 2,
        max_features: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.default_rng(42)

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> dict:
        n, p = X.shape
        if depth >= self.max_depth or n <= 2 * self.min_samples_leaf or np.std(y) < 1e-8:
            return {"leaf": True, "val": float(np.mean(y))}
        feats = np.arange(p)
        if self.max_features is not None and self.max_features < p:
            feats = self.rng.choice(p, size=self.max_features, replace=False)
        best_sse = float("inf")
        best_f = None
        best_t = None
        for f in feats:
            vals = np.unique(X[:, f])
            if len(vals) < 2:
                continue
            for t in 0.5 * (vals[:-1] + vals[1:]):
                left = y[X[:, f] <= t]
                right = y[X[:, f] > t]
                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue
                sse = float(np.sum((left - left.mean()) ** 2) + np.sum((right - right.mean()) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best_f = int(f)
                    best_t = float(t)
        if best_f is None:
            return {"leaf": True, "val": float(np.mean(y))}
        m = X[:, best_f] <= best_t
        return {
            "leaf": False,
            "feat": best_f,
            "thresh": best_t,
            "left": self._build(X[m], y[m], depth + 1),
            "right": self._build(X[~m], y[~m], depth + 1),
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CARTTree":
        self.tree = self._build(np.asarray(X, dtype=float), np.asarray(y, dtype=float), 0)
        return self

    def _pred_one(self, x: np.ndarray, node: dict) -> float:
        if node["leaf"]:
            return node["val"]
        return self._pred_one(x, node["left"] if x[node["feat"]] <= node["thresh"] else node["right"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        return np.array([self._pred_one(x, self.tree) for x in X_arr], dtype=float)


class RandomForestReg:
    """Bootstrap-aggregated Random Forest regressor."""

    def __init__(
        self,
        n_estimators: int = 60,
        max_depth: int = 4,
        min_samples_leaf: int = 2,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestReg":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        n, p = X_arr.shape
        mf = max(2, int(math.sqrt(p)))
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            self.trees.append(
                CARTTree(self.max_depth, self.min_samples_leaf, mf, rng).fit(X_arr[idx], y_arr[idx])
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean([t.predict(X) for t in self.trees], axis=0)


class LSBoostReg:
    """Least-Squares Gradient Boosting (LSBoost) regressor."""

    def __init__(
        self,
        n_estimators: int = 45,
        learning_rate: float = 0.08,
        max_depth: int = 2,
        min_samples_leaf: int = 2,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LSBoostReg":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        self.init_val = float(np.mean(y_arr))
        pred = np.full(len(y_arr), self.init_val, dtype=float)
        self.trees = []
        for _ in range(self.n_estimators):
            t = CARTTree(self.max_depth, self.min_samples_leaf, None, rng).fit(X_arr, y_arr - pred)
            pred = pred + self.learning_rate * t.predict(X_arr)
            self.trees.append(t)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        pred = np.full(len(X_arr), self.init_val, dtype=float)
        for t in self.trees:
            pred = pred + self.learning_rate * t.predict(X_arr)
        return pred
