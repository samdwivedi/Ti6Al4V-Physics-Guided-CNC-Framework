"""Force-Free Physics-Informed Symbolic Regression Ensemble (PISRE-NF).

Adapted from Maciel et al. (2026) and documented in Report Section 4.3.2 (Eqs. 4.16–4.17):
  - Branch A: Generalized Taylor power law fitted via Ridge regression in log-space (lambda=0.5).
  - Branch C: Ridge regression in ln(1 + y) space over the 8 standardized physics features (alpha=1.5).
  - Local weighting: Inverse-variance weighting over the k=5 nearest training neighbors in
    standardized raw-input space.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy.spatial.distance import cdist

from src.physics_features import PHYSICS_FEATURE_NAMES, build_physics_features


class PISRENF:
    """Force-Free Physics-Informed Symbolic Regression Ensemble."""

    def __init__(
        self,
        alpha: float = 1.5,
        branch_a_ridge: float = 0.5,
        k_neighbors: int = 5,
    ) -> None:
        self.alpha = alpha
        self.branch_a_ridge = branch_a_ridge
        self.k_neighbors = k_neighbors

    def fit(self, X_raw_tr: np.ndarray, y_tr: np.ndarray) -> "PISRENF":
        X_raw_tr = np.asarray(X_raw_tr, dtype=float)
        y_tr = np.asarray(y_tr, dtype=float)

        # Branch A: Generalized Taylor power law in log-space
        logX = np.column_stack([np.ones(len(X_raw_tr)), np.log(np.clip(X_raw_tr, 1e-6, None))])
        logy = np.log(np.clip(y_tr, 1e-6, None))
        I_reg = np.eye(logX.shape[1])
        I_reg[0, 0] = 0.0
        self.theta_A = np.linalg.solve(logX.T @ logX + self.branch_a_ridge * I_reg, logX.T @ logy)

        # Branch C: ln(1 + y) Ridge over 8 standardized physics features
        Xp = build_physics_features(X_raw_tr)
        self.xp_mu = Xp.mean(axis=0)
        self.xp_sd = Xp.std(axis=0) + 1e-8
        Xd = np.column_stack([np.ones(len(Xp)), (Xp - self.xp_mu) / self.xp_sd])
        I_c = np.eye(Xd.shape[1])
        I_c[0, 0] = 0.0
        self.w_C = np.linalg.solve(
            Xd.T @ Xd + self.alpha * I_c,
            Xd.T @ np.log1p(np.clip(y_tr, 0.0, None)),
        )

        # Local training residuals for k-NN inverse-variance weighting
        self.xraw_mu = X_raw_tr.mean(axis=0)
        self.xraw_sd = X_raw_tr.std(axis=0) + 1e-8
        self.X_tr_std = (X_raw_tr - self.xraw_mu) / self.xraw_sd
        self.res_A = y_tr - self._pred_A(X_raw_tr)
        self.res_C = y_tr - self._pred_C(X_raw_tr)
        return self

    def _pred_A(self, X_in: np.ndarray) -> np.ndarray:
        logX = np.column_stack([np.ones(len(X_in)), np.log(np.clip(X_in, 1e-6, None))])
        return np.exp(np.clip(logX @ self.theta_A, -10.0, 10.0))

    def _pred_C(self, X_in: np.ndarray) -> np.ndarray:
        Xp = build_physics_features(X_in)
        Xd = np.column_stack([np.ones(len(Xp)), (Xp - self.xp_mu) / self.xp_sd])
        return np.expm1(np.clip(Xd @ self.w_C, 0.0, 10.0))

    def predict(self, X_te: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X_te, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        pA = self._pred_A(X_arr)
        pC = self._pred_C(X_arr)
        dists = cdist((X_arr - self.xraw_mu) / self.xraw_sd, self.X_tr_std, "euclidean")
        preds = np.zeros(len(X_arr), dtype=float)
        k = min(self.k_neighbors, len(self.X_tr_std))
        for i in range(len(X_arr)):
            nn = np.argsort(dists[i])[:k]
            vA = float(np.var(self.res_A[nn])) + 1e-6
            vC = float(np.var(self.res_C[nn])) + 1e-6
            wA = (1.0 / vA) / (1.0 / vA + 1.0 / vC)
            preds[i] = wA * pA[i] + (1.0 - wA) * pC[i]
        return preds

    def export_symbolic_expressions(self, target_name: str = "y") -> Dict[str, Any]:
        """Return human-readable symbolic formulas and fitted coefficients for Branch A and Branch C."""
        if not hasattr(self, "theta_A") or not hasattr(self, "w_C"):
            raise RuntimeError("PISRENF model must be fitted before exporting symbolic expressions.")

        c0 = float(np.exp(self.theta_A[0]))
        a_vc, a_f, a_ap, a_tc = [float(x) for x in self.theta_A[1:5]]
        branch_a_formula = (
            f"{target_name}_A = {c0:.4f} * Vc^({a_vc:+.4f}) * f^({a_f:+.4f}) "
            f"* ap^({a_ap:+.4f}) * tc^({a_tc:+.4f})"
        )

        terms = [f"{float(self.w_C[0]):+.4f}"]
        branch_c_coeffs: Dict[str, float] = {"intercept": float(self.w_C[0])}
        for fname, coef in zip(PHYSICS_FEATURE_NAMES, self.w_C[1:]):
            c_val = float(coef)
            branch_c_coeffs[fname] = c_val
            terms.append(f"{c_val:+.4f}*z({fname})")
        branch_c_formula = f"ln(1 + {target_name}_C) = " + " ".join(terms)

        return {
            "target": target_name,
            "branch_a_power_law": {
                "formula": branch_a_formula,
                "prefactor": c0,
                "log_intercept": float(self.theta_A[0]),
                "exponents": {"Vc": a_vc, "f": a_f, "ap": a_ap, "tc": a_tc},
                "ridge_lambda": float(self.branch_a_ridge),
            },
            "branch_c_physics_ridge": {
                "formula": branch_c_formula,
                "coefficients_standardized": branch_c_coeffs,
                "ridge_alpha": float(self.alpha),
            },
            "local_weighting": {
                "method": "k-NN inverse-variance weighting",
                "k_neighbors": int(self.k_neighbors),
            },
        }
