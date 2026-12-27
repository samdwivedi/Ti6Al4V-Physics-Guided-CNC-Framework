"""Physics-Guided Residual Neural Network (PINN) for small-sample Ti-6Al-4V turning.

Architecture (Report Section 4.3.1, Eqs. 4.10–4.15):
  y_hat_PINN(x; theta) = y_phys(x) * exp(clip(f_theta(x_phi_norm), -0.8, 0.8))

Where:
  - y_phys(x) = K * Vc^b1 * f^b2 * ap^b3 * tc^b4 is a ridge-stabilized log-space
    generalized Taylor-Archard / geometric-roughness power-law backbone.
  - f_theta is a compact 8-6-1 tanh MLP over standardized force-free physics features.
  - Composite objective:
      L_total = L_data + lambda_phys * L_physics + lambda_c * L_constraint + l2 * mean(theta^2)
    optimized via L-BFGS-B with N_col = 30 interior CCD collocation points and
    finite-difference monotonicity penalties (dVB/dap >= 0 for wear; dRa/df >= 0 for roughness).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from scipy.optimize import minimize

from src.physics_features import build_physics_features


class PhysicsGuidedPINN:
    """Multiplicative residual Physics-Guided Neural Network."""

    def __init__(
        self,
        hidden: int = 6,
        lambda_phys: float = 0.8,
        lambda_c: float = 0.4,
        l2: float = 0.35,
        backbone_ridge: float = 0.8,
        n_collocation: int = 30,
        delta_ap: float = 0.05,
        delta_f: float = 0.01,
        residual_clip: float = 0.8,
        maxiter: int = 200,
        target_type: str = "wear",
        seed: int = 42,
    ) -> None:
        self.hidden = hidden
        self.lambda_phys = lambda_phys
        self.lambda_c = lambda_c
        self.l2 = l2
        self.backbone_ridge = backbone_ridge
        self.n_collocation = n_collocation
        self.delta_ap = delta_ap
        self.delta_f = delta_f
        self.residual_clip = residual_clip
        self.maxiter = maxiter
        self.target_type = target_type
        self.seed = seed

        self.phys_beta: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.y_scale: float = 1.0
        self.theta: np.ndarray | None = None
        self.loss_components_: Dict[str, float] = {}

    def _unpack(self, theta: np.ndarray, d_in: int):
        h = self.hidden
        W1 = theta[: d_in * h].reshape(d_in, h)
        b1 = theta[d_in * h : d_in * h + h]
        W2 = theta[d_in * h + h : d_in * h + 2 * h].reshape(h, 1)
        b2 = theta[d_in * h + 2 * h : d_in * h + 2 * h + 1]
        return W1, b1, W2, b2

    def _delta_log(self, Xn: np.ndarray, theta: np.ndarray) -> np.ndarray:
        W1, b1, W2, b2 = self._unpack(theta, Xn.shape[1])
        return np.clip((np.tanh(Xn @ W1 + b1) @ W2 + b2).ravel(), -self.residual_clip, self.residual_clip)

    def _phys_prior(self, X_in: np.ndarray) -> np.ndarray:
        logX = np.column_stack([np.ones(len(X_in)), np.log(np.clip(X_in, 1e-6, None))])
        return np.exp(np.clip(logX @ self.phys_beta, -8.0, 8.0))

    def fit(self, X_raw_tr: np.ndarray, y_tr: np.ndarray) -> "PhysicsGuidedPINN":
        X_raw_tr = np.asarray(X_raw_tr, dtype=float)
        y_tr = np.asarray(y_tr, dtype=float)

        # 1. Fit physics power-law backbone in log-space (with Ridge stability)
        logX = np.column_stack([np.ones(len(X_raw_tr)), np.log(np.clip(X_raw_tr, 1e-6, None))])
        I_p = np.eye(logX.shape[1])
        I_p[0, 0] = 0.0
        self.phys_beta = np.linalg.solve(
            logX.T @ logX + self.backbone_ridge * I_p,
            logX.T @ np.log(np.clip(y_tr, 1e-6, None)),
        )
        y_phys_tr = self._phys_prior(X_raw_tr)

        # 2. Physics-derived normalized features (fitted strictly on training fold)
        Xp = build_physics_features(X_raw_tr)
        self.mu = Xp.mean(axis=0)
        self.sd = Xp.std(axis=0) + 1e-8
        Xn = (Xp - self.mu) / self.sd
        self.y_scale = float(np.std(y_tr) + 1e-8)

        # 3. Collocation points inside training CCD domain
        rng = np.random.default_rng(self.seed)
        mins = X_raw_tr.min(axis=0)
        maxs = X_raw_tr.max(axis=0)
        X_col = rng.uniform(mins, maxs, size=(self.n_collocation, 4))
        Xn_col = (build_physics_features(X_col) - self.mu) / self.sd
        y_phys_col = self._phys_prior(X_col)

        X_col_pert = X_col.copy()
        if self.target_type == "wear":
            X_col_pert[:, 2] = np.minimum(X_col_pert[:, 2] + self.delta_ap, maxs[2])
        else:
            X_col_pert[:, 1] = np.minimum(X_col_pert[:, 1] + self.delta_f, maxs[1])
        Xn_col_p = (build_physics_features(X_col_pert) - self.mu) / self.sd
        y_phys_col_p = self._phys_prior(X_col_pert)

        d_in = Xn.shape[1]
        n_params = d_in * self.hidden + 2 * self.hidden + 1
        theta0 = np.zeros(n_params)

        def loss_terms(theta: np.ndarray):
            dl_tr = self._delta_log(Xn, theta)
            y_pred = y_phys_tr * np.exp(dl_tr)
            l_data = float(np.mean(((y_pred - y_tr) / self.y_scale) ** 2))

            dl_col = self._delta_log(Xn_col, theta)
            l_phys = float(np.mean(dl_col ** 2))

            yp_col = y_phys_col * np.exp(dl_col)
            yp_col_p = y_phys_col_p * np.exp(self._delta_log(Xn_col_p, theta))
            l_c = float(np.mean(np.maximum(0.0, (yp_col - yp_col_p) / self.y_scale) ** 2))

            l_reg = float(self.l2 * np.mean(theta ** 2))
            total = l_data + self.lambda_phys * l_phys + self.lambda_c * l_c + l_reg
            return total, l_data, l_phys, l_c, l_reg

        res = minimize(
            lambda th: loss_terms(th)[0],
            theta0,
            method="L-BFGS-B",
            options={"maxiter": self.maxiter},
        )
        self.theta = res.x
        total, l_data, l_phys, l_c, l_reg = loss_terms(self.theta)
        self.loss_components_ = {
            "total_loss": total,
            "data_loss": l_data,
            "physics_loss": l_phys,
            "constraint_loss": l_c,
            "l2_reg_loss": l_reg,
            "nit": int(res.nit),
            "success": bool(res.success),
        }
        return self

    def predict(self, X_te: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X_te, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        Xn = (build_physics_features(X_arr) - self.mu) / self.sd
        return self._phys_prior(X_arr) * np.exp(self._delta_log(Xn, self.theta))

    def predict_physics_backbone(self, X_te: np.ndarray) -> np.ndarray:
        """Return the pure Taylor-Archard / geometric power-law prior prediction."""
        X_arr = np.asarray(X_te, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        return self._phys_prior(X_arr)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            phys_beta=self.phys_beta,
            mu=self.mu,
            sd=self.sd,
            theta=self.theta,
            meta=np.array([self.hidden, self.y_scale, self.residual_clip], dtype=float),
            target_type=np.array([self.target_type]),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "PhysicsGuidedPINN":
        data = np.load(path, allow_pickle=False)
        meta = data["meta"]
        obj = cls(
            hidden=int(meta[0]),
            residual_clip=float(meta[2]),
            target_type=str(data["target_type"][0]),
        )
        obj.phys_beta = data["phys_beta"]
        obj.mu = data["mu"]
        obj.sd = data["sd"]
        obj.y_scale = float(meta[1])
        obj.theta = data["theta"]
        return obj
