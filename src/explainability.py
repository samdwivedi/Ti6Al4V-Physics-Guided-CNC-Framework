"""Exact coalitional SHAP attribution for all 4 targets (VB, Kz, Ra, Rz).

Because |F| = 4 ({Vc, f, ap, tc}) yields only 2^4 = 16 subsets, Shapley values are
computed analytically without Monte Carlo sampling approximation (Report Section 4.4, Eq. 24).

Implementation optimization:
  All n x n background-intervened rows for each of the 2^F = 16 coalitions are evaluated
  in a single vectorized `model.predict()` call, reducing model evaluations from 1,280 to 16
  while preserving machine-precision exactness (max additivity error < 1e-12).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd

FEATURE_NAMES = ["Vc", "f", "ap", "tc"]
FEATURE_LABELS = [
    "Cutting Speed ($V_c$)",
    "Feed Rate ($f$)",
    "Depth of Cut ($a_p$)",
    "Cutting Time ($t_c$)",
]


def exact_shap_values(model, X_data: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Compute exact coalitional Shapley values for all samples and features.

    Returns:
        (shap_values [n, F], base_value phi_0, max_additivity_error)
    """
    X_arr = np.asarray(X_data, dtype=float)
    n, F = X_arr.shape
    num_masks = 1 << F

    # Precompute E[f(X) | X_S = x_i,S] for every coalition bitmask S in [0, 2^F - 1]
    # Base tiled array of shape (n, n, F): block i has background rows X_arr
    base_tile = np.broadcast_to(X_arr[None, :, :], (n, n, F)).copy()
    coalition_vals = np.zeros((num_masks, n), dtype=float)

    for mask in range(num_masks):
        X_batch = base_tile.copy()
        for f_idx in range(F):
            if mask & (1 << f_idx):
                X_batch[:, :, f_idx] = X_arr[:, f_idx][:, None]
        preds_batch = np.asarray(model.predict(X_batch.reshape(n * n, F)), dtype=float)
        coalition_vals[mask] = preds_batch.reshape(n, n).mean(axis=1)

    # Exact Shapley weighted marginal contributions across all subsets S not containing j
    fact = [math.factorial(k) for k in range(F + 1)]
    shap_vals = np.zeros((n, F), dtype=float)
    for j in range(F):
        bit_j = 1 << j
        for mask in range(num_masks):
            if mask & bit_j:
                continue
            r = mask.bit_count()
            w = (fact[r] * fact[F - r - 1]) / fact[F]
            shap_vals[:, j] += w * (coalition_vals[mask | bit_j] - coalition_vals[mask])

    preds = np.asarray(model.predict(X_arr), dtype=float)
    base_val = float(coalition_vals[0, 0])
    max_err = float(np.max(np.abs((base_val + shap_vals.sum(axis=1)) - preds)))
    return shap_vals, base_val, max_err


def compute_all_shap(
    models_by_target: Dict[str, object],
    X_raw: np.ndarray,
    run_orders: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, pd.DataFrame], pd.DataFrame, Dict[str, float]]:
    """Run exact coalitional SHAP across VB, Kz, Ra, and Rz."""
    shap_arrays: Dict[str, np.ndarray] = {}
    local_dfs: Dict[str, pd.DataFrame] = {}
    global_rows = []
    additivity_errors: Dict[str, float] = {}

    for target, mdl in models_by_target.items():
        sv, base_val, max_err = exact_shap_values(mdl, X_raw)
        shap_arrays[target] = sv
        additivity_errors[target] = max_err

        preds = np.asarray(mdl.predict(X_raw), dtype=float)
        df_loc = pd.DataFrame({
            "RunOrder": run_orders,
            "Base_Value_phi0": base_val,
            "Predicted_y": preds,
            "SHAP_Vc": sv[:, 0],
            "SHAP_f": sv[:, 1],
            "SHAP_ap": sv[:, 2],
            "SHAP_tc": sv[:, 3],
            "Reconstructed_y": base_val + sv.sum(axis=1),
        })
        local_dfs[target] = df_loc

        imp = np.mean(np.abs(sv), axis=0)
        total_imp = float(np.sum(imp)) + 1e-12
        for k, fname in enumerate(FEATURE_NAMES):
            global_rows.append({
                "Target": target,
                "Feature": fname,
                "Mean_Abs_SHAP": float(imp[k]),
                "Mean_Signed_SHAP": float(np.mean(sv[:, k])),
                "Relative_Importance_pct": float(100.0 * imp[k] / total_imp),
                "Max_Additivity_Error": max_err,
            })

    return shap_arrays, local_dfs, pd.DataFrame(global_rows), additivity_errors
