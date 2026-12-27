"""Exact coalitional SHAP attribution for all 4 targets (VB, Kz, Ra, Rz).

Because |F| = 4 ({Vc, f, ap, tc}) yields only 2^4 = 16 subsets, Shapley values are
computed analytically without Monte Carlo sampling approximation (Report Section 4.4, Eq. 24).
"""

from __future__ import annotations

import itertools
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
    """Compute exact coalitional Shapley values for all samples and 4 features.

    Returns:
        (shap_values [n, F], base_value phi_0, max_additivity_error)
    """
    X_arr = np.asarray(X_data, dtype=float)
    n, F = X_arr.shape
    shap_vals = np.zeros((n, F), dtype=float)
    all_feats = list(range(F))

    for j in range(F):
        other = [k for k in all_feats if k != j]
        for r in range(len(other) + 1):
            w = math.factorial(r) * math.factorial(F - r - 1) / math.factorial(F)
            for S in itertools.combinations(other, r):
                S_list = list(S)
                for i in range(n):
                    X_bg = X_arr.copy()
                    for idx_f in S_list:
                        X_bg[:, idx_f] = X_arr[i, idx_f]
                    f_S = float(np.mean(model.predict(X_bg)))
                    X_bg[:, j] = X_arr[i, j]
                    f_Sp = float(np.mean(model.predict(X_bg)))
                    shap_vals[i, j] += w * (f_Sp - f_S)

    preds = model.predict(X_arr)
    base_val = float(np.mean(preds))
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

        preds = mdl.predict(X_raw)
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
