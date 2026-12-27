"""Strict Leave-One-Out Cross-Validation (LOOCV) with zero data leakage."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.baseline_models import LSBoostReg, RandomForestReg, RBFSVR
from src.metrics import compute_metrics
from src.pinn_model import PhysicsGuidedPINN
from src.pisre_nf import PISRENF
from src.preprocessing import standardize_fit_transform

MODEL_NAMES = ["SVR", "Random Forest", "LSBoost", "PISRE-NF", "PINN"]

# Reference Table 6 values from SAMEER_DWIVEDI_123ME0004_END REVIEW REPORT.pdf
REPORT_TABLE6_METRICS: Dict[str, Dict[str, Dict[str, float]]] = {
    "VB": {
        "SVR": {"RMSE": 28.74, "MAE": 19.66, "MAPE": 30.7},
        "Random Forest": {"RMSE": 34.06, "MAE": 21.85, "MAPE": 34.8},
        "LSBoost": {"RMSE": 39.14, "MAE": 25.83, "MAPE": 42.7},
        "PISRE-NF": {"RMSE": 31.07, "MAE": 20.93, "MAPE": 30.7},
        "PINN": {"RMSE": 31.86, "MAE": 22.87, "MAPE": 35.3},
    },
    "Kz": {
        "SVR": {"RMSE": 24.89, "MAE": 18.59, "MAPE": 11.2},
        "Random Forest": {"RMSE": 25.57, "MAE": 20.21, "MAPE": 12.2},
        "LSBoost": {"RMSE": 19.22, "MAE": 15.91, "MAPE": 9.6},
        "PISRE-NF": {"RMSE": 26.27, "MAE": 21.77, "MAPE": 12.8},
        "PINN": {"RMSE": 29.32, "MAE": 24.21, "MAPE": 14.3},
    },
    "Ra": {
        "SVR": {"RMSE": 1.329, "MAE": 1.102, "MAPE": 109.0},
        "Random Forest": {"RMSE": 1.370, "MAE": 1.137, "MAPE": 109.8},
        "LSBoost": {"RMSE": 1.492, "MAE": 1.325, "MAPE": 117.8},
        "PISRE-NF": {"RMSE": 1.338, "MAE": 1.015, "MAPE": 91.1},
        "PINN": {"RMSE": 1.306, "MAE": 1.031, "MAPE": 97.3},
    },
    "Rz": {
        "SVR": {"RMSE": 7.936, "MAE": 6.426, "MAPE": 115.8},
        "Random Forest": {"RMSE": 7.901, "MAE": 6.715, "MAPE": 122.3},
        "LSBoost": {"RMSE": 9.309, "MAE": 8.372, "MAPE": 133.2},
        "PISRE-NF": {"RMSE": 8.049, "MAE": 6.354, "MAPE": 100.2},
        "PINN": {"RMSE": 7.868, "MAE": 6.483, "MAPE": 109.5},
    },
}


def run_loocv_for_target(
    X_raw: np.ndarray,
    y: np.ndarray,
    target_type: str = "wear",
    model_cfg: Dict[str, Any] | None = None,
    run_orders: np.ndarray | None = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Dict[str, float]], pd.DataFrame]:
    """Execute strict 20-fold LOOCV for all five models with fold-local scaling.

    Returns:
        y_true, preds_dict, metrics_dict, fold_predictions_df
    """
    X_raw = np.asarray(X_raw, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    if run_orders is None:
        run_orders = np.arange(1, n + 1)

    mcfg = model_cfg or {}
    svr_p = mcfg.get("SVR", {})
    rf_p = mcfg.get("RandomForest", {})
    lsb_p = mcfg.get("LSBoost", {})
    pis_p = mcfg.get("PISRE_NF", {})
    pinn_p = mcfg.get("PINN", {})

    preds: Dict[str, np.ndarray] = {m: np.zeros(n, dtype=float) for m in MODEL_NAMES}

    for i in range(n):
        tr = np.ones(n, dtype=bool)
        tr[i] = False
        X_tr_raw, X_te_raw = X_raw[tr], X_raw[~tr]
        X_tr_s, X_te_s, _, _ = standardize_fit_transform(X_tr_raw, X_te_raw)
        y_tr = y[tr]

        preds["SVR"][i] = RBFSVR(
            C=float(svr_p.get("C", 5.0)),
            gamma=float(svr_p.get("gamma", 0.25)),
            epsilon=float(svr_p.get("epsilon", 0.1)),
            maxiter=int(svr_p.get("maxiter", 200)),
        ).fit(X_tr_s, y_tr).predict(X_te_s)[0]

        preds["Random Forest"][i] = RandomForestReg(
            n_estimators=int(rf_p.get("n_estimators", 60)),
            max_depth=int(rf_p.get("max_depth", 4)),
            min_samples_leaf=int(rf_p.get("min_samples_leaf", 2)),
            seed=int(rf_p.get("base_seed", 42)) + i,
        ).fit(X_tr_s, y_tr).predict(X_te_s)[0]

        preds["LSBoost"][i] = LSBoostReg(
            n_estimators=int(lsb_p.get("n_estimators", 45)),
            learning_rate=float(lsb_p.get("learning_rate", 0.08)),
            max_depth=int(lsb_p.get("max_depth", 2)),
            min_samples_leaf=int(lsb_p.get("min_samples_leaf", 2)),
            seed=int(lsb_p.get("base_seed", 42)) + i,
        ).fit(X_tr_s, y_tr).predict(X_te_s)[0]

        preds["PISRE-NF"][i] = PISRENF(
            alpha=float(pis_p.get("alpha", 1.5)),
            branch_a_ridge=float(pis_p.get("branch_a_ridge", 0.5)),
            k_neighbors=int(pis_p.get("k_neighbors", 5)),
        ).fit(X_tr_raw, y_tr).predict(X_te_raw)[0]

        preds["PINN"][i] = PhysicsGuidedPINN(
            hidden=int(pinn_p.get("hidden", 6)),
            lambda_phys=float(pinn_p.get("lambda_phys", 0.8)),
            lambda_c=float(pinn_p.get("lambda_c", 0.4)),
            l2=float(pinn_p.get("l2", 0.35)),
            backbone_ridge=float(pinn_p.get("backbone_ridge", 0.8)),
            n_collocation=int(pinn_p.get("n_collocation", 30)),
            delta_ap=float(pinn_p.get("delta_ap", 0.05)),
            delta_f=float(pinn_p.get("delta_f", 0.01)),
            residual_clip=float(pinn_p.get("residual_clip", 0.8)),
            maxiter=int(pinn_p.get("maxiter", 200)),
            target_type=target_type,
            seed=int(pinn_p.get("base_seed", 42)) + i,
        ).fit(X_tr_raw, y_tr).predict(X_te_raw)[0]

    metrics = {m: compute_metrics(y, preds[m], p_features=4) for m in MODEL_NAMES}

    # Build fold-level predictions & residuals DataFrame
    fold_df = pd.DataFrame({"Fold": np.arange(1, n + 1), "RunOrder": run_orders, "y_true": y})
    for m in MODEL_NAMES:
        tag = m.replace(" ", "_").replace("-", "_")
        fold_df[f"pred_{tag}"] = preds[m]
        fold_df[f"resid_{tag}"] = preds[m] - y
        fold_df[f"abs_err_{tag}"] = np.abs(preds[m] - y)

    return y, preds, metrics, fold_df


def build_unified_predictions_table(loocv_results: Dict[str, Any]) -> pd.DataFrame:
    """Assemble long-format LOOCV predictions across all targets and models."""
    rows = []
    for target, payload in loocv_results.items():
        y_true = payload["y_true"]
        fold_df = payload["fold_df"]
        run_orders = fold_df["RunOrder"].values
        for m in MODEL_NAMES:
            yp = payload["preds"][m]
            for idx in range(len(y_true)):
                err = float(yp[idx] - y_true[idx])
                rows.append({
                    "Fold": int(idx + 1),
                    "RunOrder": int(run_orders[idx]),
                    "Model": m,
                    "Target": target,
                    "Actual": float(y_true[idx]),
                    "Predicted": float(yp[idx]),
                    "Residual": err,
                    "Absolute_Error": abs(err),
                    "Squared_Error": err ** 2,
                })
    return pd.DataFrame(rows)


def run_full_loocv(
    df: pd.DataFrame,
    model_cfg: Dict[str, Any] | None = None,
    targets: List[Tuple[str, str]] | None = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run LOOCV across all primary targets and compare against Report Table 6."""
    if targets is None:
        targets = [("VB", "wear"), ("Kz", "wear"), ("Ra", "roughness"), ("Rz", "roughness")]

    X_raw = df[["Vc", "f", "ap", "Time_s"]].values.astype(float)
    run_orders = df["RunOrder"].values

    results: Dict[str, Any] = {}
    summary_rows = []
    comparison_rows = []

    for tcol, ttype in targets:
        y_true, preds, mets, fold_df = run_loocv_for_target(
            X_raw, df[tcol].values.astype(float), target_type=ttype, model_cfg=model_cfg, run_orders=run_orders
        )
        results[tcol] = {
            "y_true": y_true,
            "preds": preds,
            "metrics": mets,
            "fold_df": fold_df,
        }
        for m in MODEL_NAMES:
            d = mets[m]
            summary_rows.append({"Target": tcol, "Model": m, **d})
            if tcol in REPORT_TABLE6_METRICS and m in REPORT_TABLE6_METRICS[tcol]:
                rep = REPORT_TABLE6_METRICS[tcol][m]
                comparison_rows.append({
                    "Target": tcol,
                    "Model": m,
                    "Report_RMSE": rep["RMSE"],
                    "Reproduced_RMSE": round(d["RMSE"], 4),
                    "Diff_RMSE": round(d["RMSE"] - rep["RMSE"], 4),
                    "Report_MAE": rep["MAE"],
                    "Reproduced_MAE": round(d["MAE"], 4),
                    "Diff_MAE": round(d["MAE"] - rep["MAE"], 4),
                    "Report_MAPE_pct": rep["MAPE"],
                    "Reproduced_MAPE_pct": round(d["MAPE"], 2),
                    "Diff_MAPE_pct": round(d["MAPE"] - rep["MAPE"], 2),
                })

    return results, pd.DataFrame(summary_rows), pd.DataFrame(comparison_rows)
