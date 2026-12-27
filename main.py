"""Single reproducible CLI entry point for the Ti-6Al-4V Physics-Guided ML pipeline.

Usage:
    python main.py                  # Run complete pipeline (all stages)
    python main.py --stage validate # Run dataset validation only
    python main.py --stage loocv    # Run strict 20-fold LOOCV only
    python main.py --stage shap     # Run exact coalitional SHAP only
    python main.py --stage ppo      # Run PPO adaptive optimization only
    python main.py --stage sa       # Run Sa sensitivity analysis only
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.cross_validation import run_full_loocv, run_loocv_for_target
from src.data_loader import load_primary_dataset, load_sa_sensitivity_dataset
from src.data_validation import validate_dataset
from src.explainability import compute_all_shap
from src.llm_advisory import build_advisory_payload, query_qwen_advisory
from src.metrics import compute_correlation_matrices
from src.optimization import run_ppo_optimization
from src.physics_features import build_physics_dataframe
from src.pinn_model import PhysicsGuidedPINN
from src.utils import ensure_dir, load_configs, resolve_path, save_json, set_global_seed
from src.visualization import (
    plot_architecture_diagram,
    plot_ccd_and_run78,
    plot_correlation_matrices,
    plot_distributions_and_boxplots,
    plot_eda_dashboard,
    plot_model_comparison,
    plot_ppo_optimization,
    plot_pred_vs_measured_vb,
    plot_residuals_profile,
    plot_sa_sensitivity,
    plot_shap_global,
    plot_shap_local_and_dependence,
)


def train_full_pinn_surrogates(df: pd.DataFrame, model_cfg: dict) -> Dict[str, PhysicsGuidedPINN]:
    """Train full-dataset PINN surrogates for SHAP, PPO, and serialization."""
    X_raw = df[["Vc", "f", "ap", "Time_s"]].values.astype(float)
    p = model_cfg["models"]["PINN"]
    models: Dict[str, PhysicsGuidedPINN] = {}
    for target, ttype in [("VB", "wear"), ("Kz", "wear"), ("Ra", "roughness"), ("Rz", "roughness")]:
        mdl = PhysicsGuidedPINN(
            hidden=int(p["hidden"]),
            lambda_phys=float(p["lambda_phys"]),
            lambda_c=float(p["lambda_c"]),
            l2=float(p["l2"]),
            backbone_ridge=float(p["backbone_ridge"]),
            n_collocation=int(p["n_collocation"]),
            delta_ap=float(p["delta_ap"]),
            delta_f=float(p["delta_f"]),
            residual_clip=float(p["residual_clip"]),
            maxiter=int(p["maxiter"]),
            target_type=ttype,
            seed=int(p["base_seed"]),
        ).fit(X_raw, df[target].values.astype(float))
        models[target] = mdl
    return models


def run_pipeline(stage: str = "all") -> None:
    t0 = time.time()
    cfg, mcfg = load_configs()
    set_global_seed(int(cfg["project"]["random_seed"]))
    dpi = int(cfg["visualization"]["dpi"])

    processed_dir = ensure_dir(cfg["paths"]["processed_dir"])
    metrics_dir = ensure_dir(cfg["paths"]["metrics_dir"])
    preds_dir = ensure_dir(cfg["paths"]["predictions_dir"])
    fig_dir = ensure_dir(cfg["paths"]["figures_dir"])
    shap_dir = ensure_dir(cfg["paths"]["shap_dir"])
    opt_dir = ensure_dir(cfg["paths"]["optimization_dir"])
    rep_dir = ensure_dir(cfg["paths"]["reports_dir"])
    models_dir = ensure_dir(cfg["paths"]["models_dir"])

    log_lines = [
        f"Execution started: {datetime.now().isoformat(timespec='seconds')}",
        f"Requested stage: {stage}",
    ]

    df = load_primary_dataset()
    df_comp, df_est, _ = load_sa_sensitivity_dataset()

    # 1. Dataset Validation & Processed Exports
    if stage in ("all", "validate", "eda"):
        audit = validate_dataset()
        save_json(audit, processed_dir / "dataset_audit.json")
        df.to_csv(processed_dir / "primary_measured_dataset.csv", index=False)
        df_comp.to_csv(processed_dir / "sa_sensitivity_dataset.csv", index=False)
        log_lines.append(f"[validate] All integrity checks passed: {audit['all_checks_passed']} (SHA-256: {audit['sha256'][:12]}...)")

    # 2. Physics Features & EDA Figures
    if stage in ("all", "features", "eda"):
        df_phys = build_physics_dataframe(df, r_n=float(cfg["experimental_setup"]["nose_radius_mm"]))
        df_phys.to_csv(processed_dir / "physics_features_dataset.csv", index=False)

        pear_r, _, spear_r, _ = compute_correlation_matrices(df, ["Vc", "f", "ap", "Time_s", "VB", "Kz", "Ra", "Rz", "Sa", "Sz"])
        pear_r.to_csv(metrics_dir / "pearson_correlation_matrix.csv")
        spear_r.to_csv(metrics_dir / "spearman_correlation_matrix.csv")

        plot_eda_dashboard(df, fig_dir / "fig_01_eda_dashboard.png", dpi=dpi)
        plot_distributions_and_boxplots(df, fig_dir / "fig_02_distributions_boxplots.png", dpi=dpi)
        plot_correlation_matrices(df, fig_dir / "fig_03_correlation_matrices.png", dpi=dpi)
        plot_ccd_and_run78(df, fig_dir / "fig_04_ccd_design_and_responses.png", dpi=dpi)
        plot_architecture_diagram(fig_dir / "fig_12_architecture_diagram.png", dpi=dpi)
        log_lines.append("[eda/features] Generated physics features CSV, correlation matrices, and 5 EDA/architecture figures (300 DPI).")

    # 3. Strict 20-Fold LOOCV
    if stage in ("all", "loocv"):
        loocv_res, summary_df, comp_df = run_full_loocv(df, model_cfg=mcfg["models"])
        summary_df.to_csv(metrics_dir / "loocv_metrics_summary.csv", index=False)
        comp_df.to_csv(metrics_dir / "report_vs_reproduced_comparison.csv", index=False)
        for target, payload in loocv_res.items():
            payload["fold_df"].to_csv(preds_dir / f"loocv_predictions_{target}.csv", index=False)

        plot_pred_vs_measured_vb(loocv_res, fig_dir / "fig_05_pred_vs_meas_vb.png", dpi=dpi)
        plot_model_comparison(loocv_res, fig_dir / "fig_06_model_comparison_metrics.png", dpi=dpi)
        plot_residuals_profile(loocv_res, fig_dir / "fig_07_residuals_profile_vb.png", dpi=dpi)
        max_rmse_diff = float(comp_df["Diff_RMSE"].abs().max())
        log_lines.append(f"[loocv] Completed 20-fold LOOCV across 5 models x 4 targets. Max |RMSE diff vs Report Table 6| = {max_rmse_diff:.4f}.")

    # 4. Full PINN Surrogates + Exact Coalitional SHAP (All 4 Targets)
    pinn_models = None
    shap_global_df = None
    if stage in ("all", "shap", "ppo", "advisory"):
        pinn_models = train_full_pinn_surrogates(df, mcfg)
        pinn_meta = {}
        for target, mdl in pinn_models.items():
            mdl.save(models_dir / f"pinn_{target}.npz")
            pinn_meta[target] = {
                "phys_beta": [float(x) for x in mdl.phys_beta],
                "loss_components": mdl.loss_components_,
            }
        save_json(pinn_meta, models_dir / "pinn_surrogate_metadata.json")
        log_lines.append("[models] Saved trained PINN surrogates (VB, Kz, Ra, Rz) to models/.")

    if stage in ("all", "shap", "advisory"):
        X_raw = df[["Vc", "f", "ap", "Time_s"]].values.astype(float)
        shap_arrays, local_dfs, shap_global_df, add_errs = compute_all_shap(
            pinn_models, X_raw, df["RunOrder"].values
        )
        shap_global_df.to_csv(shap_dir / "shap_global_importance.csv", index=False)
        for target, ldf in local_dfs.items():
            ldf.to_csv(shap_dir / f"shap_local_{target}.csv", index=False)
        plot_shap_global(shap_arrays, fig_dir / "fig_08_shap_global_importance.png", dpi=dpi)
        plot_shap_local_and_dependence(shap_arrays, df, fig_dir / "fig_09_shap_local_summary.png", dpi=dpi)
        log_lines.append(f"[shap] Exact coalitional SHAP computed for VB, Kz, Ra, Rz. Max additivity error = {max(add_errs.values()):.2e}.")

    # 5. PPO Adaptive Optimization + Qwen2.5-7B-Instruct HITL Advisory
    if stage in ("all", "ppo", "advisory"):
        rec, hist_df, pareto_df = run_ppo_optimization(
            df,
            pinn_models,
            ppo_cfg=mcfg["ppo"],
            diameter_mm=float(cfg["experimental_setup"]["workpiece_diameter_mm"]),
            cutting_length_mm=float(cfg["experimental_setup"]["cutting_length_mm"]),
        )
        save_json(rec, opt_dir / "ppo_recommendation.json")
        hist_df.to_csv(opt_dir / "ppo_training_history.csv", index=False)
        pareto_df.to_csv(opt_dir / "ppo_pareto_candidates.csv", index=False)
        plot_ppo_optimization(hist_df, pareto_df, rec, fig_dir / "fig_10_ppo_optimization.png", dpi=dpi)
        opt = rec["ppo_optimal_compromise_surrogate"]
        log_lines.append(
            f"[ppo] Optimal surrogate compromise: Vc={opt['Vc']:.2f} m/min, f={opt['f']:.4f} mm/rev, "
            f"ap={opt['ap']:.3f} mm -> VB={opt['VB']:.2f} um, Ra={opt['Ra']:.3f} um, MRR={opt['MRR']:.1f} mm^3/s."
        )

        if shap_global_df is None:
            shap_global_df = pd.read_csv(shap_dir / "shap_global_importance.csv")
        payload = build_advisory_payload(rec, shap_global_df)
        advisory = query_qwen_advisory(payload)
        save_json(advisory, opt_dir / "llm_hitl_advisory.json")
        (opt_dir / "llm_hitl_advisory.md").write_text(advisory["advisory_text"] + "\n", encoding="utf-8")
        log_lines.append("[advisory] Generated Qwen2.5-7B-Instruct HITL advisory JSON & Markdown brief (G-code disabled).")

    # 6. Separate Sa Sensitivity Analysis (Original vs Trend-Estimated Runs 7 & 8)
    if stage in ("all", "sa", "sa_sensitivity"):
        X_raw = df_comp[["Vc", "f", "ap", "Time_s"]].values.astype(float)
        runs = df_comp["RunOrder"].values
        _, _, m_orig, fold_orig = run_loocv_for_target(
            X_raw, df_comp["Sa_original_measured"].values, target_type="roughness", model_cfg=mcfg["models"], run_orders=runs
        )
        _, _, m_est, fold_est = run_loocv_for_target(
            X_raw, df_comp["Sa_trend_estimate_NOT_MEASURED"].values, target_type="roughness", model_cfg=mcfg["models"], run_orders=runs
        )
        fold_orig.to_csv(preds_dir / "loocv_predictions_Sa_original_measured.csv", index=False)
        fold_est.to_csv(preds_dir / "loocv_predictions_Sa_trend_estimate_NOT_MEASURED.csv", index=False)

        sa_rows = []
        for m in m_orig:
            sa_rows.append({"Scenario": "Original_Measured_Sa", "Model": m, **m_orig[m]})
            sa_rows.append({"Scenario": "Trend_Estimated_Sa_NOT_MEASURED_Runs7_8", "Model": m, **m_est[m]})
        pd.DataFrame(sa_rows).to_csv(metrics_dir / "sa_sensitivity_loocv_metrics.csv", index=False)
        plot_sa_sensitivity(df_comp, m_orig, m_est, fig_dir / "fig_11_sa_sensitivity_comparison.png", dpi=dpi)
        log_lines.append("[sa_sensitivity] Completed separate Original vs. Trend-Estimated Sa sensitivity workflow.")

    elapsed = time.time() - t0
    log_lines.append(f"Pipeline finished in {elapsed:.2f} s.")
    (rep_dir / "execution_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "validate", "eda", "features", "loocv", "shap", "ppo", "advisory", "sa", "sa_sensitivity"],
        help="Pipeline stage to run (default: all)",
    )
    args = parser.parse_args()
    run_pipeline(stage=args.stage)


if __name__ == "__main__":
    main()
