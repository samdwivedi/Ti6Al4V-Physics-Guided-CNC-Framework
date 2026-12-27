"""Single reproducible CLI entry point for the Ti-6Al-4V Physics-Guided ML pipeline.

Usage:
    python main.py                  # Run full pipeline (--mode full)
    python main.py --mode quick     # Fast smoke run (validate, features, full surrogates, quick PPO)
    python main.py --mode standard  # Core scientific run (validate, features, LOOCV, SHAP, PPO, HITL)
    python main.py --mode full      # Complete publication run (all stages + 300-DPI figures + checkpoints)
    python main.py --stage loocv    # Run a single pipeline stage
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

import pandas as pd

from src.cross_validation import build_unified_predictions_table, run_full_loocv
from src.data_loader import load_primary_dataset
from src.data_validation import validate_dataset
from src.explainability import compute_all_shap
from src.llm_advisory import build_advisory_payload, query_qwen_advisory
from src.metrics import compute_correlation_matrices
from src.optimization import run_ppo_optimization
from src.physics_features import build_physics_dataframe
from src.pinn_model import PhysicsGuidedPINN
from src.pisre_nf import PISRENF
from src.utils import ensure_dir, load_configs, save_json, set_global_seed
from src.visualization import (
    plot_architecture_diagram,
    plot_ccd_design_and_responses,
    plot_correlation_matrices,
    plot_distributions_and_boxplots,
    plot_eda_dashboard,
    plot_model_comparison,
    plot_ppo_optimization,
    plot_pred_vs_measured_vb,
    plot_residuals_profile,
    plot_shap_global,
    plot_shap_local_and_dependence,
)


def _configure_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ti6al4v_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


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


def export_pisre_symbolic_models(df: pd.DataFrame, model_cfg: dict) -> Dict[str, dict]:
    """Fit full-dataset PISRE-NF models and export interpretable symbolic equations."""
    X_raw = df[["Vc", "f", "ap", "Time_s"]].values.astype(float)
    p = model_cfg["models"]["PISRE_NF"]
    exports: Dict[str, dict] = {}
    for target in ["VB", "Kz", "Ra", "Rz"]:
        mdl = PISRENF(
            alpha=float(p["alpha"]),
            branch_a_ridge=float(p["branch_a_ridge"]),
            k_neighbors=int(p["k_neighbors"]),
        ).fit(X_raw, df[target].values.astype(float))
        exports[target] = mdl.export_symbolic_expressions(target_name=target)
    return exports


def run_pipeline(mode: str = "full", stage: str | None = None) -> Dict[str, float]:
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
    logs_dir = ensure_dir(cfg["paths"].get("logs_dir", "results/logs"))
    models_dir = ensure_dir(cfg["paths"]["models_dir"])

    logger = _configure_logger(logs_dir / "pipeline_execution.log")
    logger.info("Starting Ti-6Al-4V Physics-Guided CNC Framework | mode=%s | stage=%s", mode, stage or "all")

    stage_timings: Dict[str, float] = {}
    run_plots = (mode == "full") or (stage in ("eda", "loocv", "shap", "ppo"))

    df = load_primary_dataset()

    # 1. Dataset Validation & Processed Exports
    if stage in (None, "all", "validate", "eda"):
        ts = time.time()
        audit = validate_dataset()
        save_json(audit, processed_dir / "dataset_audit.json")
        df.to_csv(processed_dir / "primary_measured_dataset.csv", index=False)
        stage_timings["validate"] = round(time.time() - ts, 3)
        logger.info(
            "[validate] Checks passed=%s | SHA-256=%s... | %.2fs",
            audit["all_checks_passed"], audit["sha256"][:12], stage_timings["validate"],
        )

    # 2. Physics Features & EDA Figures
    if stage in (None, "all", "features", "eda"):
        ts = time.time()
        df_phys = build_physics_dataframe(df, r_n=float(cfg["experimental_setup"]["nose_radius_mm"]))
        df_phys.to_csv(processed_dir / "physics_features_dataset.csv", index=False)

        pear_r, _, spear_r, _ = compute_correlation_matrices(
            df, ["Vc", "f", "ap", "Time_s", "VB", "Kz", "Ra", "Rz", "Sa", "Sz"]
        )
        pear_r.to_csv(metrics_dir / "pearson_correlation_matrix.csv")
        spear_r.to_csv(metrics_dir / "spearman_correlation_matrix.csv")

        if run_plots:
            plot_eda_dashboard(df, fig_dir / "fig_01_eda_dashboard.png", dpi=dpi)
            plot_distributions_and_boxplots(df, fig_dir / "fig_02_distributions_boxplots.png", dpi=dpi)
            plot_correlation_matrices(df, fig_dir / "fig_03_correlation_matrices.png", dpi=dpi)
            plot_ccd_design_and_responses(df, fig_dir / "fig_04_ccd_design_and_responses.png", dpi=dpi)
            plot_architecture_diagram(fig_dir / "fig_12_architecture_diagram.png", dpi=dpi)
        stage_timings["features_eda"] = round(time.time() - ts, 3)
        logger.info("[features_eda] Completed physics features & correlations (plots=%s) | %.2fs", run_plots, stage_timings["features_eda"])

    # 3. Strict 20-Fold LOOCV (skipped in quick mode unless explicitly requested)
    if (stage in (None, "all") and mode in ("standard", "full")) or stage == "loocv":
        ts = time.time()
        loocv_res, summary_df, comp_df = run_full_loocv(df, model_cfg=mcfg["models"])
        summary_df.to_csv(metrics_dir / "loocv_metrics.csv", index=False)
        summary_df.to_csv(metrics_dir / "loocv_metrics_summary.csv", index=False)
        comp_df.to_csv(metrics_dir / "report_vs_reproduced_comparison.csv", index=False)

        unified_preds = build_unified_predictions_table(loocv_res)
        unified_preds.to_csv(preds_dir / "loocv_predictions.csv", index=False)
        for target, payload in loocv_res.items():
            payload["fold_df"].to_csv(preds_dir / f"loocv_predictions_{target}.csv", index=False)

        if run_plots:
            plot_pred_vs_measured_vb(loocv_res, fig_dir / "fig_05_pred_vs_meas_vb.png", dpi=dpi)
            plot_model_comparison(loocv_res, fig_dir / "fig_06_model_comparison_metrics.png", dpi=dpi)
            plot_residuals_profile(loocv_res, fig_dir / "fig_07_residuals_profile_vb.png", dpi=dpi)

        max_rmse_diff = float(comp_df["Diff_RMSE"].abs().max())
        stage_timings["loocv"] = round(time.time() - ts, 3)
        logger.info(
            "[loocv] 20-fold LOOCV complete (5 models x 4 targets) | Max |RMSE diff vs Table 6|=%.4f | %.2fs",
            max_rmse_diff, stage_timings["loocv"],
        )

    # 4. Full PINN Surrogates + PISRE-NF Symbolic Export
    pinn_models = None
    shap_global_df = None
    if stage in (None, "all", "shap", "ppo", "advisory"):
        ts = time.time()
        pinn_models = train_full_pinn_surrogates(df, mcfg)
        pinn_meta = {}
        for target, mdl in pinn_models.items():
            mdl.save(models_dir / f"pinn_{target}.npz")
            pinn_meta[target] = {
                "phys_beta": [float(x) for x in mdl.phys_beta],
                "loss_components": mdl.loss_components_,
            }
        save_json(pinn_meta, models_dir / "pinn_surrogate_metadata.json")
        pisre_symbolic = export_pisre_symbolic_models(df, mcfg)
        save_json(pisre_symbolic, metrics_dir / "pisre_nf_symbolic_expressions.json")
        stage_timings["surrogates"] = round(time.time() - ts, 3)
        logger.info("[surrogates] Trained & saved PINN checkpoints + PISRE-NF symbolic equations | %.2fs", stage_timings["surrogates"])

    # 5. Exact Coalitional SHAP (All 4 Targets)
    if stage in (None, "all", "shap", "advisory"):
        ts = time.time()
        X_raw = df[["Vc", "f", "ap", "Time_s"]].values.astype(float)
        shap_arrays, local_dfs, shap_global_df, add_errs = compute_all_shap(
            pinn_models, X_raw, df["RunOrder"].values
        )
        shap_global_df.to_csv(shap_dir / "shap_global_importance.csv", index=False)
        for target, ldf in local_dfs.items():
            ldf.to_csv(shap_dir / f"shap_local_{target}.csv", index=False)
        if run_plots:
            plot_shap_global(shap_arrays, fig_dir / "fig_08_shap_global_importance.png", dpi=dpi)
            plot_shap_local_and_dependence(shap_arrays, df, fig_dir / "fig_09_shap_local_summary.png", dpi=dpi)
        stage_timings["shap"] = round(time.time() - ts, 3)
        logger.info(
            "[shap] Vectorized exact SHAP complete | Max additivity error=%.2e | %.2fs",
            max(add_errs.values()), stage_timings["shap"],
        )

    # 6. State-Dependent Actor-Critic PPO + Qwen2.5-7B-Instruct HITL Advisory
    if stage in (None, "all", "ppo", "advisory"):
        ts = time.time()
        ppo_cfg = dict(mcfg["ppo"])
        if mode == "quick":
            ppo_cfg["n_episodes"] = 40
            ppo_cfg["pareto_samples"] = 100
        ckpt_path = models_dir / "ppo_actor_critic.npz"
        rec, hist_df, pareto_df = run_ppo_optimization(
            df,
            pinn_models,
            ppo_cfg=ppo_cfg,
            diameter_mm=float(cfg["experimental_setup"]["workpiece_diameter_mm"]),
            cutting_length_mm=float(cfg["experimental_setup"]["cutting_length_mm"]),
            checkpoint_path=ckpt_path,
        )
        save_json(rec, opt_dir / "ppo_recommendation.json")
        hist_df.to_csv(opt_dir / "ppo_training_history.csv", index=False)
        pareto_df.to_csv(opt_dir / "ppo_pareto_candidates.csv", index=False)
        if run_plots:
            plot_ppo_optimization(hist_df, pareto_df, rec, fig_dir / "fig_10_ppo_optimization.png", dpi=dpi)
        opt = rec["ppo_optimal_compromise_surrogate"]
        stage_timings["ppo"] = round(time.time() - ts, 3)
        logger.info(
            "[ppo] Actor-Critic PPO (GAE) complete (%d eps) | Vc=%.2f, f=%.4f, ap=%.3f -> VB=%.2f um, Ra=%.3f um, MRR=%.1f mm^3/s | %.2fs",
            ppo_cfg["n_episodes"], opt["Vc"], opt["f"], opt["ap"], opt["VB"], opt["Ra"], opt["MRR"], stage_timings["ppo"],
        )

        ts_adv = time.time()
        if shap_global_df is None:
            shap_global_df = pd.read_csv(shap_dir / "shap_global_importance.csv")
        payload = build_advisory_payload(rec, shap_global_df)
        advisory = query_qwen_advisory(payload)
        save_json(advisory, opt_dir / "llm_hitl_advisory.json")
        (opt_dir / "llm_hitl_advisory.md").write_text(advisory["advisory_text"] + "\n", encoding="utf-8")
        stage_timings["advisory"] = round(time.time() - ts_adv, 3)
        logger.info(
            "[advisory] HITL advisory generated | mode=%s | G-code=%s | %.2fs",
            advisory["inference_mode"], advisory["cnc_gcode_generated"], stage_timings["advisory"],
        )

    total_elapsed = round(time.time() - t0, 3)
    stage_timings["total_seconds"] = total_elapsed
    summary_payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "stage": stage or "all",
        "stage_timings_seconds": stage_timings,
    }
    save_json(summary_payload, rep_dir / "execution_summary.json")
    (rep_dir / "execution_log.txt").write_text(
        (logs_dir / "pipeline_execution.log").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    logger.info("Pipeline completed successfully in %.2fs", total_elapsed)
    return stage_timings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V"
    )
    parser.add_argument(
        "--mode",
        default="full",
        choices=["quick", "standard", "full"],
        help="Execution mode: quick (smoke test), standard (core ML/SHAP/PPO), full (all stages + 300-DPI figures)",
    )
    parser.add_argument(
        "--stage",
        default=None,
        choices=["all", "validate", "eda", "features", "loocv", "shap", "ppo", "advisory"],
        help="Optional single pipeline stage override",
    )
    args = parser.parse_args()
    run_pipeline(mode=args.mode, stage=args.stage)


if __name__ == "__main__":
    main()
