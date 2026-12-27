"""PPO Adaptive Optimization over trained Physics-Guided PINN surrogates.

Implements the continuous-action clipped-ratio PPO policy over the validated CCD
safety envelope [Vc_min, Vc_max] x [f_min, f_max] x [ap_min, ap_max] (Report Section 4.5).

Note on methodological transparency:
  The optimization loop uses a stateless 1-step clipped Gaussian policy over the
  PINN surrogate with batch-standardized advantages (matching the exact numerical
  implementation used to produce Report Table 8 and Figure 12). All recommendations
  are explicitly tagged as surrogate predictions requiring physical CNC verification.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.physics_features import compute_kinematic_cutting_time, compute_mrr, compute_spindle_speed


def eval_machining_point(
    Vc: float,
    f: float,
    ap: float,
    pinn_models: Dict[str, object],
    diameter_mm: float = 30.0,
    cutting_length_mm: float = 200.0,
) -> Dict[str, float]:
    """Evaluate a candidate (Vc, f, ap) operating point on the trained PINN surrogates."""
    N_rpm = float(compute_spindle_speed(Vc, diameter_mm=diameter_mm))
    tc = float(compute_kinematic_cutting_time(Vc, f, cutting_length_mm=cutting_length_mm, diameter_mm=diameter_mm))
    x = np.array([[Vc, f, ap, tc]], dtype=float)
    vb = float(pinn_models["VB"].predict(x)[0])
    kz = float(pinn_models["Kz"].predict(x)[0])
    ra = float(pinn_models["Ra"].predict(x)[0])
    rz = float(pinn_models["Rz"].predict(x)[0])
    mrr = float(compute_mrr(Vc, f, ap))
    return {
        "Vc": float(Vc),
        "N_rpm": N_rpm,
        "f": float(f),
        "ap": float(ap),
        "tc": tc,
        "VB": vb,
        "Kz": kz,
        "Ra": ra,
        "Rz": rz,
        "MRR": mrr,
    }


def ppo_reward(
    vb: float,
    ra: float,
    mrr: float,
    ppo_cfg: Dict[str, Any] | None = None,
) -> float:
    """Compute scalarized multi-objective reward with quadratic constraint penalties."""
    c = ppo_cfg or {}
    w_vb = float(c.get("w_vb", 0.45))
    w_ra = float(c.get("w_ra", 0.35))
    w_mrr = float(c.get("w_mrr", 0.20))
    vb_ref = float(c.get("vb_ref", 170.0))
    ra_ref = float(c.get("ra_ref", 5.5))
    mrr_ref = float(c.get("mrr_ref", 500.0))
    vb_lim = float(c.get("vb_limit_um", 100.0))
    ra_lim = float(c.get("ra_limit_um", 2.5))
    c1 = float(c.get("penalty_c1", 1.5))
    c2 = float(c.get("penalty_c2", 1.5))

    vb_norm = vb / vb_ref
    ra_norm = ra / ra_ref
    mrr_norm = mrr / mrr_ref
    pen = 0.0
    if vb > vb_lim:
        pen += c1 * ((vb - vb_lim) / 50.0) ** 2
    if ra > ra_lim:
        pen += c2 * ((ra - ra_lim) / 2.0) ** 2
    return float(w_mrr * mrr_norm - w_vb * vb_norm - w_ra * ra_norm - pen)


def run_ppo_optimization(
    df: pd.DataFrame,
    pinn_models: Dict[str, object],
    ppo_cfg: Dict[str, Any] | None = None,
    diameter_mm: float = 30.0,
    cutting_length_mm: float = 200.0,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Train the PPO policy over the PINN surrogate and compute the Pareto front."""
    c = ppo_cfg or {}
    seed = int(c.get("seed", 42))
    n_episodes = int(c.get("n_episodes", 400))
    batch_size = int(c.get("batch_size", 12))
    inner_epochs = int(c.get("inner_epochs", 3))
    lr_mu = float(c.get("lr_mu", 0.07))
    lr_std = float(c.get("lr_std", 0.02))
    clip_eps = float(c.get("clip_eps", 0.2))
    pareto_samples = int(c.get("pareto_samples", 800))

    Vc_min, Vc_max = float(df["Vc"].min()), float(df["Vc"].max())
    f_min, f_max = float(df["f"].min()), float(df["f"].max())
    ap_min, ap_max = float(df["ap"].min()), float(df["ap"].max())

    rng = np.random.default_rng(seed)
    mu_act = np.array([0.0, 0.0, 0.0], dtype=float)
    log_std = np.array([-0.5, -0.5, -0.5], dtype=float)

    history_rows = []
    for ep in range(n_episodes):
        std = np.exp(log_std)
        batch_a = rng.normal(mu_act, std, size=(batch_size, 3))
        batch_u = np.tanh(batch_a)
        Vcs = 0.5 * (batch_u[:, 0] + 1.0) * (Vc_max - Vc_min) + Vc_min
        fs = 0.5 * (batch_u[:, 1] + 1.0) * (f_max - f_min) + f_min
        aps = 0.5 * (batch_u[:, 2] + 1.0) * (ap_max - ap_min) + ap_min

        rews = np.zeros(batch_size, dtype=float)
        for k in range(batch_size):
            ev = eval_machining_point(Vcs[k], fs[k], aps[k], pinn_models, diameter_mm, cutting_length_mm)
            rews[k] = ppo_reward(ev["VB"], ev["Ra"], ev["MRR"], c)

        adv = (rews - np.mean(rews)) / (np.std(rews) + 1e-6)
        old_logp = -0.5 * np.sum(((batch_a - mu_act) / std) ** 2 + 2.0 * log_std, axis=1)

        for _ in range(inner_epochs):
            std_cur = np.exp(log_std)
            new_logp = -0.5 * np.sum(((batch_a - mu_act) / std_cur) ** 2 + 2.0 * log_std, axis=1)
            ratio = np.exp(np.clip(new_logp - old_logp, -2.0, 2.0))
            eff_adv = np.where(
                (adv >= 0) & (ratio > 1.0 + clip_eps),
                0.0,
                np.where((adv < 0) & (ratio < 1.0 - clip_eps), 0.0, ratio * adv),
            )
            grad_mu = np.mean(eff_adv[:, None] * (batch_a - mu_act) / (std_cur ** 2), axis=0)
            mu_act = np.clip(mu_act + lr_mu * np.clip(grad_mu, -1.0, 1.0), -1.6, 1.6)

        log_std = np.clip(log_std - lr_std * 0.15, -2.0, -0.3)
        history_rows.append({
            "episode": ep + 1,
            "mean_reward": float(np.mean(rews)),
            "max_reward": float(np.max(rews)),
            "min_reward": float(np.min(rews)),
            "mean_std": float(np.mean(np.exp(log_std))),
        })

    history_df = pd.DataFrame(history_rows)
    history_df["reward_ma20"] = history_df["mean_reward"].rolling(20, min_periods=1).mean()

    opt_u = np.tanh(mu_act)
    opt_Vc = float(0.5 * (opt_u[0] + 1.0) * (Vc_max - Vc_min) + Vc_min)
    opt_f = float(0.5 * (opt_u[1] + 1.0) * (f_max - f_min) + f_min)
    opt_ap = float(0.5 * (opt_u[2] + 1.0) * (ap_max - ap_min) + ap_min)
    opt_eval = eval_machining_point(opt_Vc, opt_f, opt_ap, pinn_models, diameter_mm, cutting_length_mm)

    # CCD centre-point baseline on the same PINN surrogate
    centre_eval = eval_machining_point(125.0, 0.15, 0.75, pinn_models, diameter_mm, cutting_length_mm)

    # Pareto front over random CCD candidates
    grid_V = rng.uniform(Vc_min, Vc_max, pareto_samples)
    grid_f = rng.uniform(f_min, f_max, pareto_samples)
    grid_a = rng.uniform(ap_min, ap_max, pareto_samples)
    cand_rows = []
    for k in range(pareto_samples):
        ev = eval_machining_point(grid_V[k], grid_f[k], grid_a[k], pinn_models, diameter_mm, cutting_length_mm)
        ev["reward"] = ppo_reward(ev["VB"], ev["Ra"], ev["MRR"], c)
        cand_rows.append(ev)
    pareto_df = pd.DataFrame(cand_rows)

    g_vb = pareto_df["VB"].values
    g_ra = pareto_df["Ra"].values
    g_mrr = pareto_df["MRR"].values
    is_pareto = np.ones(len(pareto_df), dtype=bool)
    for i in range(len(pareto_df)):
        if np.any(
            (g_vb <= g_vb[i]) & (g_ra <= g_ra[i]) & (g_mrr >= g_mrr[i])
            & ((g_vb < g_vb[i]) | (g_ra < g_ra[i]) | (g_mrr > g_mrr[i]))
        ):
            is_pareto[i] = False
    pareto_df["is_pareto_optimal"] = is_pareto
    pareto_df["prediction_status"] = "SURROGATE_PREDICTION_REQUIRES_PHYSICAL_VERIFICATION"

    vb_lim = float(c.get("vb_limit_um", 100.0))
    ra_lim = float(c.get("ra_limit_um", 2.5))
    recommendation = {
        "prediction_status": "SURROGATE_PREDICTION_REQUIRES_PHYSICAL_VERIFICATION",
        "physically_verified": False,
        "ccd_bounds": {
            "Vc_m_per_min": [Vc_min, Vc_max],
            "f_mm_per_rev": [f_min, f_max],
            "ap_mm": [ap_min, ap_max],
        },
        "ccd_centre_baseline_surrogate": centre_eval,
        "ppo_optimal_compromise_surrogate": opt_eval,
        "relative_changes_vs_centre": {
            "mrr_change_pct": float(100.0 * (opt_eval["MRR"] - centre_eval["MRR"]) / centre_eval["MRR"]),
            "tc_change_pct": float(100.0 * (opt_eval["tc"] - centre_eval["tc"]) / centre_eval["tc"]),
            "vb_change_pct": float(100.0 * (opt_eval["VB"] - centre_eval["VB"]) / centre_eval["VB"]),
            "ra_change_pct": float(100.0 * (opt_eval["Ra"] - centre_eval["Ra"]) / centre_eval["Ra"]),
        },
        "constraints": {
            "vb_limit_um": vb_lim,
            "ra_limit_um": ra_lim,
            "iso_3685_vb_limit_um": float(c.get("iso_3685_vb_limit_um", 300.0)),
            "vb_constraint_satisfied": bool(opt_eval["VB"] <= vb_lim),
            "ra_constraint_satisfied": bool(opt_eval["Ra"] <= ra_lim),
        },
        "pareto_optimal_count": int(is_pareto.sum()),
        "total_candidates_evaluated": int(len(pareto_df)),
    }
    return recommendation, history_df, pareto_df
