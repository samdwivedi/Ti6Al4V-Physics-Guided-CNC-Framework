"""State-Dependent Actor-Critic PPO with Generalized Advantage Estimation (GAE).

Implements a continuous-action Actor-Critic Proximal Policy Optimization (PPO) agent
operating over the trained Physics-Guided PINN surrogates within the validated CCD
safety envelope [Vc_min, Vc_max] x [f_min, f_max] x [ap_min, ap_max] (Report Section 4.5):

  - State space s_t (8D): [Vc, f, ap, tc, VB_hat, Kz_hat, Ra_hat, Rz_hat], standardized.
  - Action space a_t (3D): Continuous machining controls [Vc, f, ap] mapped strictly to CCD bounds via tanh.
  - Policy network (Actor): 8 -> 16 (tanh) -> 3 Gaussian mean + learnable diagonal log_std.
  - Value network (Critic): 8 -> 16 (tanh) -> 1 state value V_phi(s_t).
  - Advantage estimation: Generalized Advantage Estimation (GAE, gamma=0.98, lambda=0.96).
  - Policy update: Clipped surrogate objective (epsilon=0.2) with entropy regularization over
    K=3 inner epochs per episode.

Methodological transparency:
  All transitions and predicted responses come from the offline PINN surrogate models trained
  on the 20-run CCD dataset. No online CNC machine-tool feedback or physical verification cut
  was executed in this computational study. Every recommendation is tagged explicitly as
  SURROGATE_PREDICTION_REQUIRES_PHYSICAL_VERIFICATION.
"""

from __future__ import annotations

from pathlib import Path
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
    """Compute scalarized multi-objective reward with quadratic constraint penalties (Report Eq. 27)."""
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


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_value: float = 0.0,
    gamma: float = 0.98,
    gae_lambda: float = 0.96,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE) advantages and TD(lambda) returns."""
    rewards = np.asarray(rewards, dtype=float)
    values = np.asarray(values, dtype=float)
    T = len(rewards)
    advantages = np.zeros(T, dtype=float)
    gae = 0.0
    for t in reversed(range(T)):
        v_next = next_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * v_next - values[t]
        gae = delta + gamma * gae_lambda * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def _state_vector(ev: Dict[str, float]) -> np.ndarray:
    """Pack an evaluated machining point into the 8D state vector."""
    return np.array(
        [ev["Vc"], ev["f"], ev["ap"], ev["tc"], ev["VB"], ev["Kz"], ev["Ra"], ev["Rz"]],
        dtype=float,
    )


class StateDependentPPOAgent:
    """Pure-NumPy State-Dependent Actor-Critic PPO agent with GAE and checkpointing."""

    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 3,
        hidden_dim: int = 16,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        seed: int = 42,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.state_mean = np.zeros(state_dim) if state_mean is None else np.asarray(state_mean, dtype=float)
        self.state_std = np.ones(state_dim) if state_std is None else np.asarray(state_std, dtype=float)
        self.action_low = np.array([82.96, 0.0659, 0.3296]) if action_low is None else np.asarray(action_low, dtype=float)
        self.action_high = np.array([167.04, 0.2341, 1.1704]) if action_high is None else np.asarray(action_high, dtype=float)

        rng = np.random.default_rng(seed)
        scale_a = 0.15 / np.sqrt(state_dim)
        self.Wa1 = rng.normal(0.0, scale_a, size=(state_dim, hidden_dim))
        self.ba1 = np.zeros(hidden_dim, dtype=float)
        self.Wa2 = rng.normal(0.0, 0.1 / np.sqrt(hidden_dim), size=(hidden_dim, action_dim))
        self.ba2 = np.zeros(action_dim, dtype=float)
        self.log_std = np.full(action_dim, -0.5, dtype=float)

        self.Wc1 = rng.normal(0.0, scale_a, size=(state_dim, hidden_dim))
        self.bc1 = np.zeros(hidden_dim, dtype=float)
        self.Wc2 = rng.normal(0.0, 0.1 / np.sqrt(hidden_dim), size=(hidden_dim, 1))
        self.bc2 = np.zeros(1, dtype=float)

    def normalize_state(self, s: np.ndarray) -> np.ndarray:
        return (np.asarray(s, dtype=float) - self.state_mean) / (self.state_std + 1e-8)

    def map_to_bounds(self, raw_action: np.ndarray) -> np.ndarray:
        u = np.tanh(raw_action)
        return 0.5 * (u + 1.0) * (self.action_high - self.action_low) + self.action_low

    def actor_forward(self, s_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(s_norm @ self.Wa1 + self.ba1)
        mu = np.clip(h @ self.Wa2 + self.ba2, -2.5, 2.5)
        return mu, h

    def critic_forward(self, s_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(s_norm @ self.Wc1 + self.bc1)
        v = (h @ self.Wc2 + self.bc2).squeeze(-1)
        return v, h

    def log_prob(self, raw_action: np.ndarray, mu: np.ndarray) -> np.ndarray:
        std = np.exp(self.log_std)
        return -0.5 * np.sum(((raw_action - mu) / std) ** 2 + 2.0 * self.log_std + np.log(2.0 * np.pi), axis=-1)

    def act(self, state: np.ndarray, rng: np.random.Generator | None = None, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, float, float]:
        s_norm = self.normalize_state(state)[None, :]
        mu, _ = self.actor_forward(s_norm)
        v, _ = self.critic_forward(s_norm)
        mu_vec = mu[0]
        if deterministic:
            raw_a = mu_vec.copy()
        else:
            if rng is None:
                rng = np.random.default_rng(42)
            raw_a = rng.normal(mu_vec, np.exp(self.log_std))
        logp = float(self.log_prob(raw_a[None, :], mu)[0])
        bounded_a = self.map_to_bounds(raw_a)
        return raw_a, bounded_a, logp, float(v[0])

    def update(
        self,
        states: np.ndarray,
        raw_actions: np.ndarray,
        old_logps: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        clip_eps: float = 0.2,
        inner_epochs: int = 3,
        lr_actor: float = 0.015,
        lr_critic: float = 0.03,
        lr_log_std: float = 0.008,
        entropy_coef: float = 0.005,
    ) -> Dict[str, float]:
        """Run K inner PPO actor-critic epochs on a collected rollout trajectory."""
        s_norm = self.normalize_state(states)
        adv = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        T = len(states)
        last_actor_loss = 0.0
        last_critic_loss = 0.0
        last_kl = 0.0

        for _ in range(inner_epochs):
            # Actor forward & clipped surrogate gradient
            mu, ha = self.actor_forward(s_norm)
            std = np.exp(self.log_std)
            new_logps = self.log_prob(raw_actions, mu)
            log_ratio = np.clip(new_logps - old_logps, -3.0, 3.0)
            ratio = np.exp(log_ratio)
            clipped_ratio = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            surr1 = ratio * adv
            surr2 = clipped_ratio * adv
            last_actor_loss = float(-np.mean(np.minimum(surr1, surr2)))
            last_kl = float(np.mean(old_logps - new_logps))

            # Active (unclipped) surrogate gradient mask
            unclipped = ~(((adv >= 0.0) & (ratio > 1.0 + clip_eps)) | ((adv < 0.0) & (ratio < 1.0 - clip_eps)))
            eff_weight = np.where(unclipped, ratio * adv, 0.0) / T  # shape (T,)

            # dL_surr / dmu = eff_weight * (a - mu) / std^2  (ascent direction)
            dmu = eff_weight[:, None] * (raw_actions - mu) / (std ** 2)
            dWa2 = ha.T @ dmu
            dba2 = dmu.sum(axis=0)
            dha = (dmu @ self.Wa2.T) * (1.0 - ha ** 2)
            dWa1 = s_norm.T @ dha
            dba1 = dha.sum(axis=0)

            # Log-std gradient (policy gradient + entropy bonus)
            dlog_std = np.sum(
                eff_weight[:, None] * (((raw_actions - mu) / std) ** 2 - 1.0), axis=0
            ) + entropy_coef

            # Apply clipped gradient ascent to actor
            self.Wa2 += lr_actor * np.clip(dWa2, -1.0, 1.0)
            self.ba2 += lr_actor * np.clip(dba2, -1.0, 1.0)
            self.Wa1 += lr_actor * np.clip(dWa1, -1.0, 1.0)
            self.ba1 += lr_actor * np.clip(dba1, -1.0, 1.0)
            self.log_std = np.clip(self.log_std + lr_log_std * np.clip(dlog_std, -1.0, 1.0), -2.0, -0.35)

            # Critic forward & MSE value loss gradient descent
            v_pred, hc = self.critic_forward(s_norm)
            err = v_pred - returns  # shape (T,)
            last_critic_loss = float(0.5 * np.mean(err ** 2))
            dv = (err / T)[:, None]
            dWc2 = hc.T @ dv
            dbc2 = dv.sum(axis=0)
            dhc = (dv @ self.Wc2.T) * (1.0 - hc ** 2)
            dWc1 = s_norm.T @ dhc
            dbc1 = dhc.sum(axis=0)

            self.Wc2 -= lr_critic * np.clip(dWc2, -1.0, 1.0)
            self.bc2 -= lr_critic * np.clip(dbc2, -1.0, 1.0)
            self.Wc1 -= lr_critic * np.clip(dWc1, -1.0, 1.0)
            self.bc1 -= lr_critic * np.clip(dbc1, -1.0, 1.0)

        return {
            "actor_loss": last_actor_loss,
            "critic_loss": last_critic_loss,
            "approx_kl": last_kl,
            "mean_std": float(np.mean(np.exp(self.log_std))),
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            state_dim=np.array([self.state_dim]),
            action_dim=np.array([self.action_dim]),
            hidden_dim=np.array([self.hidden_dim]),
            state_mean=self.state_mean,
            state_std=self.state_std,
            action_low=self.action_low,
            action_high=self.action_high,
            Wa1=self.Wa1,
            ba1=self.ba1,
            Wa2=self.Wa2,
            ba2=self.ba2,
            log_std=self.log_std,
            Wc1=self.Wc1,
            bc1=self.bc1,
            Wc2=self.Wc2,
            bc2=self.bc2,
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "StateDependentPPOAgent":
        d = np.load(path)
        agent = cls(
            state_dim=int(d["state_dim"][0]),
            action_dim=int(d["action_dim"][0]),
            hidden_dim=int(d["hidden_dim"][0]),
            state_mean=d["state_mean"],
            state_std=d["state_std"],
            action_low=d["action_low"],
            action_high=d["action_high"],
        )
        agent.Wa1 = d["Wa1"]
        agent.ba1 = d["ba1"]
        agent.Wa2 = d["Wa2"]
        agent.ba2 = d["ba2"]
        agent.log_std = d["log_std"]
        agent.Wc1 = d["Wc1"]
        agent.bc1 = d["bc1"]
        agent.Wc2 = d["Wc2"]
        agent.bc2 = d["bc2"]
        return agent


def run_ppo_optimization(
    df: pd.DataFrame,
    pinn_models: Dict[str, object],
    ppo_cfg: Dict[str, Any] | None = None,
    diameter_mm: float = 30.0,
    cutting_length_mm: float = 200.0,
    checkpoint_path: str | Path | None = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Train the state-dependent Actor-Critic PPO agent with GAE and compute the Pareto front."""
    c = ppo_cfg or {}
    seed = int(c.get("seed", 42))
    n_episodes = int(c.get("n_episodes", 400))
    horizon = int(c.get("horizon", c.get("batch_size", 12)))
    inner_epochs = int(c.get("inner_epochs", 3))
    hidden_dim = int(c.get("hidden_dim", 16))
    gamma = float(c.get("gamma", 0.98))
    gae_lambda = float(c.get("gae_lambda", 0.96))
    lr_actor = float(c.get("lr_actor", 0.015))
    lr_critic = float(c.get("lr_critic", 0.03))
    lr_log_std = float(c.get("lr_log_std", 0.008))
    entropy_coef = float(c.get("entropy_coef", 0.005))
    clip_eps = float(c.get("clip_eps", 0.2))
    pareto_samples = int(c.get("pareto_samples", 800))

    Vc_min, Vc_max = float(df["Vc"].min()), float(df["Vc"].max())
    f_min, f_max = float(df["f"].min()), float(df["f"].max())
    ap_min, ap_max = float(df["ap"].min()), float(df["ap"].max())
    action_low = np.array([Vc_min, f_min, ap_min], dtype=float)
    action_high = np.array([Vc_max, f_max, ap_max], dtype=float)

    # State normalization statistics anchored strictly to observed 20-run CCD states
    state_cols = df[["Vc", "f", "ap", "Time_s", "VB", "Kz", "Ra", "Rz"]].values.astype(float)
    state_mean = state_cols.mean(axis=0)
    state_std = state_cols.std(axis=0) + 1e-8

    rng = np.random.default_rng(seed)
    agent = StateDependentPPOAgent(
        state_dim=8,
        action_dim=3,
        hidden_dim=hidden_dim,
        state_mean=state_mean,
        state_std=state_std,
        action_low=action_low,
        action_high=action_high,
        seed=seed,
    )

    centre_eval = eval_machining_point(125.0, 0.15, 0.75, pinn_models, diameter_mm, cutting_length_mm)
    centre_state = _state_vector(centre_eval)

    history_rows = []
    for ep in range(n_episodes):
        # Reset episode from a random observed CCD operating point (or centre point)
        init_idx = int(rng.integers(0, len(df)))
        row0 = df.iloc[init_idx]
        cur_ev = eval_machining_point(
            float(row0["Vc"]), float(row0["f"]), float(row0["ap"]),
            pinn_models, diameter_mm, cutting_length_mm,
        )
        cur_state = _state_vector(cur_ev)

        ep_states = np.zeros((horizon, 8), dtype=float)
        ep_raw_actions = np.zeros((horizon, 3), dtype=float)
        ep_logps = np.zeros(horizon, dtype=float)
        ep_values = np.zeros(horizon, dtype=float)
        ep_rewards = np.zeros(horizon, dtype=float)

        for t in range(horizon):
            raw_a, bounded_a, logp, val = agent.act(cur_state, rng=rng, deterministic=False)
            next_ev = eval_machining_point(
                float(bounded_a[0]), float(bounded_a[1]), float(bounded_a[2]),
                pinn_models, diameter_mm, cutting_length_mm,
            )
            rew = ppo_reward(next_ev["VB"], next_ev["Ra"], next_ev["MRR"], c)

            ep_states[t] = cur_state
            ep_raw_actions[t] = raw_a
            ep_logps[t] = logp
            ep_values[t] = val
            ep_rewards[t] = rew

            cur_state = _state_vector(next_ev)

        _, _, _, next_v = agent.act(cur_state, deterministic=True)
        advantages, returns = compute_gae(
            ep_rewards, ep_values, next_value=next_v, gamma=gamma, gae_lambda=gae_lambda
        )
        upd = agent.update(
            states=ep_states,
            raw_actions=ep_raw_actions,
            old_logps=ep_logps,
            advantages=advantages,
            returns=returns,
            clip_eps=clip_eps,
            inner_epochs=inner_epochs,
            lr_actor=lr_actor,
            lr_critic=lr_critic,
            lr_log_std=lr_log_std,
            entropy_coef=entropy_coef,
        )

        history_rows.append({
            "episode": ep + 1,
            "mean_reward": float(np.mean(ep_rewards)),
            "max_reward": float(np.max(ep_rewards)),
            "min_reward": float(np.min(ep_rewards)),
            "actor_loss": upd["actor_loss"],
            "critic_loss": upd["critic_loss"],
            "approx_kl": upd["approx_kl"],
            "mean_std": upd["mean_std"],
        })

    history_df = pd.DataFrame(history_rows)
    history_df["reward_ma20"] = history_df["mean_reward"].rolling(20, min_periods=1).mean()

    if checkpoint_path is not None:
        agent.save(checkpoint_path)

    # Deterministic policy evaluation from the CCD centre-point state
    _, opt_bounded, _, opt_val = agent.act(centre_state, deterministic=True)
    opt_eval = eval_machining_point(
        float(opt_bounded[0]), float(opt_bounded[1]), float(opt_bounded[2]),
        pinn_models, diameter_mm, cutting_length_mm,
    )
    opt_eval["reward"] = ppo_reward(opt_eval["VB"], opt_eval["Ra"], opt_eval["MRR"], c)
    opt_eval["critic_value_estimate"] = float(opt_val)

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
        "algorithm": "State-Dependent Actor-Critic PPO with GAE",
        "hyperparameters": {
            "n_episodes": n_episodes,
            "horizon": horizon,
            "inner_epochs": inner_epochs,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "clip_eps": clip_eps,
        },
        "checkpoint_saved": f"models/{Path(checkpoint_path).name}" if checkpoint_path is not None else None,
        "prediction_status": "SURROGATE_PREDICTION_REQUIRES_PHYSICAL_VERIFICATION",
        "physically_verified": False,
        "surrogate_transition_notice": (
            "State transitions use the trained offline PINN surrogates over the 20-run CCD "
            "envelope; physical CNC verification cuts are required prior to shop-floor adoption."
        ),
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
