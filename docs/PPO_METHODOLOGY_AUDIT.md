# PPO Adaptive Optimization Methodology Audit

**Module**: `src/optimization.py`  
**Class**: `StateDependentPPOAgent` + `compute_gae()` + `run_ppo_optimization()`

## 1. Upgrade from Baseline to State-Dependent Actor-Critic PPO (GAE)

The earlier implementation used a stateless 1-step Gaussian bandit over the PINN surrogate. On branch `research/reproducibility-and-methodology-fixes`, `src/optimization.py` was upgraded to a **true state-dependent Actor-Critic PPO agent with Generalized Advantage Estimation (GAE)**:

- **State Representation ($\mathbf{s}_t \in \mathbb{R}^8$)**: Standardized $[V_c, f, a_p, t_c, \hat{V}_B, \hat{K}_z, \hat{R}_a, \hat{R}_z]$.
- **Action Space ($\mathbf{a}_t \in \mathbb{R}^3$)**: Continuous $[V_c, f, a_p]$ mapped via $\tanh(\cdot)$ strictly onto the validated CCD envelope:
  - $V_c \in [82.96, 167.04]\ \text{m/min}$
  - $f \in [0.0659, 0.2341]\ \text{mm/rev}$
  - $a_p \in [0.3296, 1.1704]\ \text{mm}$
- **Actor Network ($\pi_\theta$)**: MLP `8 -> 16 (tanh) -> 3` predicting Gaussian action mean $\mu_\theta(\mathbf{s}_t)$ with learnable diagonal $\log \sigma_\theta$.
- **Critic Network ($V_\phi$)**: MLP `8 -> 16 (tanh) -> 1` predicting state value $V_\phi(\mathbf{s}_t)$.
- **GAE & Clipped Objective**:
  $$\delta_t = r_t + \gamma V_\phi(\mathbf{s}_{t+1}) - V_\phi(\mathbf{s}_t), \qquad \hat{A}_t^{\text{GAE}} = \sum_{l=0}^{T-t-1} (\gamma \lambda_{\text{GAE}})^l \delta_{t+l}$$
  with $\gamma = 0.98$, $\lambda_{\text{GAE}} = 0.96$, clipping $\epsilon = 0.2$, horizon $T = 12$, $K = 3$ inner epochs, 400 training episodes, and checkpoint saved to `models/ppo_actor_critic.npz`.
- **Multi-Objective Reward (Report Eq. 27)**:
  $$r_t = 0.20 \frac{\text{MRR}}{500} - 0.45 \frac{\hat{V}_B}{170} - 0.35 \frac{\hat{R}_a}{5.5} - 1.5 \max\!\left(0, \frac{\hat{V}_B - 100}{50}\right)^2 - 1.5 \max\!\left(0, \frac{\hat{R}_a - 2.5}{2.0}\right)^2$$

## 2. Verified Surrogate Results (400 Episodes, Seed 42)

| Metric | CCD Centre Baseline (Surrogate) | Actor-Critic PPO Compromise (Surrogate) | Change |
|---|---:|---:|---:|
| Cutting Speed, $V_c$ (m/min) | 125.00 | 107.90 | -13.7% |
| Feed Rate, $f$ (mm/rev) | 0.1500 | 0.0805 | -46.3% |
| Depth of Cut, $a_p$ (mm) | 0.750 | 1.132 | +51.0% |
| Cutting Time, $t_c$ (s) | 60.32 | 130.17 | +115.8% |
| Predicted $V_B$ (µm) | 67.11 | **70.03** ($\le 100\,\mu\text{m}$ PASS) | +4.3% |
| Predicted $K_z$ (µm) | 181.00 | **162.89** | -10.0% |
| Predicted $R_a$ (µm) | 2.494 | **1.149** ($\le 2.5\,\mu\text{m}$ PASS) | **-53.9%** |
| Predicted $R_z$ (µm) | 14.230 | **6.485** | -54.4% |
| MRR ($\text{mm}^3/\text{s}$) | 234.38 | 163.99 | -30.0% |

## 3. Surrogate-Only Limitation & Physical Verification Requirement

All rollouts, state transitions, and Pareto evaluations rely exclusively on offline PINN surrogates fitted to $n = 20$ experimental runs. No closed-loop physical CNC turning cuts were executed in this computational validation. Every output artifact is explicitly stamped with `physically_verified: false` and `SURROGATE_PREDICTION_REQUIRES_PHYSICAL_VERIFICATION`.
