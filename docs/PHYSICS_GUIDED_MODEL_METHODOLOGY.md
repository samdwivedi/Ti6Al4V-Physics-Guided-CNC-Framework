# Physics-Guided Model Methodology

**Research Title**: A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V  
**Reference**: Approved End-Review Report Sections 4.2–4.3 & Table 6

## 1. Force-Free Physics Feature Vector

Because no dynamometer or thermal sensors were installed on the lathe, all models operate strictly on CNC command variables $\mathbf{x} = [V_c, f, a_p, t_c]$ and deterministic kinematic/tribological transformations:

$$\mathbf{x}_{\text{phys}} = \left[V_c,\ f,\ a_p,\ t_c,\ R_{a,\text{th}},\ A_{\text{chip}},\ I_{Vf},\ \text{MRR}_{\text{idx}}\right]$$

## 2. Physics-Guided Neural Network (PINN)

Implemented in `src/pinn_model.py` (`PhysicsGuidedPINN`):
1. **Empirical Physics Backbone** ($\hat{y}_{\text{phys}}$): Ridge-regularized ($\lambda = 0.8$) log-linear power law for wear targets (`VB`, `Kz`) and kinematic-roughness Ridge backbone for roughness targets (`Ra`, `Rz`).
2. **Bounded Residual MLP** ($\Delta \hat{y}_\theta$): Single hidden layer (`hidden = 6`, `tanh` activation) over standardized physics features, clipped to $\pm 0.8\ \sigma_y$ to prevent wild extrapolation on small $n = 20$ data.
3. **Composite Physics-Guided Loss** (minimized via L-BFGS-B, `maxiter = 200`):
   $$\mathcal{L}(\theta) = \mathcal{L}_{\text{data}} + \lambda_{\text{phys}} \mathcal{L}_{\text{monotonicity}} + \lambda_c \mathcal{L}_{\text{non-negativity}} + \lambda_{L2} \|\theta\|_2^2$$
   with $\lambda_{\text{phys}} = 0.8$, $\lambda_c = 0.4$, $\lambda_{L2} = 0.35$, evaluated across 30 Latin-hypercube collocation points inside the CCD domain ($\partial \hat{V}_B / \partial a_p \ge 0$ for wear; $\partial \hat{R}_a / \partial f \ge 0$ for roughness).

## 3. Force-Free PISRE-NF Symbolic Regression Ensemble

Implemented in `src/pisre_nf.py` (`PISRENF`):
- **Branch A**: Generalized Taylor power law in $\ln(y)$ space with Ridge $\lambda = 0.5$.
- **Branch C**: Ridge regression ($\alpha = 1.5$) in $\ln(1 + y)$ space over the 8 standardized physics features.
- **Local Fusion**: $k=5$ nearest-neighbor inverse-variance weighting in standardized raw-input space.
- **Exported Full-Dataset Branch A Equations** (`results/metrics/pisre_nf_symbolic_expressions.json`):
  - $V_{B,A} = 172.6205 \cdot V_c^{-0.0685} f^{+0.0114} a_p^{+0.3668} t_c^{-0.1343}$
  - $K_{z,A} = 411.5323 \cdot V_c^{-0.0072} f^{+0.0493} a_p^{+0.1045} t_c^{-0.1636}$
  - $R_{a,A} = 18.7859 \cdot V_c^{+0.0638} f^{+0.4912} a_p^{-0.5143} t_c^{-0.4072}$
  - $R_{z,A} = 100.0773 \cdot V_c^{+0.0739} f^{+0.5081} a_p^{-0.5292} t_c^{-0.3985}$

## 4. Strict 20-Fold LOOCV Verification Against Report Table 6

All scaling and model fitting occur strictly inside each 19-sample training fold (`src/cross_validation.py`). Maximum absolute RMSE deviation from Report Table 6 across all 20 model-target pairs is **`0.0045`** (purely 2-decimal rounding):

| Target | Model | Report RMSE | Reproduced RMSE | Reproduced MAE | Reproduced MAPE (%) |
|---|---|---|---|---|---|
| **VB (µm)** | **SVR** | **28.74** | **28.7355** | **19.6565** | 30.7 |
| VB (µm) | PISRE-NF | 31.07 | 31.0678 | 20.9275 | 30.7 |
| VB (µm) | PINN | 31.86 | 31.8623 | 22.8712 | 35.3 |
| VB (µm) | Random Forest | 34.06 | 34.0559 | 21.8492 | 34.8 |
| VB (µm) | LSBoost | 39.14 | 39.1416 | 25.8295 | 42.7 |
| **Kz (µm)** | **LSBoost** | **19.22** | **19.2175** | **15.9066** | **9.6** |
| Kz (µm) | SVR | 24.89 | 24.8898 | 18.5877 | 11.2 |
| Kz (µm) | Random Forest | 25.57 | 25.5710 | 20.2130 | 12.2 |
| Kz (µm) | PISRE-NF | 26.27 | 26.2678 | 21.7717 | 12.8 |
| Kz (µm) | PINN | 29.32 | 29.3212 | 24.2105 | 14.3 |
| **Ra (µm)** | **PINN** | **1.306** | **1.3057** | 1.0313 | 97.3 |
| Ra (µm) | SVR | 1.329 | 1.3290 | 1.1021 | 109.0 |
| Ra (µm) | **PISRE-NF** | 1.338 | 1.3376 | **1.0150** | **91.1** |
| Ra (µm) | Random Forest | 1.370 | 1.3697 | 1.1371 | 109.8 |
| Ra (µm) | LSBoost | 1.492 | 1.4923 | 1.3254 | 117.8 |
| **Rz (µm)** | **PINN** | **7.868** | **7.8682** | 6.4833 | 109.5 |
| Rz (µm) | Random Forest | 7.901 | 7.9014 | 6.7154 | 122.3 |
| Rz (µm) | SVR | 7.936 | 7.9356 | 6.4264 | 115.8 |
| Rz (µm) | **PISRE-NF** | 8.049 | 8.0495 | **6.3535** | **100.2** |
| Rz (µm) | LSBoost | 9.309 | 9.3087 | 8.3720 | 133.2 |
