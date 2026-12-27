# Model Architecture & Hyperparameter Reference

All five models are implemented in pure NumPy/SciPy (`src/`) to guarantee deterministic, zero-dependency cross-platform reproducibility matching Report Table 5.

| Model | Module | Key Hyperparameters | Input Representation |
| :--- | :--- | :--- | :--- |
| **PINN (Proposed)** | `src/pinn_model.py` | 8-6-1 `tanh` residual MLP; $\hat{y} = \hat{y}_{\text{phys}}\exp(\text{clip}(f_\theta, -0.8, 0.8))$; $\lambda_{\text{phys}}=0.80, \lambda_c=0.40, \lambda_{\text{reg}}=0.35$; $N_{\text{col}}=30$; $\Delta a_p=0.05$ (wear) / $\Delta f=0.01$ (roughness); L-BFGS-B (`maxiter=200`) | 4 raw inputs (log-power-law backbone) + 8 standardized physics features (residual MLP) |
| **PISRE-NF** | `src/pisre_nf.py` | Branch A: log-space Taylor Ridge ($\lambda=0.5$); Branch C: $\ln(1+y)$ Ridge ($\alpha=1.5$) on 8 standardized physics features; $k=5$ Euclidean k-NN inverse-variance weighting | 4 raw inputs + 8 standardized physics features |
| **SVR (RBF)** | `src/baseline_models.py` | RBF kernel, $C=5.0$, $\gamma=0.25$, $\varepsilon=0.1$, quadratic $\varepsilon$-insensitive loss, BFGS (`maxiter=200`), target Z-scored inside `fit` | 4 fold-standardized raw inputs |
| **Random Forest** | `src/baseline_models.py` | $B=60$ CART trees, `max_depth=4`, `min_samples_leaf=2`, $\lfloor\sqrt{p}\rfloor$ feature subsampling, `seed=42+fold` | 4 fold-standardized raw inputs |
| **LSBoost** | `src/baseline_models.py` | $M=45$ shallow CART trees, $\eta=0.08$, `max_depth=2`, `min_samples_leaf=2`, `seed=42+fold` | 4 fold-standardized raw inputs |
