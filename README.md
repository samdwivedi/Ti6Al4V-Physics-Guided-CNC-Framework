# A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Validation: Strict LOOCV](https://img.shields.io/badge/Validation-Strict%2020--Fold%20LOOCV-navy.svg)](#strict-loocv-validation-results)

A complete, reproducible, sensor-light research pipeline for predicting flank wear ($V_B$), crater wear ($K_z$), and surface roughness ($R_a, R_z$) during dry CNC turning of **Ti-6Al-4V (Grade 5 Titanium Alloy)**—combining **Physics-Guided Neural Networks (PINN)**, **PISRE-NF**, **Exact Coalitional SHAP**, **PPO Adaptive Optimization**, and a **Qwen2.5-7B-Instruct Human-in-the-Loop (HITL)** advisory layer.

**Author:** Sameer Dwivedi (`123ME0004`) · **Supervisor:** Dr. Akhtar Khan · **Institution:** Department of Mechanical Engineering, IIITDM Kurnool

---

## System Architecture

![System Architecture](results/figures/fig_12_architecture_diagram.png)

## Research Objectives
1. **Experimental Characterization**: Audit and model a 20-run rotatable Central Composite Design (CCD, $\alpha = 1.682$) for dry CNC turning of Ti-6Al-4V ($D = 30\text{ mm}$, $L_c = 200\text{ mm}$, Siemens SINUMERIK 828D, TNMG160408 insert with $r_n = 0.8\text{ mm}$, Olympus optical microscope).
2. **Physics-Guided Benchmarking**: Benchmark **PINN** and **PISRE-NF** against **SVR (RBF)**, **Random Forest**, and **LSBoost** under strict, zero-leakage 20-fold Leave-One-Out Cross-Validation (LOOCV).
3. **Exact Explainable AI**: Quantify global and local feature contributions across all $2^4 = 16$ coalitions of $\{V_c, f, a_p, t_c\}$ for `VB`, `Kz`, `Ra`, and `Rz`.
4. **Adaptive Optimization & HITL Governance**: Optimize Material Removal Rate (MRR) subject to wear/roughness constraints via PPO over the PINN surrogate, feeding structured JSON outputs to a deterministic `Qwen2.5-7B-Instruct` operator advisory gate (with **zero automated G-code generation**).
5. **Data-Integrity Sensitivity Analysis**: Preserve all 20 original microscope measurements verbatim (including unusual surface-roughness Runs 7 and 8) and evaluate trend-estimated $S_a$ strictly in an isolated what-if workflow.

---

## Data Integrity Statement
- **Primary Source**: `data/raw/CNC_Final_Dataset_Sa_Trend_Comparison.xlsx` (sheet `Original_Data_Unchanged`, 20 runs × 16 columns, 0 missing values, verified SHA-256).
- **No Silent Alteration or Outlier Deletion**: Runs 7 and 8 (`Ra = 0.359 / 0.249 um`, `Sa = 20.101 / 3.750 um`) are retained verbatim in all primary modeling, LOOCV, SHAP, and PPO pipelines.
- **Estimated Values Strictly Isolated**: The trend-estimated $S_a$ values for Runs 7 and 8 (`1.011 um` and `1.023 um`) are **model-derived estimates, not microscope measurements**, and are restricted exclusively to `notebooks/10_Sa_sensitivity_analysis.ipynb` and `results/metrics/sa_sensitivity_loocv_metrics.csv`.
- **Surrogate vs. Physical Separation**: All PPO-recommended machining settings are explicitly labeled as **surrogate predictions requiring physical CNC verification**.

---

## Strict LOOCV Validation Results (n = 20 Original Measured Runs)

All reproduced metrics match Table 6 of the Final End-Review Report within 2-decimal rounding precision (`max |RMSE diff| = 0.0045`):

| Model | $V_B$ RMSE (µm) | $V_B$ MAE (µm) | $K_z$ RMSE (µm) | $K_z$ MAE (µm) | $R_a$ RMSE (µm) | $R_a$ MAE (µm) | $R_z$ RMSE (µm) | $R_z$ MAE (µm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVR (RBF)** | **28.74** | **19.66** | 24.89 | 18.59 | 1.329 | 1.102 | 7.936 | 6.426 |
| **Random Forest** | 34.06 | 21.85 | 25.57 | 20.21 | 1.370 | 1.137 | 7.901 | 6.715 |
| **LSBoost** | 39.14 | 25.83 | **19.22** | **15.91** | 1.492 | 1.325 | 9.309 | 8.372 |
| **PISRE-NF** | 31.07 | 20.92 | 26.27 | 21.77 | 1.338 | **1.015** | 8.049 | **6.354** |
| **PINN (Proposed)** | 31.86 | 22.87 | 29.32 | 24.21 | **1.306** | 1.031 | **7.868** | 6.483 |

*Centre-point repeatability noise floor (6 replicates at $V_c = 125\text{ m/min}, f = 0.15\text{ mm/rev}, a_p = 0.75\text{ mm}$): $\text{SD}_{cp}(V_B) = 22.42\,\mu\text{m}$ (CV $= 33.1\%$), $\text{SD}_{cp}(K_z) = 15.81\,\mu\text{m}$ (CV $= 9.0\%$), $\text{SD}_{cp}(R_a) = 1.21\,\mu\text{m}$ (CV $= 59.8\%$).*

![Model Comparison](results/figures/fig_06_model_comparison_metrics.png)

### Exact Coalitional SHAP (All 4 Targets)
Analytical evaluation over all 16 coalitions (max additivity error $1.99 \times 10^{-13}$):
- **Flank Wear ($V_B$)**: $a_p$ dominates ($4.514\,\mu\text{m}$, 65.8%), followed by $t_c$ ($1.591\,\mu\text{m}$), $f$ ($0.425\,\mu\text{m}$), $V_c$ ($0.328\,\mu\text{m}$).
- **Crater Wear ($K_z$)**: $t_c$ dominates ($5.693\,\mu\text{m}$, 48.7%), followed by $a_p$ ($3.576\,\mu\text{m}$) and $f$ ($2.303\,\mu\text{m}$).
- **Surface Roughness ($R_a$ / $R_z$)**: $a_p$, $f$, and $t_c$ jointly drive roughness ($R_a$: $0.268 / 0.213 / 0.211\,\mu\text{m}$; $R_z$: $1.581 / 1.251 / 1.189\,\mu\text{m}$).

![SHAP Global Importance](results/figures/fig_08_shap_global_importance.png)

### PPO Adaptive Optimization (Surrogate Prediction — Requires Physical Verification)
- **CCD Centre Baseline (Surrogate)**: $V_c = 125.00\text{ m/min}$, $f = 0.1500\text{ mm/rev}$, $a_p = 0.750\text{ mm}$, $t_c = 65.0\text{ s}$ $\rightarrow$ $\hat{V}_B = 67.77\,\mu\text{m}$, $\hat{R}_a = 2.03\,\mu\text{m}$, $\text{MRR} = 234.4\text{ mm}^3/\text{s}$.
- **PPO Optimal Compromise (Surrogate)**: $V_c = 163.75\text{ m/min}$ ($1737.5\text{ rpm}$), $f = 0.1554\text{ mm/rev}$, $a_p = 1.138\text{ mm}$, $t_c = 44.5\text{ s}$ $\rightarrow$ $\hat{V}_B = 78.45\,\mu\text{m}$, $\hat{K}_z = 196.75\,\mu\text{m}$, $\hat{R}_a = 2.399\,\mu\text{m}$, $\text{MRR} = 482.3\text{ mm}^3/\text{s}$ ($+105.8\%$ MRR, $-31.6\%$ pass time, within $V_B \le 100\,\mu\text{m}$ and $R_a \le 2.5\,\mu\text{m}$ constraints).

![PPO Optimization](results/figures/fig_10_ppo_optimization.png)

### Separate $S_a$ Sensitivity Analysis (Runs 7 & 8)
Replacing only the anomalous measured $S_a$ values in Runs 7 & 8 (`20.101` & `3.750 um`) with quadratic-RSM trend estimates (`1.011` & `1.023 um`) reduces LOOCV RMSE across all five models from `4.33–4.84 um` (original measured) to `0.285–0.347 um` (trend-estimated scenario). PINN achieves the lowest RMSE (`4.325 um`) and MAE (`1.441 um`) on the original measured $S_a$ dataset.

![Sa Sensitivity](results/figures/fig_11_sa_sensitivity_comparison.png)

---

## Installation & Execution (Windows PowerShell)

```powershell
# 1. Clone and enter repository
git clone https://github.com/samdwivedi/Ti6Al4V-Physics-Guided-CNC-Framework.git
cd Ti6Al4V-Physics-Guided-CNC-Framework

# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Run full reproducible pipeline
python main.py

# 5. Run unit tests
python -m unittest discover -s tests -v

# 6. Launch Jupyter notebooks
jupyter lab notebooks/
```

---

## Repository Structure

```text
CNC-Ti6Al4V-Physics-Guided-ML/
├── README.md                  ├── main.py                 ├── requirements.txt
├── LICENSE                    ├── pyproject.toml          ├── environment.yml
├── .gitignore
├── config/                    # config.yaml, model_config.yaml
├── data/
│   ├── raw/                   # Unchanged source Excel workbook + SHA-256 README
│   └── processed/             # Validated CSVs & dataset_audit.json
├── notebooks/                 # 11 fully executed notebooks (01 through 11)
├── src/                       # 14 modular Python modules (loader, PINN, PISRE-NF, SHAP, PPO, HITL)
├── models/                    # Serialized PINN surrogates (.npz + metadata.json)
├── results/                   # metrics/, predictions/, shap/, optimization/, figures/, reports/
├── tests/                     # 15 unit tests (data, leakage, metrics, models, SHAP, PPO, HITL)
└── docs/                      # methodology.md, experimental_setup.md, model_architecture.md, reproducibility.md
```

---

## Limitations
1. **Small Sample Size ($n = 20$) & High Centre-Point Scatter**: Six centre-point replicates establish a substantial stochastic noise floor ($\text{CV}_{cp} = 33.1\%$ for $V_B$, $59.8\%$ for $R_a$), limiting deterministic $R^2$ under strict LOOCV.
2. **Sensor-Light Design**: Omitting cutting-force dynamometers and accelerometers keeps shop-floor deployment practical but cannot detect transient chatter or sudden micro-chipping (e.g., Run 2).
3. **Offline Surrogate PPO**: PPO is trained on the PINN surrogate rather than live closed-loop CNC hardware trials; every recommended operating point requires physical validation before production deployment.
4. **Stateless 1-Step PPO Implementation**: The implemented PPO loop uses a 1-step clipped Gaussian bandit policy with batch-standardized advantages (preserving exact reproducibility of Report Table 8), rather than a multi-step GAE actor-critic.

---

## Citation
```bibtex
@techreport{dwivedi2026ti6al4v,
  author      = {Sameer Dwivedi},
  title       = {A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V},
  institution = {Department of Mechanical Engineering, IIITDM Kurnool},
  year        = {2026},
  note        = {B.Tech Project Report supervised by Dr. Akhtar Khan}
}
```
