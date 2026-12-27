# A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-17%2F17%20PASS-brightgreen.svg)](tests/)
[![LOOCV](https://img.shields.io/badge/LOOCV-Zero%20Leakage-teal.svg)](results/metrics/loocv_metrics.csv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Author**: Sameer Dwivedi (`123ME0004`) · **Supervisor**: Dr. Akhtar Khan  
> **Institution**: Department of Mechanical Engineering, IIITDM Kurnool  
> **Repository**: [`samdwivedi/Ti6Al4V-Physics-Guided-CNC-Framework`](https://github.com/samdwivedi/Ti6Al4V-Physics-Guided-CNC-Framework)

---

## 1. Research Overview & Motivation

Dry CNC turning of **Ti-6Al-4V (Grade 5 Titanium Alloy)** suffers from rapid flank wear ($V_B$), thermally activated crater wear ($K_z$), and unstable surface roughness ($R_a, R_z$) due to titanium's low thermal conductivity and high chemical reactivity. Industrial shop floors frequently lack expensive dynamometers, infrared pyrometers, or acoustic-emission instrumentation.

This repository delivers the complete, reproducible, **force-free** physics-guided machine learning, explainability, reinforcement learning, and human-in-the-loop (HITL) advisory framework built directly from the authoritative 20-run rotatable Central Composite Design (CCD) experimental dataset (`SAMEER_DWIVEDI_FINAL_DATASET_um.xlsx`).

---

## 2. System Architecture

![Framework Architecture](results/figures/fig_12_architecture_diagram.png)

```mermaid
flowchart LR
    A["20-Run Ti-6Al-4V CCD<br/>(Vc, f, ap, tc -> VB, Kz, Ra, Rz)"] --> B["Force-Free Physics Features<br/>(N, tc, MRR, Ra_th, A_chip, I_Vf)"]
    B --> C["5 ML Models under Strict 20-Fold LOOCV<br/>(PINN, PISRE-NF, RBF-SVR, RF, LSBoost)"]
    C --> D["Vectorized Exact Coalitional SHAP<br/>(2^4 = 16 Subsets, Error 1.71e-13)"]
    C --> E["State-Dependent Actor-Critic PPO + GAE<br/>(8D State, CCD Bounds, 400 Episodes)"]
    D --> F["Qwen2.5-7B-Instruct HITL Gate<br/>(JSON Brief, Accept/Modify/Reject, No Auto G-Code)"]
    E --> F
```

---

## 3. Experimental Setup & Dataset Scope

| Parameter | Specification |
|---|---|
| **Workpiece Material** | Ti-6Al-4V (Grade 5), $\varnothing 30\text{ mm} \times 300\text{ mm}$ ($L_c = 200\text{ mm}$) |
| **Machining Process** | Dry CNC Turning (zero coolant) |
| **CNC Controller** | Siemens SINUMERIK 828D |
| **Cutting Insert** | TNMG160408 cemented carbide ($r_n = 0.8\text{ mm}$) |
| **Design of Experiments** | 20-run rotatable CCD ($\alpha \approx 1.682$: 8 factorial, 6 axial, 6 centre replicates) |
| **Metrology** | Olympus optical microscope ($V_B, K_z, R_a, R_z, R_t, S_a, S_z$ in µm) |
| **Sensor Boundary** | **No** dynamometer, cutting-force, thermal, vibration, or AE sensors |
| **Authoritative Dataset** | `data/raw/SAMEER_DWIVEDI_FINAL_DATASET_um.xlsx` (`Sheet1`, SHA-256 `c8ccc240e665...`) |

---

## 4. Reproduced Quantitative Results (Strict 20-Fold LOOCV)

All scaling and model fitting occur strictly inside each 19-sample training fold (`src/cross_validation.py`). Reproduced metrics match Table 6 of the approved final report within `0.0045` (exact 2-decimal rounding):

| Target | Best Model (RMSE) | Reproduced RMSE | Reproduced MAE | Reproduced MAPE (%) | Centre-Point Repeatability SD |
|---|---|---:|---:|---:|---:|
| **Flank Wear, $V_B$ (µm)** | **RBF-SVR** (PINN: 31.86) | **28.7355** | **19.6565** | 30.7% | 22.42 µm (CV 33.1%) |
| **Crater Wear, $K_z$ (µm)** | **LSBoost** | **19.2175** | **15.9066** | **9.6%** | 15.81 µm (CV 9.0%) |
| **Surface Roughness, $R_a$ (µm)** | **PINN** (PISRE-NF MAE: **1.0150**) | **1.3057** | 1.0313 | 97.3% | 1.21 µm (CV 59.8%) |
| **Max Roughness, $R_z$ (µm)** | **PINN** (PISRE-NF MAE: **6.3535**) | **7.8682** | 6.4833 | 109.5% | 6.95 µm (CV 57.6%) |

![LOOCV Model Comparison](results/figures/fig_06_model_comparison_metrics.png)

---

## 5. Exact Coalitional SHAP Explainability

Because $|\mathcal{F}| = 4$, `src/explainability.py` computes exact Shapley values across all $2^4 = 16$ coalitions in `0.01 s` (max additivity error **`1.71e-13`**):

- **$V_B$ (Flank Wear)**: Dominated by depth of cut $a_p$ (**65.8%**, mean $|\phi| = 4.514\,\mu\text{m}$), followed by $t_c$ (23.2%).
- **$K_z$ (Crater Wear)**: Dominated by cutting time $t_c$ (**48.7%**, $5.693\,\mu\text{m}$) and $a_p$ (30.6%).
- **$R_a$ & $R_z$ (Surface Roughness)**: Jointly governed by $a_p$ (~38%), feed rate $f$ (~30%), and $t_c$ (~29%).

![Exact Coalitional SHAP](results/figures/fig_08_shap_global_importance.png)

---

## 6. State-Dependent Actor-Critic PPO (GAE) & HITL Advisory

- **Algorithm** (`src/optimization.py`): State-dependent Gaussian Actor (`8 -> 16 -> 3`) and Value Critic (`8 -> 16 -> 1`) trained with Generalized Advantage Estimation ($\gamma = 0.98$, $\lambda_{\text{GAE}} = 0.96$, $\epsilon = 0.2$, $T = 12$, 400 episodes) strictly bounded to the CCD envelope.
- **Surrogate Compromise Policy**: $V_c = 107.90\text{ m/min}$, $f = 0.0805\text{ mm/rev}$, $a_p = 1.132\text{ mm}$ yields surrogate predictions $\hat{V}_B = 70.03\,\mu\text{m}$ ($\le 100\,\mu\text{m}$), $\hat{R}_a = 1.149\,\mu\text{m}$ ($\le 2.5\,\mu\text{m}$, **-53.9%** vs. CCD centre), $\hat{K}_z = 162.89\,\mu\text{m}$, and $\text{MRR} = 164.0\text{ mm}^3/\text{s}$.
- **HITL Safety Layer** (`src/llm_advisory.py`): Formats predictions and SHAP drivers for `Qwen2.5-7B-Instruct` (`temperature=0.2, top_p=0.90, max_tokens=300`) with explicit live-vs-offline fallback labeling, mandatory `[Accept] / [Modify] / [Reject]` operator approval, and **zero automated G-code generation**.

![Actor-Critic PPO Optimization](results/figures/fig_10_ppo_optimization.png)

---

## 7. Repository Structure

```text
Ti6Al4V-Physics-Guided-CNC-Framework/
├── .github/workflows/tests.yml      # Automated CI (unittest + quick pipeline smoke check)
├── config/                          # config.yaml & model_config.yaml
├── data/
│   ├── raw/                         # Authoritative 20-run CCD Excel workbook
│   └── processed/                   # Standardized CSVs, physics features, dataset_audit.json
├── docs/                            # 8 audit, methodology, data dictionary & reproducibility docs
├── models/                          # Saved PINN (.npz) & Actor-Critic PPO (.npz) checkpoints
├── notebooks/                       # 11 executed research Jupyter notebooks (01–11)
├── results/                         # Metrics, unified LOOCV predictions, SHAP, PPO, HITL, 11 300-DPI figures, logs
├── src/                             # 14 modular Python packages
├── tests/                           # 17 automated unit tests
└── main.py                          # CLI entry point (--mode quick|standard|full)
```

---

## 8. Quick Start (Windows PowerShell)

```powershell
git clone https://github.com/samdwivedi/Ti6Al4V-Physics-Guided-CNC-Framework.git
cd Ti6Al4V-Physics-Guided-CNC-Framework
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run all 17 unit tests
python -m unittest discover -s tests -v

# Execute the full reproducible pipeline
python main.py --mode full
```

---

## 9. Key Limitations & Physical Verification Notice

1. **Small Sample Size ($n = 20$)**: Strict 20-fold LOOCV prevents data leakage, but high centre-point scatter in dry Ti-6Al-4V turning ($\text{SD}_{cp}(V_B) = 22.42\,\mu\text{m}$) bounds achievable predictive accuracy.
2. **Surrogate-Only RL**: Actor-Critic PPO transitions rely on offline PINN surrogates; physical CNC confirmation cuts are required before shop-floor adoption.
3. **Offline LLM Fallback**: Without a live `QWEN_API_BASE_URL` endpoint, `src/llm_advisory.py` runs an explicitly labeled deterministic template fallback.

---

## 10. Citation

```bibtex
@misc{dwivedi2026ti6al4v,
  author       = {Dwivedi, Sameer and Khan, Akhtar},
  title        = {A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V},
  institution  = {Indian Institute of Information Technology, Design and Manufacturing (IIITDM) Kurnool},
  year         = {2026},
  howpublished = {\url{https://github.com/samdwivedi/Ti6Al4V-Physics-Guided-CNC-Framework}}
}
```
