# Initial Repository Audit

**Research Title**: A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V  
**Repository**: `https://github.com/samdwivedi/Ti6Al4V-Physics-Guided-CNC-Framework`  
**Baseline Commit Inspected**: `394a370` (`main`)  
**Working Branch**: `research/reproducibility-and-methodology-fixes`

## 1. Summary of Baseline Findings

Prior to the reconstruction on `research/reproducibility-and-methodology-fixes`, the `main` branch contained a functional modular Python pipeline (`src/`, `config/`, `tests/`, `notebooks/`, `results/`) with exact LOOCV reproduction of Report Table 6, but exhibited six methodological and scope gaps against the final approved research specification:

| # | Area | Baseline Issue Identified | Remediation Implemented |
|---|---|---|---|
| 1 | Authoritative Dataset Scope | Used an earlier multi-sheet workbook (`CNC_Final_Dataset_Sa_Trend_Comparison.xlsx`) and included an out-of-scope `Sa` trend-estimation sensitivity workflow (`10_Sa_sensitivity_analysis.ipynb`, `fig_11_sa_sensitivity_comparison.png`). | Replaced exclusively with `SAMEER_DWIVEDI_FINAL_DATASET_um.xlsx` (`Sheet1`, 20 × 16, SHA-256 verified) and removed all alternative-value comparison artifacts. |
| 2 | PPO Optimization Architecture | Implemented a stateless 1-step Gaussian bandit over the PINN surrogate rather than a state-dependent Actor-Critic agent with Generalized Advantage Estimation (GAE). | Upgraded `src/optimization.py` to `StateDependentPPOAgent` (8D state, 8-16-3 Gaussian Actor, 8-16-1 Value Critic, $T=12$ surrogate rollout, GAE $\gamma=0.98, \lambda=0.96$, $\epsilon=0.2$, checkpointing). |
| 3 | Exact SHAP Computational Efficiency | Nested Python loops executed 1,280 separate `model.predict()` calls per target. | Vectorized `exact_shap_values()` in `src/explainability.py` to batch all $n \times n$ rows per coalition into 16 calls (~80× speedup, `0.01s` total across all 4 targets, max additivity error `1.71e-13`). |
| 4 | PISRE-NF Symbolic Transparency | Fitted Branch A/C parameters were internal without an explicit symbolic export routine. | Added `PISRENF.export_symbolic_expressions()` and exported `results/metrics/pisre_nf_symbolic_expressions.json`. |
| 5 | CLI Execution Modes & Unified Outputs | `main.py` lacked `--mode quick|standard|full`, structured logging to `results/logs/`, and unified long-format `results/predictions/loocv_predictions.csv`. | Upgraded `main.py` with three execution modes, per-stage timing, `results/logs/pipeline_execution.log`, unified `loocv_metrics.csv`, and long-format `loocv_predictions.csv`. |
| 6 | Testing, CI & Notebook Naming | 15 tests without GAE/Actor-Critic/HITL coverage; no GitHub Actions workflow; inconsistent notebook naming (`04_PINN_implementation.ipynb`, etc.). | Expanded to 17 automated tests, added `.github/workflows/tests.yml`, and rebuilt & executed all 11 standardized notebooks (`01_dataset_audit.ipynb`–`11_research_results_and_visualization.ipynb`). |

## 2. Preserved Components

- Approved final PDF report (`SAMEER_DWIVEDI_123ME0004_END REVIEW REPORT.pdf`) remains completely unmodified.
- Core physics feature engineering (`src/physics_features.py`), PINN physics-guided residual architecture (`src/pinn_model.py`), baseline ML models (`src/baseline_models.py`), and leak-free LOOCV fold-local scaling (`src/preprocessing.py`, `src/cross_validation.py`) were verified and retained.
- Branch `main` was preserved untouched without force-pushing or history rewriting.
