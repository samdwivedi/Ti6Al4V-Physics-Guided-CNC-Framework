# Reproducibility Guide

**Research Title**: A Physics-Guided Intelligent Framework for Multi-Response Prediction and Adaptive Optimization in CNC Turning of Ti-6Al-4V

## 1. Environment & Determinism

- **Python**: 3.11+ (`numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`, `openpyxl`, `pyyaml`).
- **Global Random Seed**: `42` (`config/config.yaml`, `src/utils.py::set_global_seed`), propagated deterministically across Random Forest, LSBoost, PINN collocation sampling, and Actor-Critic PPO rollouts.
- **Authoritative Dataset Verification**: `src/data_validation.py` verifies the exact SHA-256 hash (`c8ccc240e665ae0b9b83696d374c54dd919b0a9737ab52cc365cc315929e35f8`) of `data/raw/SAMEER_DWIVEDI_FINAL_DATASET_um.xlsx` before every run.

## 2. Windows PowerShell Setup & Execution

```powershell
# 1. Clone or navigate to the repository
cd F:\Downloads\Ti6Al4V-Physics-Guided-CNC-Framework

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Run automated unit tests (17 tests)
python -m unittest discover -s tests -v

# 5. Execute the computational pipeline in your preferred mode
python main.py --mode quick      # ~0.4s  | Validation, features, surrogates, SHAP, 40-ep PPO smoke run
python main.py --mode standard   # ~10s   | Full 20-fold LOOCV, SHAP, 400-ep Actor-Critic PPO, HITL brief
python main.py --mode full       # ~17s   | Complete run + all 11 publication-grade 300-DPI figures
```

## 3. Verified Execution Timings (Reference Run)

| Command | Runtime | Key Outputs Verified |
|---|---:|---|
| `python -m unittest discover -s tests -v` | 2.83 s | 17 / 17 PASS |
| `python main.py --mode quick` | 0.42 s | Dataset SHA-256 PASS, SHAP `1.71e-13`, 40-ep PPO |
| `python main.py --mode standard` | 10.25 s | LOOCV max RMSE diff `0.0045`, 400-ep PPO, HITL brief |
| `python main.py --mode full` | 16.71 s | All CSV/JSON/NPZ artifacts + 11 figures (300 DPI) |
| All 11 Jupyter Notebooks (fresh kernels) | ~22.0 s | 11 / 11 PASS (`01_dataset_audit.ipynb`–`11_research_results_and_visualization.ipynb`) |

## 4. Optional Live Qwen2.5-7B-Instruct Endpoint

```powershell
$env:QWEN_API_BASE_URL = "http://localhost:8000/v1"
python main.py --stage advisory
```

When `QWEN_API_BASE_URL` is unset, `src/llm_advisory.py` executes the deterministic offline template fallback and marks `live_llm_invoked: false`.
