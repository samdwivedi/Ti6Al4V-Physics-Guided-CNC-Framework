# Reproducibility Guide (Windows PowerShell & Linux/macOS)

## 1. Environment Setup (Windows PowerShell)
```powershell
git clone https://github.com/samdwivedi/Ti6Al4V-Physics-Guided-CNC-Framework.git
cd Ti6Al4V-Physics-Guided-CNC-Framework
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Full Pipeline Execution
```powershell
# Run all stages end-to-end (~20 seconds)
python main.py

# Or run individual stages
python main.py --stage validate
python main.py --stage features
python main.py --stage loocv
python main.py --stage shap
python main.py --stage ppo
python main.py --stage sa_sensitivity
```

## 3. Running Unit Tests
```powershell
python -m unittest discover -s tests -v
# Or with pytest:
pytest -v
```

## 4. Running Jupyter Notebooks
```powershell
jupyter lab notebooks/
```
All 11 notebooks use portable relative paths (`PROJECT_ROOT = Path.cwd().parent`) and are pre-executed with verified outputs.

## 5. Deterministic Seeds & Verification
- Global seed: `42` (`config/config.yaml`); fold seeds: `42 + fold_index`.
- Dataset provenance verified via SHA-256 checksum inside `src/data_validation.py`.
- All Report Table 6 LOOCV metrics reproduce within rounding precision (`max |diff| = 0.0045`).
