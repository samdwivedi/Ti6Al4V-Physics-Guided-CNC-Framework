# Dataset Documentation and Integrity Policy

## Source Workbook
- **Authoritative file**: `data/raw/CNC_Final_Dataset_Sa_Trend_Comparison.xlsx` (mirrored identically as `data/raw/original_dataset.xlsx` for compatibility)
- **SHA-256 Checksum**: `c4fd766b78901b80a2714634f306490579fac46f1fc45a69fa9b682182cb6874`
- **Experimental Design**: 20-run rotatable Central Composite Design (CCD, $\alpha = 1.682$) for dry CNC turning of Ti-6Al-4V Grade 5 ($D = 30\,\text{mm}$, $L_{tot} = 300\,\text{mm}$, $L_c = 200\,\text{mm}$, TNMG160408 insert with $r_n = 0.8\,\text{mm}$, Siemens SINUMERIK 828D, Olympus optical microscope).

## Workbook Sheets
1. `Original_Data_Unchanged` (20 rows x 16 columns): Preserves every original experimental measurement verbatim. Used for **all primary scientific modeling, LOOCV, SHAP, and PPO workflows**.
2. `Sa_Trend_Comparison` (20 rows x 18 columns): Retains all original columns plus two side-by-side comparison columns (`Sa_original_measured (um)` and `Sa_trend_estimate_NOT_MEASURED (um)`), modifying only `Sa` for Runs 7 and 8 in the separate trend-estimate column.
3. `Run7_Run8_Estimates` (2 rows x 4 columns): Documents the quadratic response-surface estimates for Runs 7 and 8 (`20.101 -> 1.011 um` and `3.750 -> 1.023 um`) fitted using the other 18 runs.
4. `Read_Me`: Original provenance and non-replacement warnings.

## Data Integrity Rules
- Never modify, smooth, or drop any of the 20 original experimental runs.
- `Time Taken (hh:mm:ss)` is stored in Excel as a fractional day (`float64`, e.g., `0.000671296... * 86400 = 58 s`) and converted cleanly to integer seconds `Time_s` inside `src/data_loader.py`.
- Trend-estimated `Sa` values for Runs 7 and 8 are **model-derived estimates, not microscope measurements**. They are isolated strictly to the sensitivity analysis workflow (`notebooks/10_Sa_sensitivity_analysis.ipynb` and `data/processed/sa_sensitivity_dataset.csv`) and are never substituted into primary experimental results.
