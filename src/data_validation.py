"""Automated dataset integrity, repeatability, and traceability validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_loader import (
    inspect_workbook_sheets,
    load_primary_dataset,
    load_sa_sensitivity_dataset,
)
from src.utils import compute_sha256, load_configs, resolve_path


def validate_dataset(xlsx_path: str | Path | None = None) -> Dict[str, Any]:
    """Run a comprehensive integrity audit on the source Excel workbook.

    Verifies:
      - File SHA-256 checksum
      - Exact sheet presence and dimensions
      - 20 experimental runs, 0 missing values, 0 duplicate RunOrders/StdOrders
      - Exact preservation of VB, Kz, Ra, Rz, Rt, Sz between primary and comparison sheets
      - Isolation of trend-estimated Sa strictly to Runs 7 and 8
      - Centre-point repeatability statistics (6 replicates at PtType == 0)
    """
    cfg, _ = load_configs()
    path = resolve_path(xlsx_path or cfg["paths"]["raw_dataset"])
    sha256 = compute_sha256(path)
    sheets = inspect_workbook_sheets(path)

    df = load_primary_dataset(path)
    df_comp, df_est, df_readme = load_sa_sensitivity_dataset(path)

    checks: Dict[str, bool] = {}
    checks["expected_row_count_20"] = len(df) == int(cfg["dataset"]["expected_rows"])
    checks["zero_missing_values_primary"] = int(df.isna().sum().sum()) == 0
    checks["zero_duplicate_run_orders"] = int(df["RunOrder"].duplicated().sum()) == 0
    checks["zero_duplicate_std_orders"] = int(df["StdOrder"].duplicated().sum()) == 0
    checks["all_responses_strictly_positive"] = bool(
        (df[["VB", "Kz", "Ra", "Rz", "Rt", "Sa", "Sz"]] > 0).all().all()
    )

    # Traceability: non-Sa columns identical between Original_Data_Unchanged and Sa_Trend_Comparison
    shared_cols = [
        "StdOrder", "RunOrder", "PtType", "Blocks",
        "Speed (m/min)", "Feed (mm/rev)", "DoC (mm)", "Length of Cut (mm)",
        "Flank Wear (um)", "Crater Wear (um)", "Ra (um)", "Rz (um)", "Rt (um)", "Sa (um)", "Sz (um)",
    ]
    max_diff = 0.0
    for c in shared_cols:
        max_diff = max(max_diff, float(np.max(np.abs(df[c].astype(float) - df_comp[c].astype(float)))))
    checks["primary_and_comparison_sheets_exact_match"] = max_diff < 1e-12

    est_runs = df_comp.loc[df_comp["is_sa_estimated"], "RunOrder"].astype(int).tolist()
    checks["sa_estimates_isolated_to_runs_7_and_8"] = est_runs == [7, 8]
    checks["sha256_matches_config"] = sha256 == cfg["dataset"]["sha256"]

    # Centre-point repeatability (PtType == 0)
    cp = df[df["PtType"] == 0]
    cp_stats: Dict[str, Dict[str, float]] = {}
    for col in ["VB", "Kz", "Ra", "Rz", "Rt", "Sa", "Sz"]:
        vals = cp[col].values
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=1))
        cp_stats[col] = {
            "n": int(len(vals)),
            "mean": mean_v,
            "sd": sd_v,
            "cv_pct": float(100.0 * sd_v / mean_v) if mean_v > 0 else float("nan"),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    # Descriptive statistics across all 20 runs
    desc_cols = ["Vc", "f", "ap", "Time_s", "N_rpm", "MRR", "VB", "Kz", "Ra", "Rz", "Rt", "Sa", "Sz"]
    descriptive: Dict[str, Dict[str, float]] = {}
    for col in desc_cols:
        s = df[col]
        mean_v = float(s.mean())
        sd_v = float(s.std(ddof=1))
        descriptive[col] = {
            "mean": mean_v,
            "median": float(s.median()),
            "sd": sd_v,
            "cv_pct": float(100.0 * sd_v / mean_v) if mean_v > 0 else float("nan"),
            "min": float(s.min()),
            "max": float(s.max()),
            "skew": float(s.skew()),
            "kurtosis": float(s.kurt()),
        }

    # Run 7 and Run 8 audit details
    run78 = df_comp[df_comp["RunOrder"].isin([7, 8])][
        [
            "RunOrder", "StdOrder", "PtType", "Vc", "f", "ap", "Time_s",
            "VB", "Kz", "Ra", "Rz", "Rt", "Sa_original_measured",
            "Sa_trend_estimate_NOT_MEASURED", "Sz",
        ]
    ].to_dict(orient="records")

    return {
        "source_file": str(path.name),
        "sha256": sha256,
        "all_checks_passed": all(checks.values()),
        "checks": checks,
        "sheets": sheets,
        "ccd_composition": {
            "factorial_runs_PtType_1": int((df["PtType"] == 1).sum()),
            "axial_runs_PtType_neg1": int((df["PtType"] == -1).sum()),
            "centre_runs_PtType_0": int((df["PtType"] == 0).sum()),
            "total_runs": int(len(df)),
        },
        "centre_point_repeatability": cp_stats,
        "descriptive_statistics": descriptive,
        "run7_run8_investigation": run78,
        "readme_notes": df_readme.iloc[:, 0].astype(str).tolist(),
    }
