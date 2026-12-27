"""Automated dataset integrity, repeatability, and traceability validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.data_loader import (
    REQUIRED_RAW_COLUMNS,
    inspect_workbook_sheets,
    load_primary_dataset,
)
from src.utils import compute_sha256, load_configs, resolve_path


def validate_dataset(xlsx_path: str | Path | None = None) -> Dict[str, Any]:
    """Run a comprehensive integrity audit on the authoritative Excel workbook.

    Verifies:
      - File SHA-256 checksum
      - Exact sheet presence, required columns, and dimensions (20 rows x 16 raw columns)
      - 0 missing values, 0 duplicate RunOrders/StdOrders
      - Strict positivity of all machining inputs and measured responses
      - Rotatable CCD composition (8 factorial, 6 axial, 6 centre replicates)
      - Centre-point repeatability statistics (PtType == 0)
    """
    cfg, _ = load_configs()
    path = resolve_path(xlsx_path or cfg["paths"]["raw_dataset"])
    sha256 = compute_sha256(path)
    sheets = inspect_workbook_sheets(path)
    primary_sheet = cfg["dataset"]["primary_sheet"]

    df = load_primary_dataset(path)

    checks: Dict[str, bool] = {}
    checks["primary_sheet_present"] = primary_sheet in sheets
    checks["required_columns_present"] = all(c in df.columns for c in REQUIRED_RAW_COLUMNS)
    checks["expected_row_count_20"] = len(df) == int(cfg["dataset"]["expected_rows"])
    checks["zero_missing_values"] = int(df.isna().sum().sum()) == 0
    checks["zero_duplicate_run_orders"] = int(df["RunOrder"].duplicated().sum()) == 0
    checks["zero_duplicate_std_orders"] = int(df["StdOrder"].duplicated().sum()) == 0
    checks["all_inputs_strictly_positive"] = bool(
        (df[["Vc", "f", "ap", "Time_s"]] > 0).all().all()
    )
    checks["all_responses_strictly_positive"] = bool(
        (df[["VB", "Kz", "Ra", "Rz", "Rt", "Sa", "Sz"]] > 0).all().all()
    )
    checks["ccd_8_6_6_structure"] = (
        int((df["PtType"] == 1).sum()) == 8
        and int((df["PtType"] == -1).sum()) == 6
        and int((df["PtType"] == 0).sum()) == 6
    )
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

    return {
        "source_file": str(path.name),
        "primary_sheet": primary_sheet,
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
    }
