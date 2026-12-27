"""Authoritative dataset loader for the 20-run Ti-6Al-4V CCD Excel workbook."""

from __future__ import annotations

from datetime import time, timedelta
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import openpyxl
import pandas as pd

from src.utils import load_configs, resolve_path


def excel_time_to_seconds(val: object) -> float:
    """Convert Excel duration values to seconds.

    Handles:
      - Excel float day-fraction (e.g., 0.000671296... * 86400 == 58 s)
      - pandas/Python timedelta
      - datetime.time
      - 'hh:mm:ss' strings
    """
    if pd.isna(val):
        return float("nan")
    if isinstance(val, (pd.Timedelta, timedelta)):
        return float(round(val.total_seconds(), 6))
    if isinstance(val, time):
        return float(val.hour * 3600 + val.minute * 60 + val.second + val.microsecond * 1e-6)
    if isinstance(val, str):
        parts = [float(x) for x in val.strip().split(":")]
        if len(parts) == 3:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
        return float(val)
    num = float(val)
    # Excel stores hh:mm:ss cells as a fraction of a 24-hour day (< 1.0 for <24h)
    if 0.0 < num < 1.0:
        return float(round(num * 86400.0))
    return num


def _standardize_columns(df: pd.DataFrame, diameter_mm: float = 30.0) -> pd.DataFrame:
    """Add standardized research-variable columns while keeping raw columns intact."""
    out = df.copy()
    out["Time_s"] = out["Time Taken (hh:mm:ss)"].apply(excel_time_to_seconds).astype(float)
    out["Vc"] = out["Speed (m/min)"].astype(float)
    out["f"] = out["Feed (mm/rev)"].astype(float)
    out["ap"] = out["DoC (mm)"].astype(float)
    out["L"] = out["Length of Cut (mm)"].astype(float)
    out["N_rpm"] = (1000.0 * out["Vc"]) / (np.pi * diameter_mm)
    out["tc_kinematic_s"] = (60.0 * out["L"]) / (out["N_rpm"] * out["f"])
    out["MRR"] = out["Vc"] * out["f"] * out["ap"] * (1000.0 / 60.0)  # mm^3/s
    out["VB"] = out["Flank Wear (um)"].astype(float)
    out["Kz"] = out["Crater Wear (um)"].astype(float)
    out["Ra"] = out["Ra (um)"].astype(float)
    out["Rz"] = out["Rz (um)"].astype(float)
    out["Rt"] = out["Rt (um)"].astype(float)
    out["Sa"] = out["Sa (um)"].astype(float)
    out["Sz"] = out["Sz (um)"].astype(float)
    out = out.sort_values("RunOrder").reset_index(drop=True)
    return out


def inspect_workbook_sheets(xlsx_path: str | Path | None = None) -> Dict[str, Dict[str, object]]:
    """Return sheet names, dimensions, columns, and dtypes for the source Excel workbook."""
    cfg, _ = load_configs()
    path = resolve_path(xlsx_path or cfg["paths"]["raw_dataset"])
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    info: Dict[str, Dict[str, object]] = {}
    for sheet in wb.sheetnames:
        df = pd.read_excel(path, sheet_name=sheet)
        info[sheet] = {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "columns": list(df.columns),
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
            "null_counts": {c: int(df[c].isna().sum()) for c in df.columns},
        }
    wb.close()
    return info


def load_primary_dataset(xlsx_path: str | Path | None = None) -> pd.DataFrame:
    """Load the unchanged 20-run experimental dataset from Original_Data_Unchanged."""
    cfg, _ = load_configs()
    path = resolve_path(xlsx_path or cfg["paths"]["raw_dataset"])
    sheet = cfg["dataset"]["primary_sheet"]
    diameter_mm = float(cfg["experimental_setup"]["workpiece_diameter_mm"])
    raw = pd.read_excel(path, sheet_name=sheet)
    return _standardize_columns(raw, diameter_mm=diameter_mm)


def load_sa_sensitivity_dataset(
    xlsx_path: str | Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the Sa trend-comparison sheet, Run 7/8 estimates table, and Read_Me notes.

    Returns:
        (df_comparison, df_estimates, df_readme)
    """
    cfg, _ = load_configs()
    path = resolve_path(xlsx_path or cfg["paths"]["raw_dataset"])
    diameter_mm = float(cfg["experimental_setup"]["workpiece_diameter_mm"])

    df_comp = pd.read_excel(path, sheet_name=cfg["dataset"]["comparison_sheet"])
    df_comp = _standardize_columns(df_comp, diameter_mm=diameter_mm)
    df_comp["Sa_original_measured"] = df_comp["Sa_original_measured (um)"].astype(float)
    df_comp["Sa_trend_estimate_NOT_MEASURED"] = df_comp[
        "Sa_trend_estimate_NOT_MEASURED (um)"
    ].astype(float)
    df_comp["is_sa_estimated"] = ~np.isclose(
        df_comp["Sa_original_measured"], df_comp["Sa_trend_estimate_NOT_MEASURED"], rtol=0, atol=1e-9
    )

    df_est = pd.read_excel(path, sheet_name=cfg["dataset"]["estimates_sheet"])
    df_readme = pd.read_excel(path, sheet_name=cfg["dataset"]["readme_sheet"])
    return df_comp, df_est, df_readme
