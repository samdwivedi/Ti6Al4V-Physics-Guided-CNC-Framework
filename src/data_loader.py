"""Authoritative dataset loader for the 20-run Ti-6Al-4V CCD Excel workbook."""

from __future__ import annotations

from datetime import time, timedelta
from pathlib import Path
from typing import Dict

import numpy as np
import openpyxl
import pandas as pd

from src.utils import load_configs, resolve_path


REQUIRED_RAW_COLUMNS = [
    "StdOrder",
    "RunOrder",
    "PtType",
    "Blocks",
    "Speed (m/min)",
    "Feed (mm/rev)",
    "DoC (mm)",
    "Length of Cut (mm)",
    "Time Taken (hh:mm:ss)",
    "Flank Wear (um)",
    "Crater Wear (um)",
    "Ra (um)",
    "Rz (um)",
    "Rt (um)",
    "Sa (um)",
    "Sz (um)",
]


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
    if 0.0 < num < 1.0:
        return float(round(num * 86400.0))
    return num


def _standardize_columns(df: pd.DataFrame, diameter_mm: float = 30.0) -> pd.DataFrame:
    """Add standardized research-variable columns while keeping raw columns intact."""
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in source workbook: {missing}")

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
    """Load the authoritative 20-run experimental dataset from Sheet1."""
    cfg, _ = load_configs()
    path = resolve_path(xlsx_path or cfg["paths"]["raw_dataset"])
    sheet = cfg["dataset"]["primary_sheet"]
    diameter_mm = float(cfg["experimental_setup"]["workpiece_diameter_mm"])
    raw = pd.read_excel(path, sheet_name=sheet)
    return _standardize_columns(raw, diameter_mm=diameter_mm)
