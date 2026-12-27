"""Force-free physics-derived feature engineering for Ti-6Al-4V dry CNC turning.

Equations follow Section 4.1–4.2 of the End Review Report:
  1. Spindle speed:       N = 1000 * Vc / (pi * D)                [rpm]
  2. Kinematic time:      tc = 60 * Lc / (N * f)                  [s]
  3. Material removal:    MRR = (1000 / 60) * Vc * f * ap         [mm^3/s]
  4. Geometric roughness: Ra_th = (f^2 / (8 * r_n)) * 1000        [um]
  5. Uncut chip area:     A_chip = f * ap                         [mm^2]
  6. Thermal-kinematic:   I_Vf = Vc * f                           [m*mm/min]
  7. Volumetric MRR idx:  MRR_idx = Vc * f * ap                   [cm^3/min proxy]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PHYSICS_FEATURE_NAMES = [
    "Vc",
    "f",
    "ap",
    "tc",
    "Ra_th",
    "A_chip",
    "I_Vf",
    "MRR_idx",
]


def compute_spindle_speed(Vc_m_per_min: np.ndarray | float, diameter_mm: float = 30.0) -> np.ndarray | float:
    """Compute spindle rotational speed N [rpm] = 1000 * Vc / (pi * D)."""
    return (1000.0 * np.asarray(Vc_m_per_min, dtype=float)) / (np.pi * diameter_mm)


def compute_kinematic_cutting_time(
    Vc_m_per_min: np.ndarray | float,
    feed_mm_per_rev: np.ndarray | float,
    cutting_length_mm: float = 200.0,
    diameter_mm: float = 30.0,
) -> np.ndarray | float:
    """Compute kinematic pass duration tc [s] = 60 * Lc / (N * f)."""
    N_rpm = compute_spindle_speed(Vc_m_per_min, diameter_mm=diameter_mm)
    return (60.0 * cutting_length_mm) / (N_rpm * np.asarray(feed_mm_per_rev, dtype=float))


def compute_mrr(
    Vc_m_per_min: np.ndarray | float,
    feed_mm_per_rev: np.ndarray | float,
    doc_mm: np.ndarray | float,
) -> np.ndarray | float:
    """Compute theoretical Material Removal Rate MRR [mm^3/s] = (1000/60) * Vc * f * ap."""
    return (1000.0 / 60.0) * np.asarray(Vc_m_per_min, dtype=float) * np.asarray(feed_mm_per_rev, dtype=float) * np.asarray(doc_mm, dtype=float)


def compute_theoretical_roughness(feed_mm_per_rev: np.ndarray | float, nose_radius_mm: float = 0.8) -> np.ndarray | float:
    """Compute ideal geometric feed-mark roughness Ra_th [um] = (f^2 / (8 * r_n)) * 1000."""
    f = np.asarray(feed_mm_per_rev, dtype=float)
    return (f ** 2) / (8.0 * nose_radius_mm) * 1000.0


def build_physics_features(X_in: np.ndarray, r_n: float = 0.8) -> np.ndarray:
    """Build the 8-dimensional force-free physics feature matrix x_phi.

    Args:
        X_in: Array of shape (n_samples, 4) with columns [Vc, f, ap, tc].
        r_n: Tool insert nose radius in mm (0.8 mm for TNMG160408).

    Returns:
        Array of shape (n_samples, 8): [Vc, f, ap, tc, Ra_th, A_chip, I_Vf, MRR_idx].
    """
    X = np.asarray(X_in, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    Vc = X[:, 0]
    f = X[:, 1]
    ap = X[:, 2]
    tc = X[:, 3]
    Ra_th = (f ** 2) / (8.0 * r_n) * 1000.0  # um
    A_chip = f * ap                           # mm^2
    I_Vf = Vc * f                             # m*mm/min
    MRR_idx = Vc * f * ap                     # cm^3/min proxy
    return np.column_stack([Vc, f, ap, tc, Ra_th, A_chip, I_Vf, MRR_idx])


def build_physics_dataframe(df: pd.DataFrame, r_n: float = 0.8) -> pd.DataFrame:
    """Attach the 4 engineered physics features to a copy of the experimental DataFrame."""
    X_raw = df[["Vc", "f", "ap", "Time_s"]].values
    Xp = build_physics_features(X_raw, r_n=r_n)
    out = df.copy()
    out["Ra_th_um"] = Xp[:, 4]
    out["A_chip_mm2"] = Xp[:, 5]
    out["I_Vf_m_mm_min"] = Xp[:, 6]
    out["MRR_idx"] = Xp[:, 7]
    return out
