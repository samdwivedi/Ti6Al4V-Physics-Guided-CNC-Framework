"""Unit tests for data_loader and data_validation modules."""

import math
import unittest

import numpy as np

from src.data_loader import (
    excel_time_to_seconds,
    inspect_workbook_sheets,
    load_primary_dataset,
    load_sa_sensitivity_dataset,
)
from src.data_validation import validate_dataset
from src.physics_features import (
    build_physics_features,
    compute_kinematic_cutting_time,
    compute_mrr,
    compute_spindle_speed,
    compute_theoretical_roughness,
)


class TestDataLoaderAndPhysics(unittest.TestCase):
    def test_workbook_sheets_and_dimensions(self):
        sheets = inspect_workbook_sheets()
        self.assertIn("Original_Data_Unchanged", sheets)
        self.assertIn("Sa_Trend_Comparison", sheets)
        self.assertIn("Run7_Run8_Estimates", sheets)
        self.assertIn("Read_Me", sheets)
        self.assertEqual(sheets["Original_Data_Unchanged"]["rows"], 20)
        self.assertEqual(sheets["Original_Data_Unchanged"]["cols"], 16)

    def test_primary_dataset_integrity(self):
        df = load_primary_dataset()
        self.assertEqual(len(df), 20)
        self.assertEqual(int(df.isna().sum().sum()), 0)
        self.assertEqual(list(df["RunOrder"]), list(range(1, 21)))
        # Verify Run 7 and Run 8 are retained verbatim (not altered or dropped)
        run7 = df[df["RunOrder"] == 7].iloc[0]
        run8 = df[df["RunOrder"] == 8].iloc[0]
        self.assertAlmostEqual(run7["Ra"], 0.359, places=3)
        self.assertAlmostEqual(run7["Sa"], 20.101, places=3)
        self.assertAlmostEqual(run8["Ra"], 0.249, places=3)
        self.assertAlmostEqual(run8["Sa"], 3.750, places=3)

    def test_sa_sensitivity_isolation(self):
        df_comp, df_est, _ = load_sa_sensitivity_dataset()
        self.assertEqual(len(df_est), 2)
        est_runs = df_comp.loc[df_comp["is_sa_estimated"], "RunOrder"].tolist()
        self.assertEqual(est_runs, [7, 8])
        # Original Sa column must remain unchanged
        self.assertAlmostEqual(df_comp.loc[df_comp["RunOrder"] == 7, "Sa"].iloc[0], 20.101, places=3)
        self.assertAlmostEqual(
            df_comp.loc[df_comp["RunOrder"] == 7, "Sa_trend_estimate_NOT_MEASURED"].iloc[0],
            1.011,
            places=3,
        )

    def test_excel_time_fraction_conversion(self):
        self.assertEqual(excel_time_to_seconds(58.0 / 86400.0), 58.0)
        self.assertEqual(excel_time_to_seconds("00:01:05"), 65.0)

    def test_validate_dataset_all_pass(self):
        audit = validate_dataset()
        self.assertTrue(audit["all_checks_passed"], msg=f"Failed checks: {audit['checks']}")

    def test_physics_equations_against_manual_calculations(self):
        # Centre point: Vc=125 m/min, f=0.15 mm/rev, ap=0.75 mm, D=30 mm, Lc=200 mm, r_n=0.8 mm
        N = float(compute_spindle_speed(125.0, diameter_mm=30.0))
        self.assertAlmostEqual(N, 1000.0 * 125.0 / (math.pi * 30.0), places=6)

        tc = float(compute_kinematic_cutting_time(125.0, 0.15, cutting_length_mm=200.0, diameter_mm=30.0))
        self.assertAlmostEqual(tc, 60.0 * 200.0 / (N * 0.15), places=6)

        mrr = float(compute_mrr(125.0, 0.15, 0.75))
        self.assertAlmostEqual(mrr, (1000.0 / 60.0) * 125.0 * 0.15 * 0.75, places=6)

        ra_th = float(compute_theoretical_roughness(0.15, nose_radius_mm=0.8))
        self.assertAlmostEqual(ra_th, (0.15 ** 2) / (8.0 * 0.8) * 1000.0, places=6)

        X_phi = build_physics_features(np.array([[125.0, 0.15, 0.75, 65.0]]), r_n=0.8)
        self.assertEqual(X_phi.shape, (1, 8))
        self.assertAlmostEqual(X_phi[0, 4], ra_th, places=6)
        self.assertAlmostEqual(X_phi[0, 5], 0.15 * 0.75, places=6)
        self.assertAlmostEqual(X_phi[0, 6], 125.0 * 0.15, places=6)
        self.assertAlmostEqual(X_phi[0, 7], 125.0 * 0.15 * 0.75, places=6)


if __name__ == "__main__":
    unittest.main()
