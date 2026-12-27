"""Unit tests for authoritative dataset loading, validation, and configuration."""

import unittest

import numpy as np

from src.data_loader import REQUIRED_RAW_COLUMNS, excel_time_to_seconds, load_primary_dataset
from src.data_validation import validate_dataset
from src.utils import load_configs


class TestDataLoaderAndValidation(unittest.TestCase):
    def test_config_loading(self):
        cfg, mcfg = load_configs()
        self.assertEqual(cfg["dataset"]["primary_sheet"], "Sheet1")
        self.assertEqual(cfg["dataset"]["expected_rows"], 20)
        self.assertIn("PINN", mcfg["models"])
        self.assertIn("gamma", mcfg["ppo"])
        self.assertIn("gae_lambda", mcfg["ppo"])

    def test_excel_time_conversion(self):
        self.assertAlmostEqual(excel_time_to_seconds("00:00:58"), 58.0, places=5)
        self.assertAlmostEqual(excel_time_to_seconds("00:01:30"), 90.0, places=5)
        self.assertAlmostEqual(excel_time_to_seconds(58.0 / 86400.0), 58.0, places=5)

    def test_primary_dataset_shape_and_schema(self):
        df = load_primary_dataset()
        self.assertEqual(len(df), 20)
        for col in REQUIRED_RAW_COLUMNS:
            self.assertIn(col, df.columns)
        for col in ["Vc", "f", "ap", "Time_s", "VB", "Kz", "Ra", "Rz", "Rt", "Sa", "Sz"]:
            self.assertIn(col, df.columns)
            self.assertTrue(np.all(df[col].values > 0))
        self.assertEqual(int(df.isna().sum().sum()), 0)

    def test_dataset_validation_all_checks_pass(self):
        audit = validate_dataset()
        self.assertTrue(audit["all_checks_passed"], f"Failed checks: {audit['checks']}")
        self.assertEqual(audit["ccd_composition"]["factorial_runs_PtType_1"], 8)
        self.assertEqual(audit["ccd_composition"]["axial_runs_PtType_neg1"], 6)
        self.assertEqual(audit["ccd_composition"]["centre_runs_PtType_0"], 6)


if __name__ == "__main__":
    unittest.main()
