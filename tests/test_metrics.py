"""Unit tests for regression metrics and safe MAPE handling."""

import unittest

import numpy as np

from src.metrics import compute_metrics


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        y = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        m = compute_metrics(y, y, p_features=2)
        self.assertAlmostEqual(m["RMSE"], 0.0, places=10)
        self.assertAlmostEqual(m["MAE"], 0.0, places=10)
        self.assertAlmostEqual(m["R2"], 1.0, places=10)
        self.assertAlmostEqual(m["Adj_R2"], 1.0, places=10)
        self.assertAlmostEqual(m["MAPE"], 0.0, places=10)

    def test_zero_safe_mape(self):
        y_true = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
        y_pred = np.array([0.0, 11.0, 19.0, 30.0, 40.0, 50.0])
        m = compute_metrics(y_true, y_pred, p_features=2)
        self.assertTrue(np.isfinite(m["MAPE"]))
        self.assertGreaterEqual(m["MAPE"], 0.0)


if __name__ == "__main__":
    unittest.main()
