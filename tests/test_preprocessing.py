"""Unit tests for leakage-free fold-wise preprocessing."""

import unittest

import numpy as np

from src.preprocessing import FoldStandardScaler, standardize_fit_transform


class TestPreprocessingNoLeakage(unittest.TestCase):
    def test_scaler_fits_only_on_train_fold(self):
        X_tr = np.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]])
        X_te = np.array([[1000.0, 500.0]])  # Extreme outlier in test fold

        X_tr_s, X_te_s, mu, sd = standardize_fit_transform(X_tr, X_te)
        # Train statistics must be unaffected by X_te
        np.testing.assert_allclose(mu, np.array([20.0, 2.0]), atol=1e-12)
        np.testing.assert_allclose(X_tr_s.mean(axis=0), np.zeros(2), atol=1e-7)
        # Test point should be far from zero because it did not leak into mu/sd
        self.assertGreater(X_te_s[0, 0], 100.0)

    def test_unfitted_scaler_raises(self):
        scaler = FoldStandardScaler()
        with self.assertRaises(RuntimeError):
            scaler.transform(np.ones((2, 2)))


if __name__ == "__main__":
    unittest.main()
