"""Unit tests for ML models, PINN, PISRE-NF symbolic export, and strict LOOCV."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.baseline_models import LSBoostReg, RandomForestReg, RBFSVR
from src.cross_validation import build_unified_predictions_table, run_full_loocv
from src.data_loader import load_primary_dataset
from src.pinn_model import PhysicsGuidedPINN
from src.pisre_nf import PISRENF
from src.preprocessing import standardize_fit_transform
from src.utils import load_configs


class TestModelsAndLOOCV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_primary_dataset()
        cls.X = cls.df[["Vc", "f", "ap", "Time_s"]].values.astype(float)
        cls.y_vb = cls.df["VB"].values.astype(float)
        _, cls.mcfg = load_configs()

    def test_baseline_models_fit_predict(self):
        X_tr, X_te, _, _ = standardize_fit_transform(self.X[:18], self.X[18:])
        y_tr = self.y_vb[:18]
        for mdl in [
            RBFSVR(C=5.0, gamma=0.25, epsilon=0.1),
            RandomForestReg(n_estimators=20, max_depth=4, seed=42),
            LSBoostReg(n_estimators=15, learning_rate=0.08, seed=42),
        ]:
            preds = mdl.fit(X_tr, y_tr).predict(X_te)
            self.assertEqual(preds.shape, (2,))
            self.assertTrue(np.all(np.isfinite(preds)))

    def test_pisre_nf_fit_predict_and_symbolic_export(self):
        mdl = PISRENF(alpha=1.5, branch_a_ridge=0.5, k_neighbors=5).fit(self.X, self.y_vb)
        preds = mdl.predict(self.X)
        self.assertEqual(preds.shape, (20,))
        self.assertTrue(np.all(np.isfinite(preds)))
        sym = mdl.export_symbolic_expressions("VB")
        self.assertIn("branch_a_power_law", sym)
        self.assertIn("branch_c_physics_ridge", sym)
        self.assertIn("VB_A =", sym["branch_a_power_law"]["formula"])
        self.assertEqual(len(sym["branch_a_power_law"]["exponents"]), 4)

    def test_pinn_fit_predict_and_checkpoint_roundtrip(self):
        mdl = PhysicsGuidedPINN(target_type="wear", seed=42).fit(self.X, self.y_vb)
        p1 = mdl.predict(self.X)
        self.assertTrue(np.all(np.isfinite(p1)))
        self.assertIn("total_loss", mdl.loss_components_)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "pinn_test.npz"
            mdl.save(ckpt)
            reloaded = PhysicsGuidedPINN.load(ckpt)
            p2 = reloaded.predict(self.X)
            np.testing.assert_allclose(p1, p2, rtol=1e-10, atol=1e-10)

    def test_loocv_reproduces_report_table6_and_unified_table(self):
        res, summary_df, comp_df = run_full_loocv(self.df, model_cfg=self.mcfg["models"], targets=[("VB", "wear")])
        self.assertEqual(len(summary_df), 5)
        self.assertLess(float(comp_df["Diff_RMSE"].abs().max()), 0.01)
        uni = build_unified_predictions_table(res)
        self.assertEqual(len(uni), 100)  # 20 folds x 5 models x 1 target
        for col in ["Fold", "RunOrder", "Model", "Target", "Actual", "Predicted", "Absolute_Error", "Squared_Error"]:
            self.assertIn(col, uni.columns)


if __name__ == "__main__":
    unittest.main()
