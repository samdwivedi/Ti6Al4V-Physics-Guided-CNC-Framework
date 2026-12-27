"""Unit tests for all 5 ML models, LOOCV, exact SHAP, PPO, and HITL safety gates."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.baseline_models import LSBoostReg, RandomForestReg, RBFSVR
from src.cross_validation import run_loocv_for_target
from src.data_loader import load_primary_dataset
from src.explainability import compute_all_shap, exact_shap_values
from src.llm_advisory import build_advisory_payload, generate_deterministic_advisory
from src.optimization import run_ppo_optimization
from src.pinn_model import PhysicsGuidedPINN
from src.pisre_nf import PISRENF
from src.preprocessing import standardize_fit_transform


class TestModelsAndDownstreamLayers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_primary_dataset()
        cls.X_raw = cls.df[["Vc", "f", "ap", "Time_s"]].values.astype(float)
        cls.y_vb = cls.df["VB"].values.astype(float)

    def test_all_five_model_interfaces_and_positivity(self):
        X_tr, X_te = self.X_raw[:19], self.X_raw[19:]
        y_tr = self.y_vb[:19]
        X_tr_s, X_te_s, _, _ = standardize_fit_transform(X_tr, X_te)

        for mdl, Xtr, Xte in [
            (RBFSVR(), X_tr_s, X_te_s),
            (RandomForestReg(seed=42), X_tr_s, X_te_s),
            (LSBoostReg(seed=42), X_tr_s, X_te_s),
            (PISRENF(), X_tr, X_te),
            (PhysicsGuidedPINN(target_type="wear", seed=42), X_tr, X_te),
        ]:
            pred = mdl.fit(Xtr, y_tr).predict(Xte)
            self.assertEqual(pred.shape, (1,))
            self.assertTrue(np.isfinite(pred[0]))

        # PINN must strictly guarantee positive predictions
        pinn = PhysicsGuidedPINN(target_type="wear", seed=42).fit(self.X_raw, self.y_vb)
        self.assertTrue(np.all(pinn.predict(self.X_raw) > 0.0))

    def test_pinn_save_and_load_exact_roundtrip(self):
        pinn = PhysicsGuidedPINN(target_type="wear", seed=42).fit(self.X_raw, self.y_vb)
        p1 = pinn.predict(self.X_raw)
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = Path(tmpdir) / "pinn_vb.npz"
            pinn.save(fpath)
            loaded = PhysicsGuidedPINN.load(fpath)
            p2 = loaded.predict(self.X_raw)
            np.testing.assert_allclose(p1, p2, rtol=1e-12, atol=1e-12)

    def test_loocv_reproduces_vb_report_metrics(self):
        _, preds, mets, fold_df = run_loocv_for_target(self.X_raw, self.y_vb, target_type="wear")
        self.assertEqual(len(fold_df), 20)
        self.assertAlmostEqual(mets["SVR"]["RMSE"], 28.74, places=1)
        self.assertAlmostEqual(mets["PINN"]["RMSE"], 31.86, places=1)
        self.assertAlmostEqual(mets["PISRE-NF"]["RMSE"], 31.07, places=1)

    def test_exact_shap_additivity(self):
        pinn = PhysicsGuidedPINN(target_type="wear", seed=42).fit(self.X_raw, self.y_vb)
        sv, base_val, max_err = exact_shap_values(pinn, self.X_raw)
        self.assertEqual(sv.shape, (20, 4))
        self.assertLess(max_err, 1e-10)

    def test_ppo_bounds_and_hitl_safety_gate(self):
        pinn_models = {
            "VB": PhysicsGuidedPINN(target_type="wear", seed=42).fit(self.X_raw, self.df["VB"].values),
            "Kz": PhysicsGuidedPINN(target_type="wear", seed=42).fit(self.X_raw, self.df["Kz"].values),
            "Ra": PhysicsGuidedPINN(target_type="roughness", seed=42).fit(self.X_raw, self.df["Ra"].values),
            "Rz": PhysicsGuidedPINN(target_type="roughness", seed=42).fit(self.X_raw, self.df["Rz"].values),
        }
        rec, hist_df, pareto_df = run_ppo_optimization(self.df, pinn_models, ppo_cfg={"n_episodes": 20, "pareto_samples": 50})
        opt = rec["ppo_optimal_compromise_surrogate"]
        bounds = rec["ccd_bounds"]
        self.assertGreaterEqual(opt["Vc"], bounds["Vc_m_per_min"][0] - 1e-6)
        self.assertLessEqual(opt["Vc"], bounds["Vc_m_per_min"][1] + 1e-6)
        self.assertFalse(rec["physically_verified"])
        self.assertEqual(len(hist_df), 20)
        self.assertEqual(len(pareto_df), 50)

        _, _, shap_global_df, _ = compute_all_shap(pinn_models, self.X_raw, self.df["RunOrder"].values)
        payload = build_advisory_payload(rec, shap_global_df)
        adv = generate_deterministic_advisory(payload)
        self.assertTrue(adv["human_approval_required"])
        self.assertFalse(adv["cnc_gcode_generated"])
        self.assertIn("[Accept] / [Modify] / [Reject]", adv["advisory_text"])


if __name__ == "__main__":
    unittest.main()
