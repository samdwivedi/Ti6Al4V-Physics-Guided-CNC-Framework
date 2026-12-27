"""Unit tests for vectorized exact SHAP, Actor-Critic PPO with GAE, and Qwen HITL advisory."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data_loader import load_primary_dataset
from src.explainability import compute_all_shap, exact_shap_values
from src.llm_advisory import build_advisory_payload, generate_deterministic_advisory, query_qwen_advisory
from src.optimization import StateDependentPPOAgent, compute_gae, ppo_reward, run_ppo_optimization
from src.pinn_model import PhysicsGuidedPINN
from src.utils import load_configs


class TestSHAPPPOAndHITL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_primary_dataset()
        cls.X = cls.df[["Vc", "f", "ap", "Time_s"]].values.astype(float)
        _, cls.mcfg = load_configs()
        cls.pinn_models = {}
        for t, tt in [("VB", "wear"), ("Kz", "wear"), ("Ra", "roughness"), ("Rz", "roughness")]:
            cls.pinn_models[t] = PhysicsGuidedPINN(target_type=tt, seed=42).fit(cls.X, cls.df[t].values.astype(float))

    def test_vectorized_exact_shap_additivity_and_determinism(self):
        sv1, b1, err1 = exact_shap_values(self.pinn_models["VB"], self.X)
        sv2, b2, err2 = exact_shap_values(self.pinn_models["VB"], self.X)
        self.assertEqual(sv1.shape, (20, 4))
        self.assertLess(err1, 1e-11)
        self.assertAlmostEqual(b1, b2, places=12)
        np.testing.assert_allclose(sv1, sv2, rtol=1e-12, atol=1e-12)

    def test_compute_gae_exact_formula(self):
        rewards = np.array([1.0, 2.0, 3.0])
        values = np.array([0.5, 1.0, 1.5])
        adv, ret = compute_gae(rewards, values, next_value=0.0, gamma=0.98, gae_lambda=0.96)
        self.assertEqual(adv.shape, (3,))
        self.assertEqual(ret.shape, (3,))
        # Last step: delta_2 = 3.0 + 0.98*0 - 1.5 = 1.5
        self.assertAlmostEqual(adv[2], 1.5, places=10)
        np.testing.assert_allclose(ret, adv + values, rtol=1e-12)

    def test_ppo_reward_penalties(self):
        r_safe = ppo_reward(vb=70.0, ra=1.5, mrr=250.0)
        r_viol = ppo_reward(vb=160.0, ra=4.0, mrr=250.0)
        self.assertGreater(r_safe, r_viol)

    def test_actor_critic_ppo_bounds_checkpoint_and_reproducibility(self):
        cfg_small = dict(self.mcfg["ppo"])
        cfg_small["n_episodes"] = 20
        cfg_small["pareto_samples"] = 50
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ppo_ckpt.npz"
            rec1, hist1, pareto1 = run_ppo_optimization(self.df, self.pinn_models, ppo_cfg=cfg_small, checkpoint_path=ckpt)
            rec2, _, _ = run_ppo_optimization(self.df, self.pinn_models, ppo_cfg=cfg_small)
            self.assertTrue(ckpt.exists())
            reloaded = StateDependentPPOAgent.load(ckpt)
            self.assertEqual(reloaded.state_dim, 8)
            self.assertEqual(reloaded.action_dim, 3)

            # Bounds strictly enforced
            opt = rec1["ppo_optimal_compromise_surrogate"]
            b = rec1["ccd_bounds"]
            self.assertTrue(b["Vc_m_per_min"][0] <= opt["Vc"] <= b["Vc_m_per_min"][1])
            self.assertTrue(b["f_mm_per_rev"][0] <= opt["f"] <= b["f_mm_per_rev"][1])
            self.assertTrue(b["ap_mm"][0] <= opt["ap"] <= b["ap_mm"][1])
            self.assertFalse(rec1["physically_verified"])
            self.assertEqual(len(hist1), 20)
            self.assertEqual(len(pareto1), 50)
            # Reproducibility with fixed seed
            self.assertAlmostEqual(opt["Vc"], rec2["ppo_optimal_compromise_surrogate"]["Vc"], places=10)

    def test_qwen_hitl_offline_fallback_and_no_gcode(self):
        _, _, shap_global, _ = compute_all_shap(self.pinn_models, self.X, self.df["RunOrder"].values)
        cfg_small = dict(self.mcfg["ppo"])
        cfg_small["n_episodes"] = 10
        cfg_small["pareto_samples"] = 20
        rec, _, _ = run_ppo_optimization(self.df, self.pinn_models, ppo_cfg=cfg_small)
        payload = build_advisory_payload(rec, shap_global)
        adv = query_qwen_advisory(payload, api_base_url=None)
        self.assertEqual(adv["inference_mode"], "deterministic_offline_fallback")
        self.assertFalse(adv["live_llm_invoked"])
        self.assertTrue(adv["human_approval_required"])
        self.assertFalse(adv["cnc_gcode_generated"])
        for gtok in ["G00 ", "G01 ", "G96 ", "M03 "]:
            self.assertNotIn(gtok, adv["advisory_text"].upper())
        # Trigger warning test
        payload_warn = dict(payload)
        payload_warn["ppo_recommendation"] = dict(payload["ppo_recommendation"], VB=320.0, Ra=3.5)
        adv_w = generate_deterministic_advisory(payload_warn)
        self.assertGreaterEqual(len(adv_w["warnings"]), 2)


if __name__ == "__main__":
    unittest.main()
