from __future__ import annotations

import unittest

import numpy as np

from green_h2 import GreenHydrogenEnv, generate_proxy_data


class GreenHydrogenEnvTests(unittest.TestCase):
    def make_env(self, horizon=48):
        return GreenHydrogenEnv(data=generate_proxy_data(horizon=horizon, seed=7), seed=7)

    def test_reset_is_deterministic(self):
        first = self.make_env()
        second = self.make_env()
        obs1, _ = first.reset(seed=123)
        obs2, _ = second.reset(seed=123)
        np.testing.assert_array_equal(obs1, obs2)

    def test_extreme_actions_keep_constraints(self):
        env = self.make_env()
        obs, _ = env.reset(seed=1)
        for action in (np.array([-1.0, -1.0]), np.array([1.0, 1.0])):
            obs, reward, terminated, truncated, info = env.step(action)
            self.assertTrue(np.isfinite(reward))
            self.assertGreaterEqual(info["soc"], 0.2)
            self.assertLessEqual(info["soc"], 0.8)
            self.assertLessEqual(abs(info["P_ess"]), 500.0 + 1e-9)
            self.assertLessEqual(info["P_total"], 1000.0 + 1e-9)
            self.assertGreaterEqual(info["P_total"], -1e-9)

    def test_energy_balance_and_efficiency(self):
        env = self.make_env(horizon=1)
        obs, _ = env.reset()
        _, _, _, _, info = env.step(np.array([0.0, -1.0]))
        source_to_load = info["pv_to_electrolyzer_kw"] + info["ess_discharge_kw"] + info["grid_import_kw"]
        self.assertAlmostEqual(source_to_load, info["P_total"], places=8)
        pv_out = (
            info["pv_to_electrolyzer_kw"]
            + info["ess_charge_kw"]
            + info["grid_export_kw"]
            + info["curtailment_kw"]
        )
        self.assertAlmostEqual(pv_out, info["pv_available_kw"], places=8)
        self.assertAlmostEqual(
            info["P_ess"], info["ess_discharge_kw"] - info["ess_charge_kw"], places=8
        )

    def test_engineering_proxy_is_non_negative(self):
        env = self.make_env()
        for power in np.linspace(0, 1000, 20):
            self.assertGreaterEqual(env.hydrogen_production(power), 0.0)

    def test_engineering_hydrogen_proxy_has_physical_scale(self):
        env = self.make_env()
        self.assertEqual(env.hydrogen_production(0.0), 0.0)
        self.assertAlmostEqual(env.hydrogen_production(520.0), 10.0)
        self.assertLess(env.paper_polynomial_raw(500.0), 0.0)

    def test_observation_and_info_have_no_nan(self):
        env = self.make_env()
        obs, _ = env.reset()
        for _ in range(10):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            self.assertTrue(np.all(np.isfinite(obs)))
            self.assertTrue(np.isfinite(reward))
            self.assertTrue(all(np.isfinite(float(v)) for v in info.values() if isinstance(v, (int, float))))
            if terminated or truncated:
                break


if __name__ == "__main__":
    unittest.main()
