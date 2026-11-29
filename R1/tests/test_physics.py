"""用独立手算/守恒关系校验物理实现，避免只测试代码复述。"""
import unittest
from dataclasses import replace

import numpy as np
from stable_baselines3.common.env_checker import check_env

from green_h2 import GreenHydrogenEnv, GreenHydrogenEnvConfig, OperationalData, load_csv_data


def scenario(pv, demand=500, cfg=None, horizon=1):
    data = OperationalData(*(np.full(horizon, x, dtype=float) for x in (pv, demand, 100, 135, 8000)))
    env = GreenHydrogenEnv(data, cfg)
    env.reset()
    return env


class PhysicsTests(unittest.TestCase):
    def test_gymnasium_sb3_contract(self):
        check_env(scenario(900, horizon=10), warn=True)

    def test_night_discharge_hand_calculation(self):
        env = scenario(0)
        _, _, terminal, truncated, i = env.step([0, 1])
        # (50%-20%)*1000kWh*0.95 = 285kWh；剩余215kWh从电网购入。
        self.assertAlmostEqual(i["ess_discharge_kw"], 285)
        self.assertAlmostEqual(i["grid_import_kw"], 215)
        self.assertAlmostEqual(i["soc"], .2)
        self.assertAlmostEqual(i["H_prod"], 500/52)
        self.assertAlmostEqual(i["profit_krw"], 500/52*8000-215*100)
        self.assertFalse(terminal)
        self.assertTrue(truncated)

    def test_midday_charge_and_export_hand_calculation(self):
        env = scenario(1000)
        i = env.step([0, -1])[-1]
        self.assertAlmostEqual(i["ess_charge_kw"], 300/.95)
        self.assertAlmostEqual(i["grid_export_kw"], 500-300/.95)
        self.assertAlmostEqual(i["soc"], .8)

    def test_lower_soc_limit_forces_grid(self):
        env = scenario(0, cfg=replace(GreenHydrogenEnvConfig(), soc_initial=.2))
        i = env.step([0, 1])[-1]
        self.assertAlmostEqual(i["ess_discharge_kw"], 0)
        self.assertAlmostEqual(i["grid_import_kw"], 500)

    def test_restricted_grid_unserved_target(self):
        env = scenario(0, cfg=replace(GreenHydrogenEnvConfig(), grid_import_max_kw=100, soc_initial=.2))
        i = env.step([1, 1])[-1]
        self.assertAlmostEqual(i["P_total"], 100)
        self.assertAlmostEqual(i["unserved_energy_kw"], 900)
        self.assertAlmostEqual(i["balance_residual_kw"], 0)

    def test_curtailment_and_hour_conversion(self):
        cfg = replace(GreenHydrogenEnvConfig(), dt_hours=.5, grid_export_max_kw=100, soc_initial=.8)
        env = scenario(1500, cfg=cfg)
        i = env.step([0, -1])[-1]
        self.assertAlmostEqual(i["curtailment_kw"], 900)
        self.assertAlmostEqual(i["H_prod"], 250/52)
        self.assertAlmostEqual(i["balance_residual_kw"], 0)

    def test_price_is_observable_and_pv_not_saturated(self):
        env = scenario(1500, horizon=2)
        env.data.h2_price_krw_kg[:] = [8000, 9000]
        before = env.reset()[0]
        after = env.step([0, 0])[0]
        self.assertAlmostEqual(float(before[0]), 1.5)
        self.assertNotEqual(before[9], after[9])
        self.assertTrue(env.observation_space.contains(after))

    def test_thousand_random_steps_conserve_energy(self):
        env = scenario(1000, horizon=1000)
        rng = np.random.default_rng(0)
        for _ in range(1000):
            i = env.step(rng.uniform(-2, 2, 2))[-1]
            self.assertLess(abs(i["balance_residual_kw"]), 1e-9)
            self.assertLess(abs(i["soc_residual"]), 1e-12)
            self.assertFalse(i["ess_charge_kw"] > 0 and i["ess_discharge_kw"] > 0)
            self.assertGreaterEqual(i["soc"], .2)
            self.assertLessEqual(i["soc"], .8)

    def test_reject_nan_and_step_after_end(self):
        env = scenario(0)
        with self.assertRaises(ValueError):
            env.step([float("nan"), 0])
        env.step([0, 0])
        with self.assertRaises(RuntimeError):
            env.step([0, 0])

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            GreenHydrogenEnvConfig(eta_charge=0)
        with self.assertRaises(ValueError):
            GreenHydrogenEnvConfig(soc_initial=.99)

    def test_ablation_common_components_unaffected(self):
        base = scenario(200, cfg=replace(GreenHydrogenEnvConfig(), reward_weights=(1,0,0,0)))
        full = scenario(200)
        b = base.step([0,0])
        f = full.step([0,0])
        self.assertAlmostEqual(b[1], b[-1]["r1_profit"]/4)
        for k in ("P_total", "soc", "H_prod", "profit_krw"):
            self.assertEqual(b[-1][k], f[-1][k])


if __name__ == "__main__":
    unittest.main()
