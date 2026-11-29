import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from stable_baselines3.common.env_checker import check_env

from env import DispatchEnv, OBSERVATIONS, hydrogen, reward_terms


class PaperEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
        self.cfg["episode_hours"] = 2
        self.data = pd.DataFrame({"pv_kw": [80, 110], "h2_demand_kw": [300, 450],
                                  "buy_price_krw_kwh": [120, 130], "sell_price_krw_kwh": [155, 165],
                                  "h2_price_krw_kg": [16000, 17000]})

    def test_printed_polynomial_is_signed_and_nonzero_at_zero(self):
        np.testing.assert_allclose(hydrogen(np.array([0, 100, 150, 500, 1000])),
                                   [0.101, 1.601, -0.25525, -114.399, -1253.899])

    def test_observation_order_lag_and_signed_hydrogen(self):
        env = DispatchEnv(self.data, self.cfg, "III")
        obs, _ = env.reset()
        self.assertEqual(OBSERVATIONS, ("P_pv", "P_ess", "P_grid", "P_total", "P_h2", "SOC", "H_prod",
                                       "Phi_Ebuy", "Phi_Esell", "Phi_Hsell"))
        np.testing.assert_allclose(obs * env.scales, [80, 0, 0, 0, 300, 0.5, 0.101, 120, 155, 16000])
        obs, reward, terminated, truncated, row = env.step([1 / 3, -1])
        np.testing.assert_allclose(obs * env.scales, [110, 0, 420, 500, 450, 0.2, -114.399, 130, 165, 17000])
        self.assertAlmostEqual(row["balance_kwh"], 0.0)
        self.assertAlmostEqual(row["soc_flow_residual"], -0.3)
        self.assertFalse(terminated or truncated)
        self.assertEqual(reward, row["common_reward"])
        self.assertTrue(env.step([-1, -1])[3])

    def test_export_signed_term_and_tracking_band(self):
        env = DispatchEnv(self.data, self.cfg, "Base")
        env.reset()
        _, reward, _, _, row = env.step([-1, -1])
        self.assertEqual(row["P_grid"], -80)
        self.assertAlmostEqual(row["R1"], 80 * 155 + 0.101 * 16000 + 80 * 120)
        self.assertAlmostEqual(reward, row["R1"] / self.cfg["reward_scales"][0])
        self.assertAlmostEqual(row["SOC"], 0.5 + 80 * 0.95 / 1000)
        raw, gate, inside = reward_terms(200, 0, 200, 0, 440, 400, 120, 155, 155, hydrogen(440))
        self.assertEqual(raw[1:], (0, 0, 40))
        self.assertFalse(gate)
        self.assertTrue(inside)

    def test_sb3_api(self):
        check_env(DispatchEnv(self.data, self.cfg, "III"), warn=False)


if __name__ == "__main__":
    unittest.main()
