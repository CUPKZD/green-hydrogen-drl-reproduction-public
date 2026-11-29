import unittest

import numpy as np
import pandas as pd
from stable_baselines3.common.env_checker import check_env

from controlled_env import ControlledEnv, DispatchEnv
from run import protocol


class ControlledEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.cfg, self.design = protocol()
        self.cfg["episode_hours"] = 3
        self.data = pd.DataFrame({"pv_kw": [450, 0, 100], "h2_demand_kw": [300, 250, 100],
                                  "buy_price_krw_kwh": [130]*3, "sell_price_krw_kwh": [165]*3,
                                  "h2_price_krw_kg": [4000, 16000, 16000]})

    def make(self, *changes):
        env = ControlledEnv(self.data, self.cfg, changes, self.design["specific_energy_kwh_kg"])
        env.reset(seed=42)
        return env

    def test_empty_intervention_matches_r3(self):
        control = self.make()
        old = DispatchEnv(self.data, self.cfg, "III")
        old.reset(seed=42)
        for action in ([-1, -1], [0, 1], [-0.1, 0.55]):
            obs, reward, term, trunc, row = control.step(action)
            old_obs, old_reward, old_term, old_trunc, old_row = old.step(action)
            np.testing.assert_array_equal(obs, old_obs)
            self.assertAlmostEqual(reward, old_reward)
            self.assertEqual((term, trunc), (old_term, old_trunc))
            for field in ("H_prod", "R1", "R2", "P_ess", "P_grid", "SOC"):
                self.assertAlmostEqual(row[field], old_row[field])

    def test_hydrogen_changes_only_model_derived_fields(self):
        old = self.make()
        revised = self.make("hydrogen")
        action = [1 / 3, -1]
        first = old.step(action)[4]
        step = revised.step(action)
        row = step[4]
        for field in ("P_total", "P_grid", "P_ess", "SOC", "training_renewable", "training_tracking", "price_gate"):
            self.assertAlmostEqual(first[field], row[field])
        self.assertAlmostEqual(row["H_prod"], 500 / 52)
        self.assertAlmostEqual(row["H_prod"], step[0][6] * revised.scales[6], places=5)
        self.assertAlmostEqual(revised.reset()[0][6], 0)

    def test_tracking_rewards_precise_load_and_pv_rewards_actual_use(self):
        stop = self.make("tracking", "renewable").step([-1, -1])[4]
        matching = self.make("tracking", "renewable").step([2 * 300 / 750 - 1, 1])[4]
        self.assertAlmostEqual(stop["training_tracking"], -300 / 750)
        self.assertEqual(stop["training_renewable"], 0.0)
        self.assertAlmostEqual(matching["training_tracking"], 0.0)
        self.assertAlmostEqual(matching["training_renewable"], 300 / 750)

    def test_cash_and_gate_each_modify_one_term(self):
        action = [2 * 100 / 750 - 1, -1]
        base = self.make().step(action)[4]
        cash = self.make("cash").step(action)[4]
        gate = self.make("gate").step(action)[4]
        self.assertAlmostEqual(base["R1"]-cash["R1"], 350 * 130)
        self.assertAlmostEqual(base["R2"], cash["R2"])
        self.assertEqual(gate["R2"], 0.0)
        self.assertAlmostEqual(gate["R1"], base["R1"])

    def test_soc_tracks_throughput_and_interface(self):
        env = self.make(*self.design["variants"]["R4.5"])
        stop = env.step([-1, -1])[4]
        self.assertEqual(stop["SOC"], 0.5)
        self.assertEqual(stop["soc_flow_residual"], 0.0)
        env.reset()
        charge = env.step([-1, 1])[4]
        self.assertAlmostEqual(charge["SOC"], 0.8)
        self.assertAlmostEqual(charge["balance_kwh"], 0.0)
        check_env(env, warn=False)


if __name__ == "__main__":
    unittest.main()
