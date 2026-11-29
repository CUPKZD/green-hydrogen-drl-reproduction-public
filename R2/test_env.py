"""Analytical cases, randomized balance, and SB3 interface."""
import json
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env

from env import DispatchEnv

CONFIG = Path(__file__).resolve().parent / "configs/experiment.json"


class PhysicalTests(unittest.TestCase):
    def env(self, pv=0, **overrides):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config["device"].update(overrides)
        rows = np.tile([pv, 500, 130, 160, 8000], (24, 1))
        env = DispatchEnv([rows], config)
        env.reset(seed=42)
        return env

    def test_night_discharge(self):
        _, _, _, _, m = self.env().step([0, 1])
        self.assertAlmostEqual(m["discharge_kw"], 285)
        self.assertAlmostEqual(m["grid_import_kw"], 215)
        self.assertAlmostEqual(m["soc"], .2)

    def test_noon_charge(self):
        _, _, _, _, m = self.env(900).step([-.2, -1])
        self.assertAlmostEqual(m["charge_kw"], 300 / .95)
        self.assertAlmostEqual(m["grid_export_kw"], 500 - 300 / .95)
        self.assertAlmostEqual(m["soc"], .8)

    def test_battery_empty_and_grid_limited(self):
        _, _, _, _, m = self.env(soc_initial=.2, grid_import_kw=200).step([0, 1])
        self.assertAlmostEqual(m["discharge_kw"], 0)
        self.assertAlmostEqual(m["actual_kw"], 200)
        self.assertAlmostEqual(m["soc"], .2)

    def test_random_balance_and_terminal(self):
        env = self.env(800, grid_export_kw=250)
        rng = np.random.default_rng(123)
        for hour in range(24):
            obs, reward, terminal, truncated, m = env.step(rng.uniform(-1, 1, 2))
            lhs = m["pv_kw"] + m["discharge_kw"] + m["grid_import_kw"]
            rhs = m["actual_kw"] + m["charge_kw"] + m["grid_export_kw"] + m["curtail_kw"]
            self.assertAlmostEqual(lhs, rhs)
            self.assertTrue(.2 - 1e-9 <= m["soc"] <= .8 + 1e-9)
            self.assertGreaterEqual(min(m["actual_kw"], m["grid_export_kw"], m["grid_import_kw"]), -1e-9)
            self.assertEqual(terminal, hour == 23)
            self.assertFalse(truncated)
        self.assertEqual(obs[-1], 0)
        with self.assertRaises(RuntimeError):
            env.step([0, 0])

    def test_sb3_contract(self):
        check_env(self.env())
