import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from stable_baselines3.common.env_checker import check_env

from baselines import Baseline, solve_lp
from data import ROOT, load_blocks
from plant import DispatchEnv, dispatch


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.design, cls.blocks = load_blocks()

    def env(self, variant, frame=None):
        return DispatchEnv(self.blocks["train"] if frame is None else frame, self.cfg, self.design, variant, self.blocks["train"])

    def test_r45_equivalence(self):
        spec = importlib.util.spec_from_file_location("historical_r4", ROOT.parent/"R4"/"controlled_env.py")
        old_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old_module)
        options = ["hydrogen", "tracking", "renewable", "cash", "gate", "soc"]
        keys = ["P_total","P_ess","P_grid","SOC","H_prod","P_deficit","P_surplus","reward","common_reward","R1"]
        for block in ("train","july","august","september"):
            data = self.blocks[block]
            rng = np.random.default_rng(42)
            archived_path = ROOT.parent/"R4"/"results"/"R4.5_PPO_42"/"dispatch.csv.gz"
            recorded = pd.read_csv(archived_path).query("block == @block")
            history = 2*recorded[["load_fraction","ess_fraction"]].to_numpy()-1
            cases = [rng.uniform(-1,1,(len(data),2)).astype(np.float32), history,
                     np.tile([1.,1.],(len(data),1)), np.tile([-1.,1.],(len(data),1))]
            for actions in cases:
                old = old_module.ControlledEnv(data,self.cfg,options,self.design["specific_energy_kwh_kg"],1)
                new = self.env({},data)
                np.testing.assert_array_equal(old.reset()[0],new.reset()[0])
                for i, action in enumerate(actions):
                    a, b = old.step(action), new.step(action)
                    self.assertEqual(a[2:4],b[2:4])
                    self.assertAlmostEqual(a[1],b[1],places=11)
                    np.testing.assert_allclose(a[0],b[0],atol=2e-7,rtol=0)
                    values = dict(b[4],R1=b[4]["comparable_profit_krw"])
                    np.testing.assert_allclose([a[4][k] for k in keys],[values[k] for k in keys],atol=1e-8,rtol=1e-11)
                    if actions is history:
                        np.testing.assert_allclose([recorded.iloc[i][k] for k in keys[:-1]],
                                                   [values[k] for k in keys[:-1]],atol=1e-8,rtol=1e-11)

    def test_nonnegative_hydrogen_and_soc(self):
        for pv, load, battery, soc in [(500,0,0,.5),(500,0,1,.5),(0,750,1,.5),(0,750,1,.2),(250,250,1,.5)]:
            row = dispatch(pv,250,120,155,16000,load,battery,soc,self.cfg,self.design)
            self.assertAlmostEqual(row["balance_kwh"],0)
            self.assertAlmostEqual(row["soc_flow_residual"],0)
            self.assertGreaterEqual(row["H_prod"],0)
            self.assertGreaterEqual(row["SOC"],.2)
            self.assertLessEqual(row["SOC"],.8)
            self.assertEqual(row["P_surplus"]*row["P_deficit"],0)
        self.assertEqual(dispatch(500,0,120,155,16000,0,0,.5,self.cfg,self.design)["SOC"],.5)

    def test_reward_direction(self):
        data = self.blocks["train"].iloc[:1]
        old, new = self.env({"tracking_weight":1},data), self.env({"tracking_weight":2,"pv_service_only":True},data)
        # No demand, PV covers the entire small load. The old unit PV/penalty slopes cancel.
        data = data.copy()
        data["pv_kw"] = 600
        old, new = self.env({"tracking_weight":1},data), self.env({"tracking_weight":2,"pv_service_only":True},data)
        for env in (old,new):
            env.reset()
        a,b = old.step([-0.6,-1])[4],new.step([-0.6,-1])[4]
        self.assertAlmostEqual(a["training_renewable"]+a["training_tracking"],0)
        self.assertEqual(b["training_renewable"],0)
        self.assertLess(b["reward"],a["reward"])

    def test_future_is_not_read(self):
        cfg, data = self.cfg, self.blocks["october"]
        original = self.env({"hard":True,"features":"forecast"},data)
        altered = self.env({"hard":True,"features":"forecast"},data.assign(pv_kw=np.where(np.arange(len(data)) > 35,0,data.pv_kw)))
        original.reset()
        altered.reset()
        for _ in range(35):
            original.step([0.0])
            altered.step([0.0])
        np.testing.assert_array_equal(original.forecast(),altered.forecast())
        np.testing.assert_array_equal(original.observe(),altered.observe())
        self.assertEqual(original.observation_space.shape,(105,))
        check_env(original,warn=False)

    def test_lp_equivalence_and_upper_bound(self):
        frame = self.blocks["october"].iloc[:72]
        for case in ("lp_oracle","demand_rule","no_storage"):
            env = self.env({"hard":True},frame)
            env.reset()
            policy = Baseline(case,self.blocks["train"],env)
            rows = [env.step(policy.predict(env))[4] for _ in range(len(frame))]
            score = sum(r["battery_adjusted_cash"] for r in rows)
            if case == "lp_oracle":
                np.testing.assert_allclose(policy.plan,[r["P_ess"] for r in rows],atol=1e-7)
                np.testing.assert_allclose(policy.soc,[r["SOC"] for r in rows],atol=1e-9)
                self.assertAlmostEqual(score,policy.value - self.cfg["ess_capacity_kwh"]*self.cfg["soc_initial"]*self.design["terminal_value_krw_per_stored_kwh"],places=6)
                oracle = score
            else:
                self.assertGreaterEqual(oracle+1e-6,score)


if __name__=="__main__":
    unittest.main()
