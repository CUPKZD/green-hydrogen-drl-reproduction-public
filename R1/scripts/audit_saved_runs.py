"""独立重算落盘物理、经济和奖励，并从保存模型重放动作；不使用汇总函数。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC, A2C

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from green_h2 import GreenHydrogenEnv, GreenHydrogenEnvConfig, load_csv_data


def audit(root, replay=True):
    torch.set_num_threads(1)
    config = json.loads((root/"experiment_config.json").read_text(encoding="utf-8"))
    expected = (6*len(config["seeds"])+3)*(1+len(config["test_data_seeds"]))
    paths = sorted((root/"evaluations").glob("*.csv"))
    if len(paths) != expected:
        raise AssertionError(f"Expected {expected} evaluation traces, got {len(paths)}")
    rows = []
    replay_count = 0
    for path in paths:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        algo, seed, scenario, dataset = (meta[k] for k in ("algorithm","seed","scenario","dataset"))
        f = pd.read_csv(path)
        assert len(f) == config["horizon"]
        assert np.isfinite(f.to_numpy(dtype=float)).all()
        balance = f.pv_available_kw+f.ess_discharge_kw+f.grid_import_kw-f.ess_charge_kw-f.grid_export_kw-f.curtailment_kw-f.P_total
        soc_residual = f.soc-f.soc_before-(.95*f.ess_charge_kw-f.ess_discharge_kw/.95)/1000
        profit = f.grid_export_kw*f.price_sell + f.H_prod*f.price_h2 - f.grid_import_kw*f.price_buy
        h2 = f.P_total/52
        reward = sum(w*f[col] for w,col in zip(config["scenarios"][scenario],
                     ("r1_profit","r2_hydrogen","r3_pv_utilization","r4_demand_tracking")))/4-.1*f.projection_error
        assert (f.soc >= .2-1e-9).all() and (f.soc <= .8+1e-9).all()
        assert (f.ess_charge_kw*f.ess_discharge_kw == 0).all()
        assert (f.grid_import_kw*f.grid_export_kw == 0).all()
        assert np.max(abs(balance)) < 1e-8
        assert np.max(abs(soc_residual)) < 1e-10
        assert np.max(abs(profit-f.profit_krw)) < 1e-7
        assert np.max(abs(h2-f.H_prod)) < 1e-10
        assert np.max(abs(reward-f.reward)) < 1e-10
        assert abs(meta["objective_reward"]-f.reward.sum()) < 1e-7
        assert abs(meta["profit_krw"]-f.profit_krw.sum()) < 1e-5
        if replay and algo in {"ppo","sac","a2c"}:
            folder = root/f"{algo}_{scenario}_seed{seed}"
            model = {"ppo":PPO,"sac":SAC,"a2c":A2C}[algo].load(folder/"model.zip",device="cpu")
            env_cfg = GreenHydrogenEnvConfig(reward_weights=tuple(config["scenarios"][scenario]), **config["environment"])
            env = GreenHydrogenEnv(load_csv_data(ROOT/f"data/{dataset}.csv"),env_cfg)
            obs,_ = env.reset(seed=seed)
            for idx in range(12):
                action,_ = model.predict(obs,deterministic=True)
                np.testing.assert_allclose(action,f.loc[idx,["action_electrolyzer","action_ess"]].to_numpy(float),atol=1e-6,rtol=1e-6)
                obs,reward_value,_,_,info = env.step(action)
                np.testing.assert_allclose(info["soc"],f.soc.iloc[idx],atol=1e-9)
            replay_count += 1
            env.close()
        rows.append({"file":path.name,"rows":len(f),"power_residual_kw":float(abs(balance).max()),
                     "soc_residual":float(abs(soc_residual).max()),"profit_residual_krw":float(abs(profit-f.profit_krw).max()),
                     "reward_residual":float(abs(reward-f.reward).max())})
    output = root/"analysis"
    output.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(output/"independent_audit.csv",index=False)
    result = {"passed":True,"evaluation_files":len(paths),"physical_transitions":sum(r["rows"] for r in rows),
              "saved_model_replay_traces":replay_count,"replayed_steps_per_model_trace":12,
              "note":"Audit assumes delivered 1h/1000kWh/.95/52/default penalty setup; update independent equations for new physical configs."}
    (output/"independent_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT/"results/main")
    parser.add_argument("--no-replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,not args.no_replay)
