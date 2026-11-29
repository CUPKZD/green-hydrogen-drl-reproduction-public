"""Select expansion on July only, audit all trajectories and compare identical economics."""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from data import EVAL_BLOCKS, ROOT, load_blocks, read_json, sha, write_json
from evaluate import summarize
from experiment import BASELINES, RESULTS, jobs, tag
from plant import DispatchEnv
from baselines import Baseline


NEW = ("october","november")
HISTORICAL = ("august","september")
STRESS = ("stress_price","stress_h2","stress_pv","stress_demand")
METHODS = {"no_storage":"按需·无储能", "demand_rule":"按需·贪心储能", "price_rule":"分位数价格规则",
           "mpc":"24 h 因果 MPC", "lp_oracle":"完美预测 LP"}


def expansion(cfg, design):
    candidates = ("soft2","soft_pv_service","econ_base","econ_forecast")
    rows = []
    for variant in candidates:
        for seed in cfg["seeds"]:
            path = RESULTS/tag("PPO",variant,seed,cfg["timesteps"])/"metrics.csv"
            rows.append(pd.read_csv(path).query('block == "july"'))
    july = pd.concat(rows,ignore_index=True)
    cols = ["active_mae_kwh","tracking_rate","off_demand_kwh","battery_adjusted_cash"]
    mean = july.groupby("variant")[cols].mean()
    mpc = pd.read_csv(RESULTS/"traditional"/"metrics_july.csv").query('algorithm == "mpc"').iloc[0]
    # Include a control arm for each comparison. Selection uses no October/November results.
    selected = []
    if min(mean.loc["soft2","tracking_rate"],mean.loc["soft_pv_service","tracking_rate"]) < .9:
        selected += ["soft2","soft_pv_service"]
    if min(mean.loc["econ_base","battery_adjusted_cash"],mean.loc["econ_forecast","battery_adjusted_cash"]) < mpc.battery_adjusted_cash:
        selected += ["econ_base","econ_forecast"]
    if not selected:
        raise RuntimeError("July nominated no expansion")
    write_json(RESULTS/"expansion.json",{"variants":selected,"selection":"July only",
               "rule":"Extend both soft arms if either service rate <90%; extend both economic PPO arms if either below MPC battery value",
               "steps":design["extended_steps"],"mpc_july_battery_value_krw":float(mpc.battery_adjusted_cash),
               "july_means":mean.to_dict(orient="index")})
    mean.to_csv(RESULTS/"july_expansion_evidence.csv")
    print(mean.round(2).to_string())
    print("Expansion:",selected)


def history():
    path = ROOT.parent/"R4"/"results"/"metrics.csv"
    runs = pd.read_csv(path).query('variant in ["R3","R4.5","budget_tracking_x4"] and block in ["august","september"]')
    columns = ["active_mae_kwh","tracking_rate","off_demand_kwh","common","comparable_profit_krw","grid_buy_kwh"]
    return runs.groupby(["variant","algorithm"])[columns].mean().reset_index()


def convergence(log):
    ma = log.r.rolling(10).mean().dropna()
    if ma.empty or ma.iloc[-1] <= ma.iloc[0]:
        return None
    threshold = ma.iloc[0]+.95*(ma.iloc[-1]-ma.iloc[0])
    return int(ma[ma>=threshold].index[0]+1)


def audit_and_collect(cfg, design, blocks):
    import torch
    from stable_baselines3 import PPO,SAC,A2C

    torch.set_num_threads(1)
    classes = {"PPO":PPO,"SAC":SAC,"A2C":A2C}
    all_metrics, checks, training, curves = [], [], [], []
    groups = [*jobs(cfg,design,"pilot"),*jobs(cfg,design,"main"),*jobs(cfg,design,"extended")]
    identity = sha(RESULTS/"protocol.json")
    for algo,variant,seed,steps in groups:
        folder = RESULTS/tag(algo,variant,seed,steps)
        record = read_json(folder/"training.json")
        assert record["protocol_sha256"] == identity
        assert (algo,variant,seed,steps) == tuple(record[x] for x in ("algorithm","variant","seed","steps"))
        assert record["hyperparameters"] == cfg["algorithms"][algo]
        options = design["variants"][variant]
        assert record["options"] == options
        frame = pd.read_csv(folder/"dispatch.csv.gz")
        metrics = pd.read_csv(folder/"metrics.csv")
        expected = {"july"} if steps == design["pilot_steps"] else set(EVAL_BLOCKS)
        assert set(frame.block) == set(metrics.block) == expected and len(metrics)==len(expected)
        assert frame.SOC.between(cfg["soc_min"],cfg["soc_max"]).all()
        assert ((frame.P_surplus>=0)&(frame.P_deficit>=0)&(frame.P_surplus*frame.P_deficit==0)).all()
        np.testing.assert_allclose(frame.P_pv+frame.P_ess+frame.P_grid,frame.P_total,atol=1e-8,rtol=0)
        np.testing.assert_allclose(frame.H_prod,frame.P_total/design["specific_energy_kwh_kg"],atol=1e-9,rtol=0)
        np.testing.assert_allclose(frame.SOC-frame.SOC_before,
            (-frame.P_ess.clip(upper=0)*cfg["eta_charge"]-frame.P_ess.clip(lower=0)/cfg["eta_discharge"])/cfg["ess_capacity_kwh"],
            atol=1e-10,rtol=0)
        if options.get("hard"):
            np.testing.assert_array_equal(frame.P_total,frame.P_h2)
        for block, part in frame.groupby("block"):
            assert len(part)==cfg["episode_hours"] and part.hour.tolist()==list(range(len(part)))
            assert part.timestamp.tolist()==blocks[block].timestamp.tolist()
            measured = summarize(part,cfg,design)
            values = metrics[metrics.block.eq(block)][list(measured)].to_numpy(dtype=float)[0]
            np.testing.assert_allclose(list(measured.values()),values,atol=1e-6,rtol=1e-9,equal_nan=True)
        log = pd.read_csv(folder/"episodes.monitor.csv",skiprows=1)
        assert len(log)==steps//cfg["episode_hours"] and log.l.eq(cfg["episode_hours"]).all()
        name = "july" if steps==design["pilot_steps"] else "october"
        model = classes[algo].load(folder/"model.zip",device="cpu")
        env = DispatchEnv(blocks[name],cfg,design,options,blocks["train"])
        obs,_ = env.reset(seed=seed)
        for saved in frame[frame.block.eq(name)].head(24).itertuples():
            action,_ = model.predict(obs,deterministic=True)
            obs,reward,_,_,row = env.step(action)
            np.testing.assert_allclose([row["P_total"],row["P_ess"],row["SOC"],reward],
                                       [saved.P_total,saved.P_ess,saved.SOC,saved.reward],atol=1e-7,rtol=0)
        env.close()
        all_metrics.append(metrics)
        checks.append({"case":tag(algo,variant,seed,steps),"hours":len(frame),"replay_hours":24,
                       "max_balance_kwh":frame.balance_kwh.abs().max(),"max_soc":frame.soc_flow_residual.abs().max()})
        training.append({**{k:v for k,v in record.items() if k not in ("hyperparameters","options")},
                         "episode_95pct_increase":convergence(log)})
        curves.append(pd.DataFrame({"algorithm":algo,"variant":variant,"seed":seed,"steps":steps,
                                   "episode":log.index+1,"episode_reward":log.r,"moving10":log.r.rolling(10).mean()}))
    conventional = [pd.read_csv(RESULTS/"traditional"/f"metrics_{b}.csv") for b in EVAL_BLOCKS]
    traditional = pd.concat(conventional,ignore_index=True)
    models = pd.concat(all_metrics,ignore_index=True)
    data = pd.concat([models,traditional],ignore_index=True)
    oracle = traditional[traditional.algorithm.eq("lp_oracle")].set_index("block")
    data["gap_to_oracle_krw"] = (data.block.map(oracle.profit_adjusted_krw)-data.profit_adjusted_krw).where(data.hard_feasible)
    if data.gap_to_oracle_krw.min() < -1e-5:
        raise ValueError("A feasible schedule exceeded the perfect-forecast LP bound")
    return data,pd.DataFrame(training),pd.concat(curves,ignore_index=True),pd.DataFrame(checks)


def summaries(data, cfg, design):
    regions = {"validation":("july",),"history":HISTORICAL,"new":NEW,**{b:(b,) for b in STRESS}}
    all_rows = []
    for region, blocks in regions.items():
        selected = data[data.block.isin(blocks)].copy()
        by_seed = selected.groupby(["algorithm","variant","steps","seed"],as_index=False).mean(numeric_only=True)
        grouped = by_seed.drop(columns="seed").groupby(["algorithm","variant","steps"])
        means = grouped.mean(numeric_only=True).reset_index()
        sd = grouped[["profit_adjusted_krw","battery_adjusted_cash","active_mae_kwh","tracking_rate","off_demand_kwh",
                      "common_reward"]].std().add_suffix("_sd").reset_index()
        all_rows.append(means.merge(sd,on=["algorithm","variant","steps"]).assign(region=region))
    return pd.concat(all_rows,ignore_index=True)


def timing(cfg,design,blocks):
    """Serial timing with loaded networks, same October 720h conditions."""
    import torch
    from stable_baselines3 import PPO,SAC,A2C

    torch.set_num_threads(1)
    rows = []
    variants = [(a,"econ_forecast",s) for a in ("PPO","SAC","A2C") for s in cfg["seeds"]]
    variants += [(a,"hard",-1) for a in BASELINES]
    for algo,variant,seed in variants:
        is_baseline = seed == -1
        options = {"hard":True,"economic":True,"features":"forecast"} if is_baseline else design["variants"][variant]
        env = DispatchEnv(blocks["october"],cfg,design,options,blocks["train"])
        obs,_ = env.reset()
        plan_time = 0.0
        if is_baseline:
            start = time.perf_counter()
            policy = Baseline(algo,blocks["train"],env)
            plan_time = time.perf_counter()-start if algo=="lp_oracle" else 0.0
        else:
            model = {"PPO":PPO,"SAC":SAC,"A2C":A2C}[algo].load(
                RESULTS/tag(algo,variant,seed,cfg["timesteps"])/"model.zip",device="cpu")
            model.predict(obs,deterministic=True)
        elapsed = []
        for _ in range(env.horizon):
            start = time.perf_counter_ns()
            action = policy.predict(env) if is_baseline else model.predict(obs,deterministic=True)[0]
            elapsed.append((time.perf_counter_ns()-start)/1000)
            obs,_,_,_,_ = env.step(action)
        rows.append(dict(algorithm=algo,variant=variant,seed=seed,p50_us=float(np.median(elapsed)),
                         p95_us=float(np.quantile(elapsed,.95)),plan_seconds=plan_time))
        env.close()
    return pd.DataFrame(rows)


def forecast_scores(cfg,design,blocks):
    rows = []
    for name in ("july",*HISTORICAL,*NEW,*STRESS):
        block = blocks[name]
        effective = {**design,"declared_schedule":np.roll(cfg["demand_profile_kwh"],3)} if name=="stress_demand" else design
        env = DispatchEnv(block,cfg,effective,{"features":"forecast","hard":True},blocks["train"])
        for t in range(len(block)):
            estimates = env.forecasts.window(env.data,t,env.clock[t])
            for h in (1,6,12,23):
                if h<len(estimates):
                    actual = env.data[t+h]
                    rows.append((name,h,abs(estimates[h,0]-actual[0]),abs(estimates[h,2]-actual[2])))
    return pd.DataFrame(rows,columns=["block","lead_hour","pv_ae_kwh","buy_ae_krw_kwh"]).groupby(["block","lead_hour"]).mean().reset_index()


def paired_changes(data, cfg, design):
    steps = cfg["timesteps"]
    ext = design["extended_steps"]
    comparisons = [
        ("soft1","soft2"),("soft2","soft_pv_service"),("soft1","hard_legacy"),
        ("hard_legacy","econ_base"),("econ_base","econ_mask_prices"),("econ_base","econ_time"),
        ("econ_time","econ_schedule"),("econ_schedule","econ_pv"),("econ_pv","econ_forecast"),
    ]
    pairs = [(before,steps,after,steps) for before,after in comparisons]
    pairs += [(variant,steps,variant,ext) for variant in read_json(RESULTS/"expansion.json")["variants"]]
    cols = ["active_mae_kwh","active_rmse_kwh","tracking_rate","off_demand_kwh","shortfall_kg","excess_kg",
            "battery_adjusted_cash","profit_adjusted_krw","common_reward","soc_end","grid_buy_kwh"]
    records = []
    for a,n,b,m in pairs:
        left = data[(data.algorithm=="PPO") & data.variant.eq(a) & data.steps.eq(n)].set_index(["seed","block"])[cols]
        right = data[(data.algorithm=="PPO") & data.variant.eq(b) & data.steps.eq(m)].set_index(["seed","block"])[cols]
        assert not left.empty and set(left.index)==set(right.index)
        records.append((right-left).reset_index().assign(before=a,before_steps=n,after=b,after_steps=m))
    return pd.concat(records,ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-expansion",action="store_true")
    args = parser.parse_args()
    cfg,design,blocks = load_blocks()
    if args.select_expansion:
        expansion(cfg,design)
        return
    data,train,curves,audit = audit_and_collect(cfg,design,blocks)
    records = {"metrics":data,"training":train,"learning_curves":curves,"audit_by_run":audit,
               "summary":summaries(data,cfg,design),"history_r3_r4":history(),
               "serial_inference":timing(cfg,design,blocks),"forecast_errors":forecast_scores(cfg,design,blocks),
               "paired_changes":paired_changes(data,cfg,design)}
    for name, frame in records.items():
        frame.to_csv(RESULTS/f"{name}.csv",index=False)
    write_json(RESULTS/"verification.json",{"rl_runs":len(train),"traditional_runs":len(BASELINES)*len(EVAL_BLOCKS),
               "audited_rl_hours":int(audit.hours.sum()),"checkpoint_replay_hours":int(audit.replay_hours.sum()),
               "max_balance_kwh":audit.max_balance_kwh.max(),"max_soc_residual":audit.max_soc.max(),
               "hard_feasible_evaluations":int(data.hard_feasible.sum())})


if __name__=="__main__":
    main()
