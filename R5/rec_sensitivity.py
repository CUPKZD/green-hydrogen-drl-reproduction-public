"""Exploratory October control of the export premium, using only frozen policies."""
from __future__ import annotations

import pandas as pd

from data import DATA, load_blocks, sha, write_json
from evaluate import rollout
from experiment import BASELINES, RESULTS, tag


def main():
    import torch
    from stable_baselines3 import PPO,SAC,A2C

    torch.set_num_threads(1)
    cfg, design, blocks = load_blocks()
    folder = RESULTS/"rec_sensitivity"
    folder.mkdir(exist_ok=True)
    data = blocks["october"].assign(sell_price_krw_kwh=blocks["october"].buy_price_krw_kwh)
    train = blocks["train"].assign(sell_price_krw_kwh=blocks["train"].buy_price_krw_kwh)
    source = folder/"october_REC0.csv"
    data.to_csv(source,index=False)
    write_json(folder/"protocol.json",{"origin":sha(DATA/"october.csv"),"stress_input":sha(source),
               "rec_krw_kwh":0,"first_day_forecast_rec_krw_kwh":0,"retraining":False,
               "role":"exploratory after diagnosing the small June–November battery margins"})
    records = []
    items = [(name,-1) for name in BASELINES]
    items += [(name,seed) for name in ("PPO","SAC","A2C") for seed in cfg["seeds"]]
    for name,seed in items:
        if seed == -1:
            info = {"baseline":name}
            options = {"hard":True,"economic":True}
        else:
            folder_name = tag(name,"econ_forecast",seed,cfg["timesteps"])
            model = {"PPO":PPO,"SAC":SAC,"A2C":A2C}[name].load(RESULTS/folder_name/"model.zip",device="cpu")
            info = {"model":model}
            options = design["variants"]["econ_forecast"]
        frame,row = rollout(data,cfg,design,options,train,"stress_rec",**info)
        frame.to_csv(folder/f"{name}_{seed}.csv.gz",index=False)
        records.append({"algorithm":name,"seed":seed,**row})
    results = pd.DataFrame(records)
    oracle = results.loc[results.algorithm.eq("lp_oracle"),"profit_adjusted_krw"].iloc[0]
    if results.profit_adjusted_krw.max() > oracle+1e-5:
        raise ValueError("An REC stress run exceeded oracle")
    results.to_csv(folder/"metrics.csv",index=False)


if __name__=="__main__":
    main()
