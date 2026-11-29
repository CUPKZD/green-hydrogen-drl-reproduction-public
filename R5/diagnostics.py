"""Reward scans and fixed-action counterfactuals, carried out before RL training."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import ROOT, load_blocks, write_json
from evaluate import rollout
from plant import dispatch, terms


def diagnostics():
    cfg, design, blocks = load_blocks()
    out = ROOT/"results"
    out.mkdir(exist_ok=True)
    train = blocks["train"]
    low, high = train.buy_price_krw_kwh.quantile([.1,.9])
    hp = train.h2_price_krw_kg.median()
    cases = {"零需求·光伏富余": (500,0,low), "零需求·无光伏": (0,0,low),
             "低需求·光伏富余": (500,250,low), "低需求·光伏不足": (100,250,high),
             "高需求·高电价": (150,750,high), "高需求·低电价": (150,750,low)}
    rows = []
    for name,(pv,demand,buy) in cases.items():
        for load in np.linspace(0,cfg["plant_max_kwh"],151):
            row = dispatch(pv,demand,buy,buy+35,hp,load,0,.5,cfg,design)
            profit, hydrogen, renewable, error = terms(row,cfg)
            service_pv = min(pv,load,demand)/cfg["plant_max_kwh"]
            rows.append(dict(scenario=name, load_kwh=load,demand_kwh=demand,pv_kwh=pv,buy_price=buy,profit=profit,
                             hydrogen=hydrogen,renewable=renewable,demand_penalty=-error,
                             soft1=profit+hydrogen+renewable-error,soft2=profit+hydrogen+renewable-2*error,
                             soft_pv_service=profit+hydrogen+service_pv-2*error))
    pd.DataFrame(rows).to_csv(out/"action_reward_scan.csv",index=False)

    rows = []
    for name,(pv,demand,buy) in cases.items():
        for fraction in np.linspace(0,1,41):
            row = dispatch(pv,demand,buy,buy+35,hp,demand,fraction,.5,cfg,design)
            rows.append(dict(scenario=name, fraction=fraction, ess_kwh=row["P_ess"],
                             economic_scaled=row["battery_adjusted_cash"]/design["profit_scale_krw"],
                             battery_cash_krw=row["battery_cash"], inventory_krw=row["inventory_value_change"]))
    pd.DataFrame(rows).to_csv(out/"battery_reward_scan.csv",index=False)

    rows = []
    traces = []
    for variant in ("soft1","soft2","soft_pv_service","hard_legacy","econ_base"):
        options = design["variants"][variant]
        for action in ("stop","demand","rated"):
            if options.get("hard") and action != "demand":
                continue
            def fixed(env):
                if options.get("hard"):
                    return np.array([1.0])
                demand = env.data[env.hour,1]
                load = {"stop":0,"demand":demand,"rated":cfg["plant_max_kwh"]}[action]
                return np.array([2*load/cfg["plant_max_kwh"]-1,1.0])
            for block in ("train","july"):
                frame, row = rollout(blocks[block],cfg,design,options,train,block,fixed=fixed)
                traces.append(frame.assign(variant=variant, fixed_action=action))
                rows.append(dict(variant=variant, action=action, block=block, **row))
    pd.DataFrame(rows).to_csv(out/"fixed_action_replays.csv",index=False)
    pd.concat(traces,ignore_index=True).to_csv(out/"fixed_action_dispatch.csv.gz",index=False)
    write_json(out/"preflight.json",{"scanned_scenarios":len(cases),"source":"June price quantiles/median",
              "fixed_replays":len(rows),"SOC_assumption":.5,"ESS_fraction_for_load_scan":0})


if __name__=="__main__":
    diagnostics()
