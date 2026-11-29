"""检验数据补充假设：固定已训练策略，改变需求形状/氢价，不重新训练或调参。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment import ROOT, config, evaluate, write_json
from reporting import md_table


def main():
    cfg = config()
    torch.set_num_threads(1)
    mainroot = ROOT/"results/main"
    assert (mainroot/"experiment_complete.json").exists(), "Run formal training first"
    output = ROOT/"results/sensitivity"
    output.mkdir(parents=True,exist_ok=True)
    # Fig9/10只有局部示意，以下24点是人为构造，不是图像精确数字化。
    daytime_profile = np.array([0,0,0,0,0,0,0,100,300,500,650,750,750,750,650,500,300,100,0,0,0,0,0,0],dtype=float)
    variants = {"high_h2_price":(False,2.25),"daytime_demand":(True,1.0),"both":(True,2.25)}
    rows = []
    for variant,(daytime,price_multiplier) in variants.items():
        for seed in cfg["test_data_seeds"]:
            frame = pd.read_csv(ROOT/f"data/test_{seed}.csv")
            if daytime:
                # 只改变需求时，噪声种子固定；夜间0，白天非负，最多额定1000。
                hour = pd.to_datetime(frame.timestamp,utc=True).dt.tz_convert("Asia/Seoul").dt.hour.to_numpy()
                base = daytime_profile[hour]
                jitter = np.random.default_rng(seed+20000).normal(0,12,len(frame))
                frame["h2_demand_kw"] = np.where(base>0,np.clip(base+jitter,0,1000),0)
            frame["h2_price_krw_kg"] *= price_multiplier
            dataset = f"sensitivity_{variant}_{seed}"
            frame.to_csv(ROOT/f"data/{dataset}.csv",index=False)
            for algo in ("ppo","sac","a2c"):
                for train_seed in cfg["seeds"]:
                    folder = mainroot/f"{algo}_case3_seed{train_seed}"
                    result = evaluate(algo,train_seed,"case3",cfg,output,dataset,folder)
                    rows.append({"variant":variant,**result})
            for algo in ("no_storage","rule","max_h2"):
                result = evaluate(algo,0,"case3",cfg,output,dataset)
                rows.append({"variant":variant,**result})
    frame = pd.DataFrame(rows)
    assert len(frame)==108
    assert (frame.balance_max_abs_kw < 1e-8).all()
    assert (frame.soc_update_max_abs < 1e-10).all()
    assert (frame.soc_min>=.2-1e-9).all() and (frame.soc_max<=.8+1e-9).all()
    frame.to_csv(output/"all_metrics.csv",index=False)
    metrics = ["common_reward","profit_krw","hydrogen_kg","demand_tracking_mae_kw","demand_tracking_failure_hours"]
    per_seed = frame.groupby(["variant","algorithm","seed"],as_index=False)[metrics].mean()
    aggregate = per_seed.groupby(["variant","algorithm"])[metrics].agg(["mean","std"])
    aggregate.columns = [f"{a}_{b}" for a,b in aggregate.columns]
    aggregate = aggregate.reset_index()
    aggregate.to_csv(output/"summary.csv",index=False)
    write_json(output/"protocol.json",{"training":"No retraining; frozen formal case3 policies only",
              "variants":variants,"daytime_profile_kw":daytime_profile.tolist(),
              "source_reference":"Paper Fig9/10 daytime profile shape and Fig11 hydrogen price order of magnitude",
              "warning":"Constructed stress cases, not digitized site data or original paper validation",
              "price_note":"Multiplier 2.25 shifts assumed mean 8000 to approx18000 KRW/kg; exact series unavailable",
              "evaluation_count":len(frame),"time_steps":len(frame)*720,
              "physical_checks_passed":True,"max_power_residual_kw":float(frame.balance_max_abs_kw.max()),
              "max_soc_residual":float(frame.soc_update_max_abs.max())})
    table = aggregate[["variant","algorithm","common_reward_mean","profit_krw_mean","demand_tracking_mae_kw_mean"]]
    text = f"""# 数据假设敏感性：冻结模型的额外测试

本页不参与正式84次评估汇总，也不用于模型选择。所有模型均来自主实验Case III，没有再训练。

论文Fig9/10局部展示白天高、夜间零附近的需求，Fig11氢价在约1—2万KRW/kg量级。本次默认需求为全天约420kW、氢价约8000KRW/kg的代理，存在分布差异。图示无法唯一恢复整月数据，因此没有把临摹轮廓称为现场数据。

为揭示这种差异的影响，另构造三组：仅把氢价×2.25；仅把需求改成人工给定的白天750kW峰值/夜间0轮廓；两者同时改变。PV和电价保持同一公开来源测试月，逐日噪声规则写在protocol.json。全部属于域外压力测试，不是原文Fig9/11的精确复现。

{md_table(table)}

共有{len(frame)}次额外720小时评估。原始动作/流量/价格/奖励分量在evaluations目录，输入CSV在R1/data/sensitivity_*。如果不同变体的排名变化，说明方法结论依赖数据假设，不能据默认代理数据推断真实站点优势。
"""
    (output/"SENSITIVITY.md").write_text(text,encoding="utf-8")
    print(f"Sensitivity evaluation complete: {len(frame)} traces",flush=True)


if __name__=="__main__":
    main()
