"""从落盘证据生成表格/图/中文报告；不写入预设成功结论。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment import ROOT, write_json


def md_table(frame, digits=3):
    # 无额外 tabulate 依赖。
    def fmt(x):
        if pd.isna(x):
            return "-"
        return f"{x:,.{digits}f}" if isinstance(x, (float, np.floating)) else str(x)
    return "| " + " | ".join(map(str, frame.columns)) + " |\n| " + " | ".join(["---"]*len(frame.columns)) + " |\n" + "\n".join(
        "| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))


def dispatch(path, output):
    frame = pd.read_csv(path).head(72)
    fig, axes = plt.subplots(4,1,figsize=(11,10),sharex=True)
    x = frame.step
    for column, label in (("pv_available_kw", "PV"), ("P_total", "Electrolyzer"),
                          ("grid_import_kw", "Grid import"), ("grid_export_kw", "Grid export")):
        axes[0].plot(x, frame[column], label=label)
    axes[0].set_ylabel("Power (kW)")
    axes[0].legend(ncol=4, fontsize=8)
    axes[1].plot(x, frame.ess_discharge_kw, label="Discharge")
    axes[1].plot(x, -frame.ess_charge_kw, label="Charge")
    axes[1].set_ylabel("ESS power (kW)")
    axes[1].legend()
    axes[2].plot(x, frame.soc)
    for bound in (.2,.8):
        axes[2].axhline(bound,color="tab:red",linestyle="--",linewidth=.8)
    axes[2].set(ylim=(.15,.85),ylabel="SOC")
    axes[3].plot(x, frame.h2_demand_kw,label="Demand equivalent")
    axes[3].plot(x, frame.P_total,label="Actual input")
    axes[3].set(xlabel="Hour in evaluation block",ylabel="Power (kW)")
    axes[3].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle(path.stem)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def report(root):
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root/"evaluations").glob("*.json"))]
    if not records:
        raise RuntimeError("No evaluations; train before generating reports")
    frame = pd.DataFrame(records)
    frame.to_csv(out/"evaluation_all.csv",index=False)
    numeric = [c for c in frame.select_dtypes("number").columns if c != "seed"]
    # 先对每个训练种子的独立测试月份求平均，再跨训练种子统计；不把同模型不同月份当独立训练。
    per_seed = frame.groupby(["algorithm","scenario","split","seed"],as_index=False)[numeric].mean()
    per_seed.to_csv(out/"evaluation_per_seed.csv",index=False)
    aggregate = per_seed.groupby(["algorithm","scenario","split"])[numeric].agg(["mean","std"])
    aggregate.columns = [f"{name}_{stat}" for name,stat in aggregate.columns]
    aggregate.reset_index().to_csv(out/"evaluation_summary.csv",index=False)
    frame[["algorithm","scenario","seed","dataset","soc_boundary_hours","projection_error_mean",
           "demand_tracking_failure_hours","demand_shortfall_equivalent_kg","soc_net_change",
           "unserved_target_kwh","curtailment_kwh","balance_max_abs_kw","soc_update_max_abs"]].to_csv(out/"failure_cases.csv",index=False)
    # 硬物理约束验收，需求跟踪是性能指标，不能冒充硬约束达标。
    config_saved = json.loads((root/"experiment_config.json").read_text(encoding="utf-8"))
    checks = {"evaluation_count": len(frame),
              "max_power_residual_kw": float(frame.balance_max_abs_kw.max()),
              "max_soc_residual": float(frame.soc_update_max_abs.max()),
              "all_soc_in_bounds": bool((frame.soc_min >= .2-1e-9).all() and (frame.soc_max <= .8+1e-9).all()),
              "expected_training_runs": 6*len(config_saved["seeds"]),
              "completed_training_runs": len(list(root.glob("*/completed.json"))),
              "experiment_complete": (root/"experiment_complete.json").exists()}
    checks["physical_checks_passed"] = checks["max_power_residual_kw"] < 1e-8 and checks["max_soc_residual"] < 1e-10 and checks["all_soc_in_bounds"]
    write_json(out/"validation.json", checks)
    if not checks["physical_checks_passed"]:
        raise RuntimeError(f"Physical validation failed: {checks}")

    learning = []
    for monitor in sorted(root.glob("*/*.monitor.csv")):
        curve = pd.read_csv(monitor,comment="#")
        if curve.empty:
            continue
        curve["episode"] = np.arange(1,len(curve)+1)
        curve["environment_steps"] = curve.l.cumsum()
        curve["ma10"] = curve.r.rolling(10,min_periods=1).mean()
        curve["ma100"] = curve.r.rolling(100,min_periods=1).mean()
        curve.to_csv(monitor.parent/"learning_curve.csv",index=False)
        fig, ax = plt.subplots(figsize=(8,4))
        ax.plot(curve.environment_steps,curve.r,alpha=.25,label="Raw episode return")
        ax.plot(curve.environment_steps,curve.ma10,label="MA10")
        ax.plot(curve.environment_steps,curve.ma100,label="MA100")
        ax.set(title=monitor.parent.name,xlabel="Environment steps",ylabel="Training objective return")
        ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(monitor.parent/"learning_curve.png",dpi=150); plt.close(fig)
        settings = json.loads((monitor.parent/"completed.json").read_text(encoding="utf-8"))
        learning.append((settings,curve))

    fig, axes = plt.subplots(1,3,figsize=(15,4),sharey=True)
    for ax, algo in zip(axes,("ppo","sac","a2c")):
        for settings, curve in learning:
            if settings["algorithm"] == algo and settings["scenario"] == "case3":
                ax.plot(curve.environment_steps,curve.ma10,label=f"seed {settings['seed']}")
        ax.set(title=algo.upper(),xlabel="Environment steps")
        ax.grid(alpha=.2); ax.legend()
    axes[0].set_ylabel("Training objective return (MA10)")
    fig.tight_layout(); fig.savefig(out/"algorithm_learning.png",dpi=150); plt.close(fig)

    test = per_seed[(per_seed.split=="test")&(per_seed.scenario=="case3")]
    fig, axes = plt.subplots(1,3,figsize=(14,4))
    for ax, metric, label in zip(axes,("common_reward","profit_krw","demand_tracking_mae_kw"),
                                  ("Common return","Net profit (KRW)","Demand MAE (kW)")):
        groups = test.groupby("algorithm")[metric]
        means, stds = groups.mean(), groups.std().fillna(0)
        ax.bar(means.index,means.values,yerr=stds.values,capsize=4)
        ax.set_ylabel(label); ax.tick_params(axis="x",rotation=45); ax.grid(axis="y",alpha=.2)
    fig.suptitle("Held-out months; error bars = SD across training seeds")
    fig.tight_layout(); fig.savefig(out/"test_comparison.png",dpi=150); plt.close(fig)
    for algo in ("ppo","sac","a2c","rule"):
        seed = 42 if algo != "rule" else 0
        path = root/"evaluations"/f"{algo}_case3_seed{seed}_test_2026.csv"
        if path.exists():
            dispatch(path,out/f"{algo}_dispatch_72h.png")
    ppo_path = root/"evaluations/ppo_case3_seed42_test_2026.csv"
    if ppo_path.exists():
        trace = pd.read_csv(ppo_path)
        short = trace.head(72)
        fig, axes = plt.subplots(2,1,figsize=(10,6),sharex=True)
        axes[0].plot(short.step,short.h2_demand_kw,label="Demand equivalent")
        axes[0].plot(short.step,short.P_total,label="Electrolyzer input")
        axes[0].set_ylabel("Power (kW)"); axes[0].legend()
        axes[1].plot(short.step,short.H_prod,color="tab:green")
        axes[1].set(xlabel="Hour",ylabel="Hydrogen (kg/step)",title="Engineering proxy: H = P * 1h / 52")
        axes[1].set_ylim(bottom=0)
        for ax in axes:
            ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(out/"power_hydrogen_72h.png",dpi=150); plt.close(fig)
        fig, axes = plt.subplots(3,1,figsize=(11,8),sharex=True)
        axes[0].plot(trace.step,trace.price_h2,label="Hydrogen sale price")
        axes[0].plot(trace.step,trace.price_sell*52,label="Export value * 52 kWh/kg",alpha=.7)
        axes[0].set_ylabel("Value (KRW/kg)"); axes[0].legend()
        axes[1].plot(trace.step,trace.h2_demand_kw,label="Demand equivalent",alpha=.6)
        axes[1].plot(trace.step,trace.P_total,label="Actual input",alpha=.8)
        axes[1].set_ylabel("Power (kW)"); axes[1].legend()
        axes[2].plot(trace.step,trace.H_prod,color="tab:green")
        axes[2].set(xlabel="Hour in held-out July block",ylabel="Hydrogen (kg/step)")
        axes[2].set_ylim(bottom=0)
        for ax in axes:
            ax.grid(alpha=.2)
        fig.suptitle("Observed price and dispatch trajectories")
        fig.tight_layout(); fig.savefig(out/"market_response_720h.png",dpi=150); plt.close(fig)
    # 将原式的数值故障保存为可核验表/图，不拟合或篡改原式。
    from green_h2 import GreenHydrogenEnv
    power = np.linspace(0,1000,101)
    audit = pd.DataFrame({"input_kw_1h":power,
                          "paper_eq13_kg":[GreenHydrogenEnv.paper_polynomial_raw(x) for x in power],
                          "engineering_proxy_kg":power/52})
    audit.to_csv(out/"equation13_audit.csv",index=False)
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    for ax in axes:
        ax.plot(power,audit.paper_eq13_kg,label="Printed Eq.13")
        ax.plot(power,audit.engineering_proxy_kg,label="52 kWh/kg proxy")
        ax.set(xlabel="Input power for 1h (kW)",ylabel="Hydrogen (kg)")
        ax.legend(); ax.grid(alpha=.2)
    axes[1].set(xlim=(0,500),ylim=(-5,20),title="Zoom (not a fit to Fig.2)")
    fig.tight_layout(); fig.savefig(out/"equation13_audit.png",dpi=150); plt.close(fig)

    stats = aggregate.reset_index()
    table_cols = ["algorithm","common_reward_mean","common_reward_std","profit_krw_mean",
                  "hydrogen_kg_mean","demand_tracking_mae_kw_mean","soc_boundary_hours_mean"]
    table = stats[(stats.split=="test")&(stats.scenario=="case3")][table_cols]
    ablation = stats[(stats.split=="test")&(stats.algorithm=="ppo")][["scenario"]+table_cols[1:]]
    timings = pd.DataFrame([{"algorithm":s["algorithm"],"scenario":s["scenario"],"seed":s["seed"],
                             "requested_timesteps":s["requested_timesteps"],"actual_timesteps":s["actual_timesteps"],
                             "elapsed_seconds":s["elapsed_seconds"]} for s,_ in learning])
    timings.to_csv(out/"training_times.csv",index=False)
    segments = []
    for progress in root.glob("*/progress.jsonl"):
        values = [json.loads(line) for line in progress.read_text().splitlines() if line.strip()]
        previous_step, previous_seconds = 0, 0.0
        for value in values:
            segments.append({"run":progress.parent.name,"start_step":previous_step,"end_step":value["timesteps"],
                             "wall_seconds":value["seconds"]-previous_seconds})
            previous_step,previous_seconds = value["timesteps"],value["seconds"]
    segment_frame = pd.DataFrame(segments)
    if not segment_frame.empty:
        median = segment_frame.groupby("run").wall_seconds.transform("median")
        segment_frame["large_wall_time_variation"] = segment_frame.wall_seconds > np.maximum(5*median,5)
        segment_frame.to_csv(out/"training_speed_segments.csv",index=False)
    drl = table[table.algorithm.isin(["ppo","sac","a2c"])]
    rules = table[~table.algorithm.isin(["ppo","sac","a2c"])]
    observations = []
    if not drl.empty and not rules.empty:
        best_drl = drl.loc[drl.common_reward_mean.idxmax()]
        best_rule = rules.loc[rules.common_reward_mean.idxmax()]
        delta = best_drl.common_reward_mean-best_rule.common_reward_mean
        observations.append(f"本次DRL统一测试分数最高为{best_drl.algorithm}（{best_drl.common_reward_mean:.2f}）；规则基线最高为{best_rule.algorithm}（{best_rule.common_reward_mean:.2f}），差值{delta:+.2f}。")
        if delta<=0:
            observations.append("本次没有显示DRL优于最强规则基线。当前残差电网和直接可见需求使规则跟踪较容易；这限制了用该代理环境证明DRL必要性的能力，也不能据此否定原论文的现场系统。")
        else:
            observations.append(f"该差值仅描述当前代理环境和{len(config_saved['seeds'])}个训练种子的结果，不能外推到真实站点或解释为统计显著优势。")
    wall = timings[timings.scenario=="case3"].groupby("algorithm").elapsed_seconds.mean()
    if {"sac","ppo"}.issubset(wall.index):
        observations.append(f"本机SAC平均训练{wall['sac']:.1f}s，PPO为{wall['ppo']:.1f}s，比值{wall['sac']/wall['ppo']:.1f}。这是并发CPU进程的墙钟计时，不与论文GPU机器直接等同。")
    if not segment_frame.empty and segment_frame.large_wall_time_variation.any():
        observations.append("训练进度日志存在超过同一运行区间中位耗时5倍的墙钟波动，原因未定位。保留完整耗时，未剔除或补造CPU时间；因此上述比值不能全部归因为算法计算差异。区间明细见training_speed_segments.csv。")
    for name in ("ppo","sac","a2c"):
        row = stats[(stats.algorithm==name)&(stats.scenario=="case3")&(stats.split=="test")]
        if not row.empty:
            row = row.iloc[0]
            observations.append(f"{name.upper()}：需求MAE {row.demand_tracking_mae_kw_mean:.2f}kW，±10%跟踪失败 {row.demand_tracking_failure_hours_mean:.1f}h/月，SOC边界停留 {row.soc_boundary_hours_mean:.1f}h/月，平均投影误差 {row.projection_error_mean_mean:.4f}。")
    observations_text = "\n\n".join(observations)
    fcpath = ROOT/("results/forecast_smoke/summary.csv" if root.name == "smoke" else "results/forecast/summary.csv")
    forecast_text = "尚未执行 LSTM。"
    if fcpath.exists():
        fc = pd.read_csv(fcpath).groupby("history_hours",as_index=False)[["lstm_mae_kw","seasonal_mae_kw","persistence_mae_kw"]].mean()
        forecast_text = md_table(fc)
    text = f"""# R1 实际运行结果

本报告由 `scripts/reporting.py` 从本次 CSV/JSON 自动生成。当前预算：每次请求 {config_saved['timesteps']:,} 环境交互步，训练种子 {config_saved['seeds']}；已完成 {checks['completed_training_runs']} 次训练、{len(frame)} 次评估。
使用公开 PVGIS/ERA5 光伏估算 + KPX官方分时SMP统计驱动电价 + 明确标注的代理需求和氢价。以下结果属于方法级复现，不是论文私有现场数据的数值复现。

## 独立测试月份比较

每个策略先平均 {len(config_saved['test_data_seeds'])} 个独立测试月份的指标，再对训练随机种子计算均值和样本标准差。规则基线无训练随机性，std 留空。当前训练种子数为 {len(config_saved['seeds'])}，不据此宣称显著优越或稳定收敛。

{md_table(table)}

![测试比较](test_comparison.png)

## 从结果能够得到的观察

{observations_text}

## 奖励消融：统一用完整四项奖励评分

训练目标按 Base→Case I→Case II→Case III 逐项加入 R1、R3、R4、R2。所有奖励分量固定除以 4，不重归一化。`objective_reward` 是各自训练目标，`common_reward` 是评估时统一四项评分，跨场景应看后者和物理指标。

{md_table(ablation)}

## 物理验收

功率平衡最大绝对残差：{checks['max_power_residual_kw']:.3e} kW；SOC 更新最大残差：{checks['max_soc_residual']:.3e}；全部 SOC 界限通过：{checks['all_soc_in_bounds']}。
这不等同于需求一定满足。需求误差、±10% 失败小时、SOC 贴边、动作投影和期末电池净放电见 `failure_cases.csv`。
`unserved_target_kwh` 表示动作目标受供能上限限制的部分；真正的需求缺口另由 `demand_shortfall_equivalent_kg` 记录。
默认PV低于出口上限且电网进口上限足以覆盖额定负荷；出现零弃电/零未供能目标不代表算法已解决真实系统的限电与缺供风险。测试中另外构造超过出口上限、进口受限的解析情景，验证对应分支。

![功率与产氢](power_hydrogen_72h.png)

![价格与运行轨迹](market_response_720h.png)

价格和产氢的共同变化只是观察，不能作为价格响应的因果证明。数据假设敏感性另见 `../../sensitivity/SENSITIVITY.md`。

## PV 48 小时预测

PyTorch LSTM 是公开数据上的独立模块。仅在 6 月过去数据训练，7 月 15 个原点各预测 48 小时，与保持最后值和前一日重复比较。下面为不同种子 MAE 均值。

{forecast_text}

若 LSTM 不优于前一日重复，应按实际结果报告。短历史未必足以训练 48h 递归预测；不强行制造论文中的单调趋势。

## 解释边界

- {config_saved['timesteps']:,} 步是当前目录每次训练的请求预算；论文图 7 的轴写到 1,000,000 episodes，正文还写 500,000 iterations，步数/回合含义不清。这里不将本次预算说成原文预算。
- 论文原始站点数据、完整奖励归一化、动作边界、网络和电解槽参数未公开。式 (13) 在 500 的输入下为 -114.399 kg，训练使用 52 kWh/kg 假设。
- 电网购电参与制氢；未跟踪电力来源碳属性，不把全部氢产量都称为经认证的绿氢。
- 盈利按生产量即时售出，未建储氢罐和库存，未计 CAPEX/OPEX、电池老化或期末 SOC 残值，不能作为工程经济收益预测。
- 训练曲线的平滑只用于观察；本次结果不能保证 PPO/SAC/A2C 排名与论文相同。

完整数据来源、参数依据和人工核验路径见 `../../../reports/methodology.md` 与 `../../../reports/manual_review.md`。
"""
    (out/"RESULTS.md").write_text(text,encoding="utf-8")
    print(f"Report: {out/'RESULTS.md'}",flush=True)
