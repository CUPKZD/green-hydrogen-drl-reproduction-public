"""Create the offline results report from audited R4 artifacts."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import ALGOS, LABELS, STAGES
from controlled_env import ROOT
from run import OUTPUT, protocol
from report import set_plot_style, table


CHARTS = ROOT / "图表"
COLORS = {"PPO": "#0d7063", "SAC": "#2858a3", "A2C": "#a64830"}
CASH = 1_000_000


def save(fig, filename):
    fig.savefig(CHARTS / filename, dpi=150, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def draw_stages(data):
    ppo = data[(data.algorithm == "PPO") & data.variant.isin(STAGES)]
    seed = ppo.groupby(["variant", "seed"], as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), layout="constrained")
    captions = ("R3", "产氢", "需求", "光伏", "现金流", "价格", "SOC")
    charts = (("active_mae_kwh", 1, "正需求小时平均绝对误差", "MAE（kWh）"),
              ("tracking_rate", 100, "正需求小时 ±10% 达标率", "达标率（%）"))
    for ax, (name, scale, title, ylabel) in zip(axes, charts):
        bands = seed.groupby("variant")[name].agg(["mean", "min", "max"]).reindex(STAGES) * scale
        x, mid = np.arange(len(bands)), bands["mean"]
        yerr = np.maximum(0, [mid-bands["min"], bands["max"]-mid])
        ax.errorbar(x, mid, yerr, color=COLORS["PPO"], lw=1.8, marker="o", capsize=4)
        ax.set(xticks=x, xticklabels=captions, ylabel=ylabel, title=title)
        ax.grid(axis="y")
    save(fig, "阶梯实验.png")


def draw_learning(curves):
    fig, ax = plt.subplots(figsize=(8.8, 3.6), layout="constrained")
    for name in ALGOS:
        runs = curves[curves.algorithm == name]
        band = runs.groupby("episode").rolling10.agg(["mean", "min", "max"])
        ax.plot(band.index, band["mean"], lw=2, label=name, color=COLORS[name])
        ax.fill_between(band.index, band["min"], band["max"], color=COLORS[name], alpha=.14)
    ax.set(xlabel="完整训练回合（720 h）", ylabel="回合累计奖励", title="R4.5 同目标下的 10 回合移动均值")
    ax.grid(axis="y")
    ax.legend()
    save(fig, "三算法学习曲线.png")


def draw_dispatch():
    runs = (
        ("R4.5", "PPO", "PPO", COLORS["PPO"]),
        ("R4.5", "SAC", "SAC", COLORS["SAC"]),
        ("R4.5", "A2C", "A2C", COLORS["A2C"]),
        ("tracking_probe", "PPO", "权重 2 · 24,576 步", "#af6c26"),
        ("budget_tracking_x4", "PPO", "权重 2 · 98,304 步", "#197d77"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True, layout="constrained")
    for idx, (variant, algo, label, color) in enumerate(runs):
        path = OUTPUT / f"{variant}_{algo}_42" / "dispatch.csv.gz"
        if not path.exists():
            continue
        data = pd.read_csv(path)
        sample = data[(data.block == "august") & data.hour.between(480, 551)]
        ax = axes[0] if idx < 3 else axes[1]
        ax.plot(sample.hour, sample.P_total, lw=1.5, label=label, color=color)
        if idx in (0, 3):
            ax.plot(sample.hour, sample.P_h2, lw=1.35, label="需求", color="#596573", ls="--")
    for ax, title in zip(axes, ("R4.5 三算法", "追加 PPO 的训练预算对照")):
        ax.set(ylabel="每小时电解槽输入（kWh）", title=title, ylim=(-28, 950))
        ax.grid(axis="y")
        ax.legend(loc="upper right", ncol=4)
    axes[-1].set_xlabel("8 月测试块内的小时序号")
    save(fig, "72小时调度.png")


def report():
    cfg, design = protocol()
    metrics = pd.read_csv(OUTPUT / "metrics.csv")
    test = metrics[metrics.block.isin(design["heldout_blocks"])]
    means = test.groupby(["variant", "algorithm"]).mean(numeric_only=True)
    runs = pd.read_csv(OUTPUT / "training_runs.csv")
    rules = pd.read_csv(OUTPUT / "fixed_action_replay.csv")
    reference = rules[rules.block.isin(design["heldout_blocks"]) & rules.variant.eq("R4.5")].groupby("rule").mean(numeric_only=True)
    stress = pd.read_csv(OUTPUT / "price_stress.csv")
    audit = json.loads((OUTPUT / "audit.json").read_text(encoding="utf-8"))
    pilot = pd.read_csv(OUTPUT / "validation_stages.csv").set_index("variant")
    phase = means.loc[pd.IndexSlice[:, "PPO"], :].droplevel("algorithm")
    ppo = phase.loc["R4.5"]
    baseline = phase.loc["R3"]
    best = means.loc["R4.5", "tracking_rate"].idxmax()
    anchor = phase.loc["tracking_probe"]
    longer = phase.loc["budget_tracking_x4"]
    long_default = phase.loc["budget_x4"]
    stage_rows = []
    for stage in STAGES:
        row = phase.loc[stage]
        stage_rows.append((stage, LABELS[stage], f"{row.active_mae_kwh:.1f}", f"{row.tracking_rate:.1%}",
                           f"{row.demand_coverage:.1%}", f"{row.off_demand_kwh:,.0f}",
                           f"{row.pv_to_load_kwh:,.0f}", f"{row.comparable_profit_krw/CASH:.2f}"))
    stage_table = table(("版本", "新增修正", "需求 MAE（kWh）", "需求达标率", "需求覆盖率", "无需求用电（kWh）",
                         "光伏直供（kWh）", "净利（百万 KRW）"), stage_rows)
    singles = ("R4.1", "only_tracking", "only_renewable", "only_cash", "only_gate", "only_soc")
    effects = pd.read_csv(OUTPUT / "matched_differences.csv")
    effects = effects[(effects.comparison == "单因素") & effects.block.isin(design["heldout_blocks"])]
    rows = []
    for name in singles:
        row = phase.loc[name]
        paired = effects[(effects.after == name) & (effects.metric == "active_mae_kwh")].groupby("seed").delta.mean()
        rows.append((("仅产氢" if name == "R4.1" else LABELS[name]), f"{row.active_mae_kwh-baseline.active_mae_kwh:+.1f}",
                     f"{100*(row.tracking_rate-baseline.tracking_rate):+.1f}", f"{(paired < -1e-7).sum()}/3",
                     f"{row.modeled_h2_kg:,.1f}", f"{row.soc_error_hours:,.1f}"))
    single_table = table(("单因素改动", "Δ需求 MAE（kWh）", "Δ达标率（百分点）", "MAE 下降的种子",
                          "自身产氢（kg）", "SOC 不守恒小时"), rows)
    times = runs[runs.variant.eq("R4.5")].groupby("algorithm").training_seconds.mean()
    rows = []
    for name, row in [*((a, means.loc[("R4.5", a)]) for a in ALGOS),
                      ("按需供电", reference.loc["demand"]), ("仅光伏供需求", reference.loc["pv_demand"])]:
        rows.append((name, f"{row.active_mae_kwh:.1f}", f"{row.tracking_rate:.1%}", f"{row.load_kwh:,.0f}",
                     f"{row.comparable_h2_kg:,.0f}", f"{row.off_demand_kwh:,.0f}", f"{row.grid_buy_kwh:,.0f}",
                     f"{row.comparable_profit_krw/CASH:.2f}", f"{times[name]:.1f}" if name in times else "—"))
    algo_table = table(("策略", "需求 MAE（kWh）", "达标率", "总用电（kWh）", "产氢（kg）", "无需求用电（kWh）",
                        "购电（kWh）", "净利（百万 KRW）", "训练（秒）"), rows)
    follow_rows = [
        (version, f"{steps:,}", weight, f"{row.active_mae_kwh:.1f}", f"{row.tracking_rate:.1%}",
         f"{row.off_demand_kwh:,.0f}", f"{row.grid_buy_kwh:,.0f}", f"{row.comparable_profit_krw/CASH:.2f}")
        for version, steps, weight, row in (
            ("R4.5 PPO", cfg["timesteps"], 1, ppo),
            ("权重对照", cfg["timesteps"], 2, anchor),
            ("预算对照", cfg["timesteps"]*4, 1, long_default),
            ("预算对照", cfg["timesteps"]*4, 2, longer))
    ]
    follow_table = table(("设置", "环境步", "需求权重", "需求 MAE（kWh）", "需求达标率", "无需求用电（kWh）",
                          "购电（kWh）", "净利（百万 KRW）"), follow_rows)
    stress_table = table(("7 月氢价倍数", "直接比较触发率", "换算后触发率"), [
        (f"{mult:.2f}×", f"{block.loc['direct', 'gate_rate']:.1%}", f"{block.loc['converted', 'gate_rate']:.1%}")
        for mult, block in [(m, f.set_index("gate")) for m, f in stress.groupby("hydrogen_price_multiplier")]
    ])
    action = rules[rules.block.isin(design["heldout_blocks"])].groupby(["variant", "rule"]).mean(numeric_only=True)
    original_gap = action.loc[("R3", "demand"), "objective"] - action.loc[("R3", "stop"), "objective"]
    revised_gap = action.loc[("R4.5", "demand"), "objective"] - action.loc[("R4.5", "stop"), "objective"]
    biggest = phase.loc[list(STAGES), "active_mae_kwh"].diff().idxmin()
    full_sac = means.loc[("R4.5", "SAC")]
    report_text = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>R4 · 绿氢控制变量实验</title>
<style>
* {{box-sizing:border-box}} body {{margin:0;background:#f3f7f6;color:#203631;font:16px/1.74 "Microsoft YaHei","Noto Sans CJK SC",sans-serif}}
.wrap {{width:min(1140px,100% - 42px);margin:auto}} header {{background:#133e36;color:#fff;padding:39px 0 28px;border-bottom:4px solid #76ab9d}}
header p {{color:#dbede7;margin:8px 0}} h1,h2 {{margin:0;font-weight:750;line-height:1.3}} h1 {{font-size:clamp(31px,6vw,48px)}} h2 {{font-size:26px;margin-bottom:14px}}
nav,.refs {{display:flex;gap:9px 19px;flex-wrap:wrap}} nav {{margin-top:17px}} nav a {{color:#d7efe7}} a {{color:#075c51;text-underline-offset:.22em}}
section {{margin:23px 0;padding:clamp(18px,4vw,32px);background:white;border:1px solid #d9e7e3;border-radius:10px}}
.lead {{font-size:20px;font-weight:650;margin-top:0}} .note,figcaption {{font-size:14px;color:#42605a}}
.table-wrap {{overflow:auto;margin:12px 0}} table {{width:100%;border-collapse:collapse;font-size:14px}}
th,td {{text-align:right;padding:10px 8px;border-bottom:1px solid #e1ece8;vertical-align:middle}} td,tbody th {{white-space:nowrap}}
thead {{background:#e6f1ed;color:#17483c}} tbody tr:nth-child(even) {{background:#f4f8f7}} th:first-child,td:first-child {{text-align:left}}
figure {{margin:22px 0 10px}} figure img {{display:block;width:100%;height:auto}} figcaption {{margin-top:5px}}
@media(max-width:680px) {{.wrap {{width:calc(100% - 24px)}} table {{min-width:620px}}}}
@media print {{body {{background:white}} header {{background:white;color:#143e36}} header p {{color:#203631}} nav {{display:none}} tr,figure {{break-inside:avoid}}}}
</style></head><body>
<header><div class="wrap"><h1>R4 绿氢调度控制变量实验</h1><p>从 R3 原论文公式出发，逐项定位影响调度结果的机制</p>
<nav><a href="#stages">阶梯修正</a><a href="#single">单因素</a><a href="#algorithms">三算法</a><a href="#follow">追加对照</a><a href="#economy">价格压力测试</a></nav></div></header>
<main class="wrap">
<section><p class="lead">同样的训练预算下，PPO 的有需求时达标率从 R3 的 {baseline.tracking_rate:.1%} 升至 R4.5 的 {ppo.tracking_rate:.1%}。相邻步骤中，加入 {LABELS[biggest]} 修正后的需求误差降幅最大。</p>
<p>共完成 {audit['trained_runs']} 次新训练。6 月训练、7 月验证、8–9 月冻结测试，每块 720 h，三个相同种子。主实验每次 {cfg['timesteps']:,} 步。预算对照从头训练到 {cfg['timesteps']*4:,} 步。</p></section>
<section id="stages"><h2>PPO 阶梯修正</h2>{stage_table}
<figure><img src="图表/阶梯实验.png" alt="R3 到 R4.5 的需求跟踪误差和达标率"><figcaption>点为三个种子的平均值，线段为种子均值的最小到最大范围。每个种子先对 8 月、9 月取平均。</figcaption></figure>
<p>需求达标率按正需求小时内误差 ≤10% 计算。需求覆盖率按每小时实际输入和需求的较小值之和除以总需求，避免把无需求用电计为服务。净利用统一的 52 kWh/kg 与进出口记账计算。</p>
<p>需求项使跟踪误差在所有负荷下都进入奖励。光伏项随后按实际供给电解槽的电量计分，消除了仅光伏上网即可得分的行为。两项修正下固定策略的收益方向和重新学习后的表现都能用下节数据核对。</p>
</section>
<section id="single"><h2>从 R3 出发的单因素对照</h2>{single_table}
<p>固定动作回放中，按需供电相对停机的累计奖励差，在 R3 为 {original_gap:+.1f}，按 R4.5 公式评分为 {revised_gap:+.1f}。各差值在对应环境内计算，规则动作定义相同，SOC 更新可能改变实际储能流量。</p>
<p>产氢单独修正后的达标率为 {phase.loc['R4.1','tracking_rate']:.1%}。SOC 单独修正可把逐时储能更新误差消掉，且在 R4.4→R4.5 的相邻比较中用同一需求和价格设置检查其调度影响。</p>
</section>
<section id="algorithms"><h2>完整修正后，三算法同预算对比</h2>{algo_table}
<p>R4.5 的三种学习策略中，{best} 的需求达标率最高。按需规则每小时直接以已观测需求设置负荷，用于展示跟踪和购电之间的量级；仅光伏规则固定不使用储能。</p>
<p>SAC 每块在需求为零时仍用电约 {full_sac.off_demand_kwh/1000:.1f} MWh，占其总用电的 {full_sac.off_demand_kwh/full_sac.load_kwh:.1%}。因此用电计划的比较同时看达标率、需求误差和无需求用电。</p>
<figure><img src="图表/三算法学习曲线.png" alt="R4.5 三算法同一目标下训练曲线"><figcaption>三个种子的 10 回合移动均值和范围。用时为并发 CPU 训练的实际墙钟时间。</figcaption></figure>
</section>
<section id="follow"><h2>追加对照 · 需求权重与训练预算</h2>{follow_table}
<p>7 月验证时，R4.5 PPO 的需求达标率为 {pilot.loc['R4.5','tracking_rate']:.1%}，无需求用电约 {pilot.loc['R4.5','off_demand_kwh']:,.0f} kWh。需求权重从 1 调到 2 后，再分别将两种权重加长训练，以区分目标权重和样本预算的影响。</p>
<p>8–9 月测试中，权重 1 延长训练后的达标率为 {long_default.tracking_rate:.1%}。权重 2 延长训练后的达标率为 {longer.tracking_rate:.1%}，平均误差为 {longer.active_mae_kwh:.1f} kWh。这个预算收益随需求权重变化。</p>
<figure><img src="图表/72小时调度.png" alt="R4.5 三算法及追加 PPO 的 72 小时调度"><figcaption>8 月第 480–551 小时，固定种子 42。纵轴为当小时电解槽输入。</figcaption></figure>
</section>
<section id="economy"><h2>价格压力测试</h2>{stress_table}
<p>原始价格范围内两种门控均全开。按固定按需动作回放，降低氢价后才出现门控差异。表中结果衡量门控条件对价格的响应，策略没有针对低价重新训练。</p>
</section>
<section><h2>核对与数据</h2>
<p>核查 {audit['new_evaluation_hours']:,} 个评估小时的电量平衡、训练分项和回合指标，重新加载所有新模型复算 {audit['replayed_model_hours']:,} 个首日小时。输入与 R3 清单的 SHA-256 一致。净利与产氢均基于代理数据及 52 kWh/kg 假设。</p>
<div class="refs"><a href="README.md">实验方法</a><a href="../R3/结果报告.html">R3 对照报告</a><a href="results/metrics.csv">逐种子、逐月指标</a><a href="results/matched_differences.csv">配对差值</a><a href="results/fixed_action_replay.csv">固定动作回放</a><a href="results/price_stress.csv">压力测试明细</a><a href="results/audit.json">核对结果</a></div></section>
</main></body></html>
"""
    (ROOT / "结果报告.html").write_text(report_text, encoding="utf-8")
    CHARTS.mkdir(exist_ok=True)
    set_plot_style()
    draw_stages(test)
    draw_learning(pd.read_csv(OUTPUT / "learning_curves.csv"))
    draw_dispatch()


if __name__ == "__main__":
    report()
