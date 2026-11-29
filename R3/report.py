"""Audit completed runs and render an offline Chinese results report."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from env import DispatchEnv, hydrogen
from experiment import BLOCKS, ROOT, sha256, summarize, write_json


MAIN = ROOT / "results" / "main"
FORECAST = ROOT / "results" / "forecast"
CHARTS = ROOT / "图表"
ALGORITHMS = ("PPO", "SAC", "A2C")
COLORS = {"PPO": "#136f65", "SAC": "#315bb0", "A2C": "#a24a27", "Rule": "#6b5d79"}
BLUE = "#315bb0"
RED = "#a24a27"


def set_plot_style():
    for file in (Path("C:/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if file.exists():
            font_manager.fontManager.addfont(file)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=file).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor": "white", "axes.facecolor": "white",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9d5d3",
                         "axes.labelcolor": "#334b49", "text.color": "#17302d", "xtick.color": "#334b49",
                         "ytick.color": "#334b49", "font.size": 10.5, "axes.titleweight": "bold",
                         "grid.color": "#e4edeb", "axes.axisbelow": True, "legend.frameon": False})


def save(fig, name):
    fig.savefig(CHARTS / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_equation(max_energy):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.0), layout="constrained")
    for ax, upper, title in zip(axes, [max_energy, 180], ["全调度范围", "低负荷放大"]):
        x = np.linspace(0, upper, 800)
        ax.plot(x, hydrogen(x), color=COLORS["PPO"], linewidth=2.2)
        ax.fill_between(x, hydrogen(x), 0, where=hydrogen(x) < 0, color="#ffe7de")
        ax.axhline(0, color="#647976", linewidth=1)
        ax.axvline(145.401931, color=RED, linewidth=1.1, linestyle="--")
        ax.set(title=title, xlabel="电解槽当小时输入（kWh）", ylabel="式 (13) 输出（kg）")
        ax.grid(axis="y")
    axes[0].scatter([500], [hydrogen(500)], color=RED, zorder=3)
    axes[0].annotate("500 kWh → −114.399 kg", (500, hydrogen(500)), xytext=(260, -235),
                     arrowprops={"arrowstyle": "-", "color": RED}, color=RED)
    axes[1].scatter([0, 73.96861, 145.401931], [0.101, 1.832214, 0], color=COLORS["PPO"], zorder=3)
    axes[1].annotate("峰值约 1.832 kg", (73.96861, 1.832214), xytext=(16, 2.48),
                     arrowprops={"arrowstyle": "-", "color": COLORS["PPO"]})
    axes[1].set_ylim(-2.5, 3.05)
    save(fig, "式13产氢曲线")


def plot_learning(curves):
    fig, (raw, smooth) = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True, layout="constrained")
    for algorithm in ALGORITHMS:
        group = curves[curves.algorithm == algorithm]
        color = COLORS[algorithm]
        for _, seed in group.groupby("seed"):
            raw.plot(seed.episode, seed.reward, linewidth=.9, alpha=.36, color=color)
        average = group.groupby("episode").rolling10.agg(["mean", "min", "max"])
        smooth.fill_between(average.index, average["min"], average["max"], alpha=.14, color=color)
        smooth.plot(average.index, average["mean"], linewidth=2.3, color=color, label=algorithm)
    for ax, title in ((raw, "每个种子的原始回合奖励"), (smooth, "10 回合移动平均")):
        ax.set(title=title, xlabel="完整训练回合（每回合 720 h）", xlim=(1, int(curves.episode.max())))
        ax.grid(axis="y")
    raw.set_ylabel("Case III 回合累计奖励")
    smooth.legend(loc="lower right")
    save(fig, "三算法学习曲线")


def plot_dispatch(frames):
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.6), sharex=True, layout="constrained")
    slices = {name: frame[(frame.block == "august") & frame.hour.between(480, 551)] for name, frame in frames.items()}
    baseline = slices["Rule"]
    axes[0].plot(baseline.hour, baseline.P_h2, lw=1.9, color="#596670", label="需求／规则输入")
    for name in ALGORITHMS:
        frame = slices[name]
        line_style = "--" if name == "A2C" else "-"
        axes[0].plot(frame.hour, frame.P_total, lw=1.4, color=COLORS[name], ls=line_style, label=name)
        axes[1].plot(frame.hour, frame.H_prod, lw=1.4, color=COLORS[name], ls=line_style)
    axes[1].plot(baseline.hour, baseline.H_prod, lw=1.6, color=COLORS["Rule"], label="规则策略")
    axes[1].axhline(0, lw=.8, color="#778a88")
    ppo = slices["PPO"]
    axes[2].plot(ppo.hour, ppo.P_pv, color="#bf7a22", label="PV")
    axes[2].plot(ppo.hour, ppo.P_grid, color=BLUE, label="电网（出口为负）")
    axes[2].plot(ppo.hour, ppo.P_ess, color=COLORS["PPO"], label="ESS")
    for ax, title, label in zip(axes, ("电解槽输入与制氢需求", "对应的式 (13) 计算值", "PPO 的来源调度"),
                                ("kWh／小时", "kg／小时", "kWh／小时")):
        ax.set(title=title, ylabel=label)
        ax.grid(axis="y")
        ax.legend(loc="upper right", ncol=4, fontsize=9)
    # Keep the demand peaks clear of the legend.
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.21)
    axes[2].set_xlabel("8 月测试块内的小时序号（从 0 开始）")
    save(fig, "72小时调度剖面")


def plot_forecast(forecast, pred):
    fig, (ax, example) = plt.subplots(1, 2, figsize=(10.5, 3.2), layout="constrained")
    grouped = forecast.groupby("history_hours").lstm_mae_kw.agg(["mean", "min", "max"])
    x = np.arange(len(grouped))
    ax.errorbar(x, grouped["mean"], yerr=[grouped["mean"] - grouped["min"], grouped["max"] - grouped["mean"]],
                color=COLORS["PPO"], linewidth=1.8, marker="o", capsize=4, label="LSTM 种子均值与范围")
    ax.axhline(forecast.seasonal_mae_kw.mean(), color=BLUE, ls="--", label="昨日同期基线")
    ax.set(xticks=x, xticklabels=grouped.index, xlabel="历史数据量（h）", ylabel="48 h 预测 MAE（kW）", title="不同历史长度的验证误差")
    ax.legend(fontsize=8.6)
    block = pred[(pred.history == 720) & (pred.seed == 42) & (pred.origin == pred.origin.iloc[0])]
    for column, label, color in [("actual_kw", "参考 PV", "#596670"), ("lstm_kw", "LSTM", COLORS["PPO"]),
                                  ("seasonal_kw", "昨日同期", BLUE)]:
        example.plot(block.lead_hour, block[column], lw=1.6, label=label, color=color)
    example.set(title="7 月首个预测窗口 · 720 h 历史", xlabel="预测步长（h）", ylabel="PV（kW）")
    example.legend(fontsize=8.6)
    for graph in (ax, example):
        graph.grid(axis="y")
    save(fig, "光伏预测验证")


def audit(cfg, metrics, training):
    import torch
    from stable_baselines3 import A2C, PPO, SAC

    torch.set_num_threads(1)
    model_types = {"A2C": A2C, "PPO": PPO, "SAC": SAC}
    expected = {(algorithm, case, seed) for algorithm in ALGORITHMS for seed in cfg["seeds"]
                for case in (cfg["cases"] if algorithm == "PPO" else ("III",))}
    assert expected == set(training[["algorithm", "case", "seed"]].itertuples(index=False, name=None))
    assert len(training) == len(expected) and training.timesteps.eq(cfg["timesteps"]).all()
    expected_episodes = cfg["timesteps"] // cfg["episode_hours"]
    checks = {"runs": len(expected), "episodes_per_run": expected_episodes, "evaluation_hours": 0,
              "maximum_balance_error_kwh": 0.0, "maximum_eq13_error_kg": 0.0,
              "maximum_reward_error": 0.0, "negative_eq13_hours": 0, "replayed_model_hours": 0}
    manifest = json.loads((MAIN / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest) == set(BLOCKS)
    for block, details in manifest.items():
        assert sha256(MAIN / "data" / f"{block}.csv") == details["sha256"]
    replay_data = pd.read_csv(MAIN / "data" / "august.csv")
    curves, cases = [], {}
    eval_runs = expected | {("Rule", "III", 0)}
    assert len(metrics) == len(eval_runs) * len(BLOCKS)
    for algorithm, case, seed in sorted(eval_runs):
        folder = MAIN / f"{algorithm}_{case}_{seed}"
        if algorithm != "Rule":
            assert (folder / "model.zip").stat().st_size > 0
            log = pd.read_csv(folder / "episodes.monitor.csv", skiprows=1)
            assert len(log) == expected_episodes and log.l.eq(cfg["episode_hours"]).all()
            if case == "III":
                curves.append(pd.DataFrame({"algorithm": algorithm, "seed": seed, "episode": np.arange(len(log)) + 1,
                                            "reward": log.r, "rolling10": log.r.rolling(10).mean()}))
        frame = pd.read_csv(folder / "dispatch.csv.gz")
        assert len(frame) == len(BLOCKS) * cfg["episode_hours"]
        assert set(frame.block) == set(BLOCKS)
        if algorithm != "Rule":
            model = model_types[algorithm].load(folder / "model.zip", device="cpu")
            env = DispatchEnv(replay_data, cfg, case)
            obs, _ = env.reset(seed=seed)
            for row in frame[frame.block == "august"].head(24).itertuples():
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, _, _, info = env.step(action)
                np.testing.assert_allclose([info["P_total"], info["P_ess"], info["SOC"], reward],
                                           [row.P_total, row.P_ess, row.SOC, row.reward], atol=1e-8, rtol=0)
                checks["replayed_model_hours"] += 1
            env.close()
        if case == "III" and (seed == 42 or algorithm == "Rule"):
            cases[algorithm] = frame
        assert frame.SOC.between(cfg["soc_min"], cfg["soc_max"]).all()
        np.testing.assert_allclose(frame.H_prod, hydrogen(frame.P_total), atol=1e-9, rtol=0)
        np.testing.assert_allclose(frame.P_grid, frame.P_deficit - frame.P_surplus, atol=1e-8, rtol=0)
        np.testing.assert_allclose(frame.P_total, frame.P_pv + frame.P_ess + frame.P_grid, atol=1e-8, rtol=0)
        np.testing.assert_allclose(frame.R1, frame.P_surplus * frame.Phi_Esell + frame.H_prod * frame.Phi_Hsell
                                   - frame.P_grid * frame.Phi_Ebuy, atol=1e-7, rtol=0)
        np.testing.assert_array_equal(frame.price_gate, frame.Phi_Hsell > frame.Phi_Esell)
        np.testing.assert_allclose(frame.R2, np.where(frame.price_gate, frame.H_prod, 0), atol=1e-9, rtol=0)
        np.testing.assert_array_equal(frame.R3, (frame.P_pv > frame.P_ess + frame.P_grid).astype(float))
        error = (frame.P_total - frame.P_h2).abs()
        np.testing.assert_array_equal(frame.inside_band, error <= 0.1 * frame.P_h2)
        np.testing.assert_allclose(frame.R4, np.where(frame.inside_band, error, 0), atol=1e-9, rtol=0)
        soc = frame.SOC_before + (frame.P_surplus * cfg["eta_charge"]
                                  - frame.P_deficit / cfg["eta_discharge"]) / cfg["ess_capacity_kwh"]
        np.testing.assert_allclose(frame.SOC, soc.clip(cfg["soc_min"], cfg["soc_max"]), atol=1e-10, rtol=0)
        normalized = frame[["R1", "R2", "R3", "R4"]] / cfg["reward_scales"]
        expected_reward = (normalized * cfg["cases"][case]).sum(axis=1)
        np.testing.assert_allclose(frame.reward, expected_reward, atol=1e-10, rtol=0)
        np.testing.assert_allclose(frame.common_reward, normalized.sum(axis=1), atol=1e-10, rtol=0)
        for block, group in frame.groupby("block"):
            assert group.hour.tolist() == list(range(cfg["episode_hours"]))
            assert [group.timestamp.iloc[0], group.timestamp.iloc[-1]] == [manifest[block]["first"], manifest[block]["last"]]
            score = summarize(group)
            mask = ((metrics.algorithm == algorithm) & (metrics.case == case) &
                    (metrics.seed == seed) & (metrics.block == block))
            row = metrics.loc[mask, list(score)]
            assert len(row) == 1
            np.testing.assert_allclose(row.to_numpy()[0], list(score.values()), atol=2e-7, rtol=1e-10)
        checks["evaluation_hours"] += len(frame)
        checks["maximum_balance_error_kwh"] = max(checks["maximum_balance_error_kwh"], frame.balance_kwh.abs().max())
        checks["maximum_eq13_error_kg"] = max(checks["maximum_eq13_error_kg"], (frame.H_prod - hydrogen(frame.P_total)).abs().max())
        checks["maximum_reward_error"] = max(checks["maximum_reward_error"], (frame.reward - expected_reward).abs().max())
        checks["negative_eq13_hours"] += int((frame.H_prod < 0).sum())
    return pd.concat(curves, ignore_index=True), cases, checks


def table(columns, rows):
    headings = "".join(f'<th scope="col">{escape(header)}</th>' for header in columns)
    body = "".join("<tr>" + "".join(f"<{tag}{scope}>{escape(str(value))}</{tag}>"
                                   for tag, scope, value in [("th", ' scope="row"', row[0])] +
                                   [("td", "", item) for item in row[1:]]) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>'


def chart(name, alt, caption):
    return f'<figure><img src="图表/{name}.png" alt="{alt}"><figcaption>{caption}</figcaption></figure>'


def display_report(cfg, test, training, curves, forecast, audit_result):
    algorithms = test[test.case == "III"].groupby("algorithm").mean(numeric_only=True)
    ppo = test[test.algorithm == "PPO"].groupby("case").mean(numeric_only=True)
    final_curves = curves.groupby(["algorithm", "seed"]).tail(10).groupby("algorithm").reward.mean()
    times = training[training.case == "III"].groupby("algorithm").training_seconds.mean()
    reward_order = algorithms.loc[list(ALGORITHMS), "common_reward"].sort_values(ascending=False)
    winner, runner_up = reward_order.index[:2]
    gap = reward_order.iloc[0] - reward_order.iloc[1]
    max_profit_case = ppo.profit_krw.idxmax()
    max_hydrogen_case = ppo.hydrogen_eq13_kg.idxmax()
    max_objective_case = ppo.reward.idxmax()
    seed_test = test.groupby(["algorithm", "case", "seed"], as_index=False).mean(numeric_only=True)
    seed_sd = seed_test[seed_test.case == "III"].groupby("algorithm").common_reward.std()
    forecast_stats = forecast.groupby("history_hours").lstm_mae_kw.agg(["mean", "min", "max"])
    top_history = int(forecast_stats["mean"].idxmin())
    tracking_hours = int((pd.read_csv(MAIN / "data" / "train.csv").h2_demand_kw > 0).sum())
    loads = algorithms.loc[list(ALGORITHMS), "load_kwh"]
    zero_load = [name for name, value in loads.items() if value < 1e-8]
    if len(zero_load) == len(ALGORITHMS):
        takeaway = "三种算法在所有测试片段都把电解槽输入降到 0 kWh。有需求时的达标率均为 0%，式 (13) 的截距仍产生每 720 h 共 72.72 kg 的计算值。"
    elif zero_load:
        takeaway = f"{'、'.join(zero_load)} 在所有测试片段把电解槽输入降到 0 kWh，式 (13) 的截距仍产生每 720 h 共 72.72 kg 的计算值。其他算法的输入量和达标率见下表。"
    else:
        takeaway = "训练优化了按式 (13)–(19) 实现的奖励。下表将累计奖励与电解槽输入、需求达标率并列，便于判断奖励对应的实际动作。"
    rows = []
    for name in (*ALGORITHMS, "Rule"):
        stat = algorithms.loc[name]
        spread = f" ± {seed_sd[name]:.1f}" if name != "Rule" else ""
        rows.append(("按需规则" if name == "Rule" else name, f"{stat.common_reward:,.1f}{spread}",
                     f"{stat.profit_krw / 1e6:,.2f}", f"{stat.load_kwh:,.1f}",
                     f"{stat.hydrogen_eq13_kg:,.2f}", f"{stat.active_tracking_rate:.1%}",
                     f"{stat.active_tracking_mae_kwh:,.1f}", f"{stat.negative_hydrogen_hours:,.1f}"))
    algorithm_table = table(("策略", "统一奖励", "式 (16) 净利（百万 KRW）", "电解槽输入（kWh）", "式 (13) 输出（kg）",
                             "有需求时达标率", "有需求时 MAE（kWh）", "负产氢小时"), rows)
    training_table = table(("算法", "末 10 回合奖励均值", "单次训练用时均值（s）", "每次环境步"),
                           [(name, f"{final_curves[name]:,.1f}", f"{times[name]:,.1f}", f"{cfg['timesteps']:,}")
                            for name in ALGORITHMS])
    case_names = {"Base": "R1", "I": "R1 + R3", "II": "R1 + R3 + R4", "III": "R1 + R2 + R3 + R4"}
    scenario_table = table(("场景", "训练启用项", "自身奖励", "统一奖励", "式 (16) 净利（百万 KRW）", "式 (13) 输出（kg）",
                            "有需求时达标率"),
                           [(case, case_names[case], f"{row.reward:,.1f}", f"{row.common_reward:,.1f}",
                             f"{row.profit_krw / 1e6:,.2f}", f"{row.hydrogen_eq13_kg:,.2f}", f"{row.active_tracking_rate:.1%}")
                            for case, row in ppo.reindex(case_names).iterrows()])
    forecast_table = table(("历史长度（h）", "R3 MAE 均值（kW）", "R3 三个种子的范围（kW）", "论文 Fig. 5 MAE"),
                           [(idx, f"{row['mean']:.1f}", f"{row['min']:.1f}–{row['max']:.1f}", original)
                            for (idx, row), original in zip(forecast_stats.iterrows(), (21.7, 18.5, 17.8, 17.4))])
    forecast_baseline = forecast.seasonal_mae_kw.mean()
    ppo_row = algorithms.loc["PPO"]
    rule_row = algorithms.loc["Rule"]
    case_ranking = f"R3 中自身奖励最高的是 {max_objective_case}，式 (16) 账面净利最高的是 {max_profit_case}。"
    if ppo.hydrogen_eq13_kg.nunique() == 1:
        case_ranking += "四个场景的式 (13) 计算值相同。"
    else:
        case_ranking += f"式 (13) 累计计算值最高的是 {max_hydrogen_case}。"
    css = """
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: #f3f7f5; color: #203430; font: 16px/1.72 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif; }
main { width: min(1100px, 100% - 48px); margin: auto; }
header { background: #113b34; color: white; padding: 42px 0 32px; border-bottom: 5px solid #6eb29e; }
header p { margin: .5em 0; color: #d5ebe3; }
h1, h2 { line-height: 1.3; margin: 0; font-weight: 750; }
h1 { font-size: clamp(32px, 6vw, 50px); }
h2 { font-size: 27px; margin-bottom: 14px; }
nav { display: flex; flex-wrap: wrap; gap: 10px 23px; margin-top: 22px; }
nav a { color: #d5ebe3; }
a { color: #115f54; text-underline-offset: .2em; }
a:hover { color: #187d6e; }
.section { background: white; border: 1px solid #d9e6e1; padding: clamp(18px, 4vw, 34px); margin: 24px 0; border-radius: 10px; }
.section p:last-child { margin-bottom: 0; }
.summary { font-size: 19px; font-weight: 650; margin: 0 0 18px; }
.kpis { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
.kpi { background: #ecf5f1; border-left: 4px solid #6eb29e; padding: 12px 16px; }
.kpi strong { display: block; font-size: 27px; color: #12554b; }
.note, figcaption { color: #415954; font-size: 14px; }
.table-wrap { overflow: auto; margin: 12px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td { padding: 10px 9px; border-bottom: 1px solid #e3ece8; text-align: right; vertical-align: middle; }
tbody th, td { white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead { background: #e5f1ec; color: #17453d; }
tbody tr:nth-child(even) { background: #f5f9f7; }
figure { margin: 22px 0 6px; }
figure img { display: block; width: 100%; height: auto; margin: auto; }
figcaption { margin-top: 8px; }
footer { padding: 4px 0 32px; }
.links { display: flex; gap: 8px 20px; flex-wrap: wrap; }
@media (max-width: 650px) {
  main { width: calc(100% - 24px); }
  .kpis { grid-template-columns: 1fr; }
  .kpi strong { display: inline-block; margin-right: 12px; }
  table { min-width: 575px; }
}
@media print {
  body { background: white; }
  header { background: white; color: #113b34; padding-top: 13px; }
  header p { color: #203430; }
  main { width: 100%; }
  figure, tr { break-inside: avoid; }
  nav { display: none; }
  .table-wrap { overflow: visible; }
}
"""
    report = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>R3 绿氢调度复现 · 训练结果</title><style>{css}</style></head><body>
<header><main><h1>R3 绿氢调度复现</h1><p>Yang 等（2026） · 印刷公式与十维观测下的训练和测试</p>
<nav aria-label="报告目录"><a href="#comparison">测试对照</a><a href="#learning">训练曲线</a><a href="#equation">产氢公式</a><a href="#dispatch">72 小时调度</a><a href="#cases">奖励场景</a><a href="#pv">光伏预测</a></nav></main></header>
<main>
<section class="section" aria-label="结果摘要"><p class="summary">{takeaway}</p>
<div class="kpis"><div class="kpi"><strong>{audit_result['runs']}</strong>次独立训练</div><div class="kpi"><strong>{cfg['timesteps']:,}</strong>每次环境步</div><div class="kpi"><strong>3 × 720 h</strong>每个策略冻结测试</div></div>
<p class="note">2023 年 6 月训练，7、8、9 月各取 720 h 测试。三算法使用 Case III 和种子 0、42、123。站点原始记录依论文说明需向作者索取，本次使用 PVGIS、KPX 和公开图形引导的代理序列。</p></section>

<section class="section" id="comparison"><h2>冻结策略测试对照</h2>{algorithm_table}
<p>{winner} 与 {runner_up} 的统一奖励均值分别为 {reward_order.iloc[0]:,.3f} 和 {reward_order.iloc[1]:,.3f}，相差 {gap:,.3f}。按需规则在每个测试块准确供给需求，对应 {rule_row.negative_hydrogen_hours:g} 个负产氢计算小时和 {rule_row.hydrogen_eq13_kg:,.2f} kg 的式 (13) 累计值。每块有 {tracking_hours} h 正需求，达标条件为误差至多为当时需求的 10%。</p>
<p class="note">三算法以每个种子的三个测试块平均值汇总，统一奖励的 ± 为三个种子均值之间的样本标准差。按需规则为确定性策略。净利严格保留式 (16) 与有符号 P<sub>grid</sub>，PPO 平均每块的上网购价记账项为 {ppo_row.export_buy_price_credit_krw / 1e6:,.2f} 百万 KRW。</p></section>

<section class="section" id="learning"><h2>三算法学习曲线</h2>{chart('三算法学习曲线','PPO、SAC、A2C 每个种子的原始回合奖励和十回合移动平均','左图每条细线为一个种子。右图实线为三个种子的 10 回合移动均值，色带为种子范围。')}
{training_table}<p class="note">每次完成 {audit_result['episodes_per_run']} 个整回合，剩余 96 步进入训练但无法构成完整回合。论文图 7 的 100 回合移动均线及百万回合横轴与本实验预算不同。时长为 CPU 上并行训练任务的实测墙钟时间。</p></section>

<section class="section" id="equation"><h2>式 (13) 如何改变学习目标</h2><p><strong>H<sub>prod</sub> = 0.046P − 0.0003P² − 10⁻⁹P⁴ + 0.101</strong>，P 为电解槽该小时输入电能。</p>
{chart('式13产氢曲线','式 13 在 145.402 kWh 附近越过零点，500 kWh 输出负 114.399 kg','非负输入下的峰值约 1.832 kg，出现在约 73.97 kWh。超过 145.40 kWh 后计算结果持续为负。论文图 2 的拟合曲线在高输入区仍为正。')}
<p>原式输出同时进入第七维观测、式 (16) 中的氢销售项和式 (17)。在当前代理数据中，式 (17) 的直接数值比较开启比例为 {algorithms.price_gate_rate.mean():.0%}。需求较高时，按原式产氢会带来负的氢收入和 R2。零负荷则留下正截距，并可将剩余光伏上网。</p></section>

<section class="section" id="dispatch"><h2>72 小时调度剖面</h2>
{chart('72小时调度剖面','2023 年 8 月测试块 72 小时的电解槽输入、需求、产氢计算值与 PPO 的来源能流','为方便对照论文 Fig. 9–11，固定使用 8 月块内第 480–551 小时。三算法统一展示种子 42。')}
<p class="note">图中能量按小时统计。SOC 由式 (7)–(9) 的余缺更新，因此 SOC 变化和按实际 ESS 充放电量推算的变化存在偏差。所有策略的逐小时轨迹均记录该差值。</p></section>

<section class="section" id="cases"><h2>PPO 四种奖励场景</h2>{scenario_table}
<p>{case_ranking} 论文表 6 的 Case III 账面净利与总奖励最高，Case II 产氢最高。</p>
<p class="note">自身奖励随启用项不同而变化。统一奖励为将四项全部开启后重新评分，固定使用同一组缩放系数。论文的归一化细节、累计时段与原始站点数据需进一步核实。</p></section>

<section class="section" id="pv"><h2>光伏 LSTM 验证</h2>{forecast_table}
{chart('光伏预测验证','四种历史长度的 LSTM 独立验证 MAE 及一个 48 小时预测例子','每种历史长度包含 3 个种子。误差在 7 月的 15 个 48 h 预测窗口计算。')}
<p>代理数据上的最低 LSTM 平均 MAE 来自 {top_history} h 历史，为 {forecast_stats.loc[top_history, 'mean']:.1f} kW。昨日同期基线为 {forecast_baseline:.1f} kW。DRL 的 PV 观测使用当期代理 PV。论文给出预测任务的参数，未给出预测值与十维状态的接入关系。</p></section>

<section class="section"><h2>复现边界与可追溯文件</h2>
<p>十维观测按论文顺序为 PV、ESS、电网、总输入、制氢用电需求、SOC、式 (13) 产氢值、购电价、售电价、售氢价。决策前的外生量取当期值，ESS、电网、总输入、产氢取最近已完成的一步。动作映射、归一化常数、设备上限和代理数据参数见 R3 说明。</p>
<p>已逐条核对 {audit_result['evaluation_hours']:,} 个训练块和测试块评估小时的式 (13)、能量平衡、四项奖励和累计指标。最大逐步能量平衡误差为 {audit_result['maximum_balance_error_kwh']:.2g} kWh。另重新加载全部模型，逐条复算 8 月测试块的首日轨迹。</p>
<div class="links"><a href="README.md">R3 实现说明</a><a href="论文依据.md">原论文逐项出处</a><a href="https://doi.org/10.1016/j.segan.2025.102075">论文 DOI</a><a href="results/main/metrics.csv">逐种子与月份指标 CSV</a><a href="results/main/training.csv">训练时长 CSV</a><a href="results/main/audit.json">校验结果</a><a href="results/forecast/summary.csv">LSTM 指标 CSV</a></div></section>
<footer class="note">数据年份为 2023。测试窗口和随机种子详情见实验配置与数据清单。</footer>
</main></body></html>
"""
    (ROOT / "结果报告.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    CHARTS.mkdir(exist_ok=True)
    set_plot_style()
    cfg = json.loads((MAIN / "config.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(MAIN / "metrics.csv")
    training = pd.read_csv(MAIN / "training.csv")
    forecast = pd.read_csv(FORECAST / "summary.csv")
    curves, dispatch, checks = audit(cfg, metrics, training)
    write_json(MAIN / "audit.json", checks)
    curves.to_csv(MAIN / "learning_curves.csv", index=False)
    plot_equation(cfg["plant_max_kwh"])
    plot_learning(curves)
    plot_dispatch(dispatch)
    plot_forecast(forecast, pd.read_csv(FORECAST / "predictions.csv"))
    test = metrics[metrics.block != "train"]
    test.groupby(["algorithm", "case"]).mean(numeric_only=True).drop(columns="seed").to_csv(MAIN / "test_means.csv")
    display_report(cfg, test, training, curves, forecast, checks)
