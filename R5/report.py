"""Render auditable Chinese figures, analysis notes and the offline report."""
from __future__ import annotations

from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from analyze import METHODS, NEW
from data import ROOT, load_blocks, read_json
from experiment import RESULTS, tag


CHARTS = ROOT/"图表"
ALGOS = ("PPO","SAC","A2C")
COLORS = ("#126859","#3461ad","#ab5a31","#84668f","#698552","#536b77")
CASH = 1_000_000
VARIANTS = {"soft1":"软1", "soft2":"软2", "soft_pv_service":"软2·光伏服务",
            "hard_legacy":"硬约束·旧奖励","econ_base":"基本十维","econ_mask_prices":"遮蔽当期价格",
            "econ_time":"增加时间","econ_schedule":"增加需求计划","econ_pv":"增加光伏预测",
            "econ_forecast":"增加电价预测"}


def style():
    fonts = (Path("C:/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    for file in fonts:
        if file.is_file():
            font_manager.fontManager.addfont(file)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=file).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#bbcfc8","axes.titleweight":"bold","axes.axisbelow":True,
                         "axes.labelcolor":"#264640","text.color":"#203832","grid.color":"#dfece8",
                         "legend.frameon":False,"font.size":10.3})


def save(fig, name):
    fig.savefig(CHARTS/f"{name}.png",dpi=150,bbox_inches="tight",pad_inches=.16)
    plt.close(fig)


def historical_plot(history, summary, steps, extended):
    prior = history.set_index(["variant","algorithm"])
    recent = summary[summary.region.eq("history")].set_index(["algorithm","variant","steps"])
    rows = [prior.loc[("R3","PPO")],prior.loc[("R4.5","PPO")],prior.loc[("budget_tracking_x4","PPO")],
            recent.loc[("PPO","soft1",steps)],recent.loc[("PPO","soft2",extended)],
            recent.loc[("PPO","econ_forecast",steps)]]
    names = ("R3 PPO","R4.5 PPO","R4 权重2\n98,304步","R5.0 软1","R5.1 软2\n98,304步","R5.4 硬")
    fig, axes = plt.subplots(1,2,figsize=(11,3.5),layout="constrained")
    for ax,metric,mult,title in zip(axes,("active_mae_kwh","tracking_rate"),(1,100),("需求 MAE（kWh）","正需求达标率（%）")):
        ax.bar(names,[r[metric]*mult for r in rows],color=["#8c9e9b"]*3+[COLORS[0]]*3)
        ax.set(title=title)
        ax.grid(axis="y")
    save(fig,"历史复现对照")


def learning_plot(curves, steps):
    fig, ax = plt.subplots(figsize=(9.3,3.7),layout="constrained")
    target = curves[curves.variant.eq("econ_forecast") & curves.steps.eq(steps)]
    for a,color in zip(ALGOS,COLORS):
        g = target[target.algorithm.eq(a)].groupby("episode").moving10.agg(["mean","min","max"])
        ax.plot(g.index,g["mean"],color=color,lw=2,label=a)
        ax.fill_between(g.index,g["min"],g["max"],color=color,alpha=.16)
    ax.set(title="同一硬需求经济目标 · 10 回合移动均值",xlabel="训练回合（每回合 720 h）",
           ylabel="归一化的储能增量收益")
    ax.legend()
    ax.grid(axis="y")
    save(fig,"三算法学习曲线")


def traces(steps):
    window = ("october",480,551)
    def load(path):
        f = pd.read_csv(path)
        return f[f.block.eq(window[0]) & f.hour.between(window[1],window[2])]
    soft = load(RESULTS/tag("PPO","soft1",42,steps)/"dispatch.csv.gz")
    learned = load(RESULTS/tag("PPO","econ_forecast",42,steps)/"dispatch.csv.gz")
    mpc = load(RESULTS/"traditional"/"mpc_october.csv.gz")
    greedy = load(RESULTS/"traditional"/"demand_rule_october.csv.gz")
    fig, axes = plt.subplots(4,1,figsize=(11,9.7),sharex=True,layout="constrained")
    axes[0].plot(mpc.hour,mpc.P_h2,ls="--",color=COLORS[5],lw=1.7,label="需求／硬约束实际")
    axes[0].plot(soft.hour,soft.P_total,color=COLORS[2],label="R5.0 PPO 软1")
    axes[0].set(title="需求与实际电解槽输入",ylabel="kWh")
    groups = ((mpc,"MPC",COLORS[1]),(learned,"PPO 预测",COLORS[0]),(greedy,"贪心规则",COLORS[2]))
    for f,label,color in groups:
        axes[1].plot(f.hour,f.SOC*100,label=label,color=color)
        axes[2].plot(f.hour,f.P_ess,label=label,color=color)
    axes[1].set(title="储能库存",ylabel="SOC（%）",ylim=(15,85))
    axes[2].axhline(0,color=COLORS[5],lw=.8)
    axes[2].set(title="储能功率方向（正放、负充）",ylabel="kWh")
    for col,label,color in (("P_pv","光伏出力",COLORS[2]),("pv_to_load_kwh","直供电解槽",COLORS[0]),
                            ("P_deficit","购电",COLORS[1]),("P_surplus","上网",COLORS[3])):
        axes[3].plot(mpc.hour,mpc[col],label=label,color=color)
    axes[3].set(title="同一 MPC 轨迹的能量分配",ylabel="kWh",xlabel="10 月块内小时序号（固定 480–551）")
    for ax in axes:
        ax.legend(loc="upper right",ncol=4)
        ax.grid(axis="y")
    save(fig,"72小时调度与能量分配")

    fig,axes = plt.subplots(2,2,figsize=(10.7,5.2),sharex=True,layout="constrained")
    for ax,(col,title) in zip(axes.flat,(("training_profit","现金流项"),("training_hydrogen","产氢项"),
                                          ("training_renewable","光伏项"),("training_tracking","需求惩罚"))):
        ax.plot(soft.hour,soft[col],color=COLORS[0])
        ax.set(title=title,ylabel="归一化得分")
        ax.grid(axis="y")
    axes[1,0].set_xlabel("10 月块内小时序号")
    axes[1,1].set_xlabel("10 月块内小时序号")
    save(fig,"软约束奖励分项")


def action_plots():
    scan = pd.read_csv(RESULTS/"action_reward_scan.csv")
    fig,axes = plt.subplots(2,3,figsize=(12,5.5),sharex=True,layout="constrained")
    for ax,(name,frame) in zip(axes.flat,scan.groupby("scenario",sort=False)):
        ax.axvline(frame.demand_kwh.iloc[0],ls=":",color=COLORS[5],label="需求")
        for col,label,color in zip(("soft1","soft2","soft_pv_service"),("权重1","权重2","权重2·光伏服务"),COLORS):
            ax.plot(frame.load_kwh,frame[col],label=label,color=color,lw=1.65)
        ax.set(title=name,ylabel="每步训练奖励")
        ax.grid(axis="y")
    axes[0,0].legend(fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("电解槽输入（kWh）")
    save(fig,"电解槽动作奖励扫描")
    scan = pd.read_csv(RESULTS/"battery_reward_scan.csv")
    fig,ax=plt.subplots(figsize=(9.4,3.7),layout="constrained")
    for (name,frame),color in zip(scan.groupby("scenario",sort=False),COLORS):
        ax.plot(frame.fraction,frame.economic_scaled,label=name,color=color)
    ax.axhline(0,color=COLORS[5],lw=.8)
    ax.set(title="固定需求下的 ESS 动作与单步增量奖励",xlabel="储能候选使用比例",ylabel="增量收益／训练尺度")
    ax.legend(ncol=3,fontsize=8.5)
    ax.grid(axis="y")
    save(fig,"储能动作奖励扫描")


def economic_plot(arms):
    labels = list(arms)
    values = np.array([arms[k].battery_adjusted_cash/1000 for k in labels])
    sd = np.array([arms[k].battery_adjusted_cash_sd/1000 for k in labels])
    fig,(left,right) = plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={"width_ratios":[1.4,1]},layout="constrained")
    for ax, mask, title in ((left,np.ones(len(values),dtype=bool),"全部方法"),
                            (right,(values>=-10)&(np.abs(values)<50),"接近无储能的结果（放大）")):
        names = [n for n,show in zip(labels,mask) if show]
        ax.barh(names,values[mask],xerr=np.nan_to_num(sd[mask]),color=[COLORS[0] if v>=0 else COLORS[2] for v in values[mask]],alpha=.85)
        ax.axvline(0,color=COLORS[5],lw=.9)
        ax.set(title=title,xlabel="相对无储能的库存调整收益（千 KRW／720 h）")
        ax.grid(axis="x")
        ax.invert_yaxis()
    save(fig,"经济性对照")


def pareto(soft, hard):
    fig,ax=plt.subplots(figsize=(9.4,4.3),layout="constrained")
    for idx,(label,row) in enumerate(soft.items()):
        ax.scatter(row.active_mae_kwh,row.profit_adjusted_krw/CASH,color=COLORS[idx%len(COLORS)],s=45,label=label)
    ax.scatter(hard.active_mae_kwh,hard.profit_adjusted_krw/CASH,marker="D",color="#3b555e",s=52,label="无储能硬需求")
    ax.set(title="新月份 · 软约束的样本权衡与硬约束参照",xlabel="正需求小时 MAE（kWh）",
           ylabel="库存调整后的代理运行收益（百万 KRW）")
    ax.legend(ncol=3,fontsize=8.5)
    ax.grid()
    save(fig,"需求与收益权衡")


def formatter(headers, rows, markup=True):
    if not markup:
        items = [headers,["---"]*len(headers),*rows]
        return "\n".join("| "+" | ".join(str(x) for x in row)+" |" for row in items)
    head = "".join(f"<th scope='col'>{escape(str(x))}</th>" for x in headers)
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(x))}</td>" for x in row[1:])
        body.append(f"<tr><th scope='row'>{escape(str(row[0]))}</th>{cells}</tr>")
    return "<div class='table-wrap'><table><thead><tr>"+head+"</tr></thead><tbody>"+"".join(body)+"</tbody></table></div>"


def graph(name, caption):
    return f"<figure><img src='图表/{name}.png' alt='{name}'><figcaption>{caption}</figcaption></figure>"


def render():
    cfg,design,_ = load_blocks()
    steps, ext = cfg["timesteps"],design["extended_steps"]
    summary = pd.read_csv(RESULTS/"summary.csv")
    history = pd.read_csv(RESULTS/"history_r3_r4.csv")
    curves = pd.read_csv(RESULTS/"learning_curves.csv")
    train = pd.read_csv(RESULTS/"training.csv")
    timing = pd.read_csv(RESULTS/"serial_inference.csv").groupby("algorithm").p50_us.mean()
    rec = pd.read_csv(RESULTS/"rec_sensitivity"/"metrics.csv").groupby("algorithm").mean(numeric_only=True)
    verify = read_json(RESULTS/"verification.json")
    main = summary[summary.region.eq("new")].set_index(["algorithm","variant","steps"])
    base = {label:main.loc[(method,"hard",0)] for method,label in METHODS.items()}
    rl = {a+" · 24,576":main.loc[(a,"econ_forecast",steps)] for a in ALGOS}
    rl["PPO 预测 · 98,304"] = main.loc[("PPO","econ_forecast",ext)]
    rl["PPO 十维 · 98,304"] = main.loc[("PPO","econ_base",ext)]
    arms = {**base,**rl}
    online = {name:row for name,row in arms.items() if name != METHODS["lp_oracle"]}
    best_online = max(online,key=lambda k:online[k].profit_adjusted_krw)
    best_rl = max(rl,key=lambda k:rl[k].profit_adjusted_krw)
    oracle = base[METHODS["lp_oracle"]]
    nostore = base[METHODS["no_storage"]]
    greedy = base[METHODS["demand_rule"]]
    mpc = base[METHODS["mpc"]]
    forecast_rl = main.loc[("PPO","econ_forecast",steps)]
    hard_base = main.loc[("PPO","econ_base",steps)]
    hard_legacy = main.loc[("PPO","hard_legacy",steps)]
    late_forecast = main.loc[("PPO","econ_forecast",ext)]
    late_base = main.loc[("PPO","econ_base",ext)]
    soft = {VARIANTS[v]:main.loc[("PPO",v,steps)] for v in ("soft1","soft2","soft_pv_service")}
    soft.update({VARIANTS[v]+"·长训":main.loc[("PPO",v,ext)] for v in ("soft2","soft_pv_service")})
    soft_best = max(soft,key=lambda k:soft[k].tracking_rate)
    convergence = train[train.steps.eq(steps)&train.variant.eq("econ_forecast")].groupby("algorithm").mean(numeric_only=True)
    hard_rows = []
    for name,row in arms.items():
        spread = f" ± {row.battery_adjusted_cash_sd/1000:.2f}" if pd.notna(row.battery_adjusted_cash_sd) else ""
        hard_rows.append([name,f"{row.tracking_rate:.1%}",f"{row.profit_adjusted_krw/CASH:.3f}",
                          f"{row.battery_adjusted_cash/1000:+.2f}{spread}",f"{row.gap_to_oracle_krw/1000:.2f}",
                          f"{row.grid_buy_kwh/1000:.2f}",f"{row.grid_sell_kwh/1000:.2f}",f"{row.soc_end:.1%}"])
    hard_headers = ["策略","达标率","调整收益（百万 KRW）","储能增量（千 KRW）","距上界（千 KRW）",
                    "购电（MWh）","售电（MWh）","期末 SOC"]
    soft_rows = [[name,f"{r.active_mae_kwh:.1f}",f"{r.active_rmse_kwh:.1f}",f"{r.tracking_rate:.1%}",
                  f"{r.coverage:.1%}",f"{r.shortfall_kg:.1f}",f"{r.excess_kg:.1f}",f"{r.off_demand_kwh/1000:.2f}",
                  f"{r.profit_adjusted_krw/CASH:.2f}"] for name,r in soft.items()]
    soft_headers = ["PPO 软约束","MAE（kWh）","RMSE（kWh）","达标率","覆盖率","不足（kg）","超产（kg）",
                    "无需求用电（MWh）","调整收益（百万 KRW）"]
    ablations = ("hard_legacy","econ_base","econ_mask_prices","econ_time","econ_schedule","econ_pv","econ_forecast")
    ablation_rows = []
    for name in ablations:
        row = main.loc[("PPO",name,steps)]
        n = train[(train.algorithm=="PPO") & train.variant.eq(name) & train.steps.eq(steps)].observation_dim.iloc[0]
        ablation_rows.append([VARIANTS[name],n,f"{row.battery_adjusted_cash/1000:+.2f} ± {row.battery_adjusted_cash_sd/1000:.2f}",
                              f"{row.common_reward:.2f}",f"{row.equivalent_usable_cycles:.2f}"])
    ablation_headers = ["PPO 对照","观测维数","储能增量（千 KRW）","公共评价","等效循环数"]
    speed_rows = [[name,f"{convergence.loc[name,'elapsed_seconds']:.1f}",f"{convergence.loc[name,'gradient_batches']:,.0f}",
                   f"{convergence.loc[name,'policy_parameters']:,.0f}",f"{convergence.loc[name,'episode_95pct_increase']:.1f}",
                   f"{timing[name]:.1f}"] for name in ALGOS]
    speed_rows += [[METHODS[name],"—","—","—","—",f"{timing[name]:.1f}"] for name in ("demand_rule","price_rule","mpc","lp_oracle")]
    speed_headers = ["策略","训练（s）","梯度批次","策略参数","达到95%增幅（回合）","串行单步中位数（μs）"]
    stress_rows = []
    measured = ("stress_price","stress_h2","stress_pv","stress_demand")
    stress_titles = ("SMP 波动×2","氢售价×0.6","光伏×0.65","需求延迟3小时")
    for block,label in zip(measured,stress_titles):
        reg = summary[summary.region.eq(block)].set_index(["algorithm","variant","steps"])
        select = (("lp_oracle","hard",0),("mpc","hard",0),("price_rule","hard",0),("PPO","econ_forecast",steps))
        stress_rows.append([label,*[f"{reg.loc[k,'battery_adjusted_cash']/1000:+.2f}" for k in select]])
    stress_rows.append(["探索性 REC=0",*[f"{rec.loc[k,'battery_adjusted_cash']/1000:+.2f}" for k in ("lp_oracle","mpc","price_rule","PPO")]])
    stress_headers = ["压力场景","完美预测 LP","因果 MPC","分位数价格规则","PPO 预测"]
    forecast_errors = pd.read_csv(RESULTS/"forecast_errors.csv")
    forecast_mae = forecast_errors[forecast_errors.block.isin(NEW)].pv_ae_kwh.mean()
    accounting = (f"新测试月的完美预测储能价值只有 {oracle.battery_adjusted_cash/1000:.2f} 千 KRW／720 h，"
                  f"占无储能总运行收益的 {100*oracle.battery_adjusted_cash/nostore.profit_adjusted_krw:.4f}%。"
                  f"LP 平均仅从期初库存放出 {oracle.discharge_kwh:.1f} kWh，充电量为 {oracle.charge_kwh:.1f} kWh。"
                  f"贪心储能将购电由 {nostore.grid_buy_kwh/1000:.2f} 降到 {greedy.grid_buy_kwh/1000:.2f} MWh，"
                  f"库存调整收益却较无储能减少 {-greedy.battery_adjusted_cash/CASH:.3f} 百万 KRW。")
    hard_takeaway = (f"10–11 月所有硬约束控制均逐小时满足需求。在线最高的样本均值来自{best_online}。"
                     f"强化学习中收益最高的 {best_rl} 在新月份未使用储能，收益与无储能相同，"
                     f"比价格规则少 {(online[best_online].profit_adjusted_krw-rl[best_rl].profit_adjusted_krw)/1000:.2f} 千 KRW／720 h。")
    predict_takeaway = (f"24,576 步时，PPO 的完整预测分支储能增量为 {forecast_rl.battery_adjusted_cash/1000:+.2f} 千 KRW，"
                        f"基本十维分支为 {hard_base.battery_adjusted_cash/1000:+.2f} 千 KRW。"
                        f"新月份上一日光伏预测 MAE 约 {forecast_mae:.1f} kWh，按 1、6、12、23 小时四档领先时距汇总。")
    trade_takeaway = (f"软约束 PPO 中，{soft_best} 的正需求达标率最高（{soft[soft_best].tracking_rate:.1%}）。"
                      "软约束账面收入按所有产氢均可出售计算，因此需要结合未交付与超产，硬约束排行先检查逐小时可行性。")
    trade_lessons = ("库存补偿让耗用期初电量和保留期末电量的策略使用同一估价。购电减少也可能失去含 REC 的上网价值。"
                     "当售电价高于未来购价乘 0.9025，使用光伏充电再放电会减少交易收益。"
                     "在硬需求和可行域固定时，额外氢收入对储能动作是常数。")

    style()
    CHARTS.mkdir(exist_ok=True)
    historical_plot(history,summary,steps,ext)
    learning_plot(curves,steps)
    traces(steps)
    action_plots()
    economic_plot(arms)
    pareto(soft,nostore)
    docs = dict(hard=formatter(hard_headers,hard_rows),soft=formatter(soft_headers,soft_rows),
                ablation=formatter(ablation_headers,ablation_rows),speed=formatter(speed_headers,speed_rows),
                stress=formatter(stress_headers,stress_rows))
    # Keep the HTML offline and share chart assets with the Markdown analysis.
    report = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R5 · 绿氢经济调度</title><style>
* {{box-sizing:border-box}} body {{margin:0;background:#f1f6f4;color:#203832;font:16px/1.75 "Microsoft YaHei",sans-serif}}
.wrap {{width:min(1160px,100% - 44px);margin:auto}} header {{padding:44px 0 29px;background:#143d35;color:#fff;border-bottom:4px solid #88c5ad}}
h1,h2 {{line-height:1.3;margin:0}} h1 {{font-size:clamp(32px,6vw,48px)}} h2 {{font-size:26px;margin-bottom:15px}} header p {{color:#d6ede4}}
nav,.links {{display:flex;flex-wrap:wrap;gap:9px 19px}} nav a {{color:#d6ede4}} a {{color:#125d50;text-underline-offset:.22em}}
section {{background:#fff;border:1px solid #d7e6e0;border-radius:10px;margin:24px 0;padding:clamp(18px,4vw,34px)}}
.lead {{font-size:20px;font-weight:650;margin-top:0}} .small,figcaption {{font-size:14px;color:#48645e}}
.table-wrap {{overflow:auto;margin:10px 0 15px}} table {{width:100%;border-collapse:collapse;font-size:14px}}
th,td {{padding:9px 8px;border-bottom:1px solid #e0ece7;text-align:right}} td {{white-space:nowrap}}
th:first-child,td:first-child {{text-align:left}} thead {{background:#e3f0ea;color:#18493c}} tbody tr:nth-child(even) {{background:#f5f9f7}}
figure {{margin:21px 0}} figure img {{display:block;width:100%;height:auto}}
@media(max-width:680px) {{.wrap {{width:calc(100% - 24px)}} table {{min-width:670px}}}}
@media print {{body {{background:#fff}} header {{background:#fff;color:#103c32}} header p {{color:#294e44}} nav {{display:none}} figure,tr {{break-inside:avoid}}}}
</style></head><body>
<header><div class="wrap"><h1>R5 绿氢经济调度</h1><p>在共同需求、储能可行域和库存估值下比较规则、线性规划和强化学习</p>
<nav><a href="#hard">经济性</a><a href="#soft">软硬约束</a><a href="#forecast">观测消融</a><a href="#stress">压力测试</a><a href="#history">历史复现</a><a href="#files">数据与核验</a></nav></div></header>
<main class="wrap">
<section><p class="lead">{hard_takeaway}</p><p>{accounting}</p>
<p class="small">训练用 2023 年 6 月，7 月用于验证扩展，8–9 月是历史可比块，10–11 月是新增代理测试。每个评估块 720 h，结果平均纳入三个学习种子。所有净值为代理运行收益。</p></section>
<section id="hard"><h2>硬需求下的公平经济比较</h2>{docs['hard']}
<p>资产调整为期末库存减初始库存，乘 {design['terminal_value_krw_per_stored_kwh']:.2f} KRW/kWh。储能增量以同输入无储能为零，± 为三种子的样本标准差。完美预测 LP 在同可行域读取未来真值。MPC 与完整观测 RL 共用因果 24 h 输入。</p>
{graph("经济性对照","库存调整后的储能收益差。右图放大接近无储能的方案，完整方法见左图。")}
{graph("72小时调度与能量分配","10 月固定第 480–551 小时，学习策略示例固定种子 42。")}
</section>
<section id="soft"><h2>需求软约束、奖励与训练预算</h2>{docs['soft']}<p>{trade_takeaway}</p>
{graph("电解槽动作奖励扫描","6 个状态采用训练价格分位数。储能比例固定为零，虚线为已知需求。")}
{graph("储能动作奖励扫描","负荷固定为需求，初始 SOC 50%，比较扰动前的典型输入。实际能流还受库存边界限幅。")}
{graph("软约束奖励分项","同一月同一窗口的旧权重 1 PPO 每小时奖励分解。")}
{graph("需求与收益权衡","点为新月份样本均值。软约束可产生超产收入，图用于描述误差与代理账面收益的权衡。")}
</section>
<section id="forecast"><h2>时间、价格、预测与算法</h2>{docs['ablation']}<p>{predict_takeaway}</p>
<p>采用经济奖励后，基本十维 PPO 的储能增量从 {hard_legacy.battery_adjusted_cash/1000:+.2f} 改善到 {hard_base.battery_adjusted_cash/1000:+.2f} 千 KRW／720 h。延长至 {ext:,} 步后，基本十维为 {late_base.battery_adjusted_cash/1000:+.2f}，完整预测为 {late_forecast.battery_adjusted_cash/1000:+.2f} 千 KRW。</p>
{graph("三算法学习曲线","三种算法同一硬需求经济训练目标。线为种子平均值，带为种子范围。")}
{docs['speed']}<p class="small">95% 增幅按 10 回合移动均值的首末差定义，表示参照区间内的变化速度。策略参数包括价值网络或 critic。梯度批次用 SB3 计数换算，PPO 每个 epoch 有 32 批。逐步计时在本机 CPU 对同一 10 月块串行测量。LP 的预求解时间单列在计时 CSV。</p></section>
<section id="stress"><h2>价格、光伏和需求压力测试</h2>{docs['stress']}
<p>单位为相对无储能的千 KRW／720 h。前四行每次只改变 10 月母本的一类输入；最后一行为探索性 REC 归零，并将首日预测售电价同步设为购电价。所有学习策略均冻结。</p></section>
<section id="history"><h2>从 R3、R4 到 R5</h2>{graph("历史复现对照","共同的 8–9 月数据。右端 100% 来自显式执行硬需求。")}
<p>论文用站点与仿真验证 PPO、SAC、A2C 和奖励场景。R5 延续可核对的容量、效率、状态和算法接口，用 52 kWh/kg 代理及传统优化新增经济对照。原文奖励与累计总量的口径见论文依据。</p></section>
<section id="files"><h2>核验及下一步</h2><p>{verify['rl_runs']} 次训练，{verify['traditional_runs']} 个主传统方法回放。检查 {verify['audited_rl_hours']:,} 个学习策略逐小时记录，每个保存模型重新加载回放首日。</p>
<p>优先获取现场逐时购售电合同、需求偏差成本和实测能耗，再用同时段因果气象预报与 MPC 对照。电网限额、实际需求弹性及电池退化可在数据支持时逐项加入。</p>
<div class="links"><a href="结果分析.md">详细结果分析</a><a href="R4审计报告.md">R4 审计</a><a href="论文依据.md">论文依据</a><a href="实验设计.md">实验设计</a><a href="results/summary.csv">汇总及标准差</a><a href="results/metrics.csv">逐种子与场景</a><a href="results/paired_changes.csv">匹配差值</a><a href="results/serial_inference.csv">串行计时</a><a href="results/verification.json">核验结果</a></div></section>
</main></body></html>"""
    (ROOT/"结果报告.html").write_text(report,encoding="utf-8")
    notes = f"""# R5 结果分析

{hard_takeaway}

{accounting}

## 硬约束与经济性

{formatter(hard_headers,hard_rows,False)}

{trade_lessons} 共同可行域下，完美未来 LP 对每个月和每个压力输入均形成上界。未来信息只在这个参考里可用；MPC 与完整预测策略按同一组已知过去数据预测。未经库存处理的收益、进口成本、出口收益、氢销售、循环和购售电量都在逐次表中。

## 软约束的控制变量

{formatter(soft_headers,soft_rows,False)}

{trade_takeaway} 6 类固定状态扫描中，在零需求且光伏富余的情景，权重 1 的奖励在 P=500 kWh 附近高于停机，权重 2 将该状态最优动作移回零。这个结果来自直接光伏奖与需求绝对误差斜率抵消，以及剩余的氢销售和产氢项。限制光伏分在已服务需求以内能去掉额外的光伏激励。固定动作回放和重新训练分别检验公式方向及策略能否学到。

R5.2 每小时直接采用已经观测的需求，因此消除了追踪误差；R5.3 在相同负荷和动作下改为经济目标。预算扩展只看 7 月各对照是否达标和与 MPC 的储能差额。软约束最优与预算变化可以用上表直接复核。硬约束从基本十维 PPO 到完整预测 PPO 的配对中，{predict_takeaway}

固定硬需求时，四项旧奖励中的产氢、光伏直供和需求误差对电池动作均为常数。改为经济增量奖励后，PPO 的储能增量从 {hard_legacy.battery_adjusted_cash/1000:+.2f} 改善到 {hard_base.battery_adjusted_cash/1000:+.2f} 千 KRW。进一步延长训练后，十维分支为 {late_base.battery_adjusted_cash/1000:+.2f}，完整预测为 {late_forecast.battery_adjusted_cash/1000:+.2f} 千 KRW。这些差异说明训练预算与奖励尺度确实影响经济行为，给定输入的完美预测上界则限定了任何控制方法的可获收益。

## 时间、观测和训练

{formatter(ablation_headers,ablation_rows,False)}

{formatter(speed_headers,speed_rows,False)}

模板学习率、折扣和网络宽度继承 R4。新增观测会增加第一层参数。离散固定需求日型、上网价常量加成、有限六月训练时序与折扣目标会限制跨时段学习的空间。更多观测未必改善新月份，预算和观测都应与同种子配对分析。观察到的策略差异并不足以确认熵项、分布外误差或优化器为单一原因。

## 压力情景

{formatter(stress_headers,stress_rows,False)}

数值为相对无储能的千 KRW。氢价压低时，硬需求的产氢量固定，电池 LP 的最优调度不由氢价决定。需求移位和光伏缩减会改变储能方向与机会。探索性去 REC 直接改变光伏上网的机会成本和价格序列，仅用于区分市场结构与控制算法。

## 论文复现边界和后续研究

R5 保留了可核对的系统结构、储能容量与 SOC、效率及三算法框架，R5.0 验证与 R4.5 的等价。R3 的印刷式（13）产生负产氢和停机截距。R4 的物理修正与奖励修正改善跟踪。R5 的硬需求、LP、MPC、终端库存估价、信息消融和市场压力是自主扩展。论文未公开实站序列、奖励归一化和累计时段，R5 总量依赖代理输入、52 kWh/kg、完美补差电网、无独立并网功率上限。收益未计硬件投资、维修、启停或储能寿命。

优先验证实站交易价格和运行边界后再复跑同一组基准。若真实上网价或影子电价使时移价值显著，再用独立季节、因果预测和有限样本检验学习的经济增益。对于本文的线性硬需求环境，显式按需并以可解释的规则或优化调节储能，已具备可复核的经济参照。

[报告](结果报告.html) · [论文依据](论文依据.md) · [R4 审计](R4审计报告.md) · [实验设计](实验设计.md) · [训练与运行指标](results/metrics.csv) · [各种子标准差](results/summary.csv) · [验证选点](results/expansion.json)
"""
    (ROOT/"结果分析.md").write_text(notes,encoding="utf-8")


if __name__=="__main__":
    render()
