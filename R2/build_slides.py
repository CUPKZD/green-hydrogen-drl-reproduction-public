"""Build the offline talk from the finished experiment and its plot files."""
import json
from pathlib import Path

import pandas as pd

from comparison_report import build_section

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "汇报"
RUN = ROOT / "results/r2_main"
summary = pd.read_csv(RUN / "test_summary.csv").set_index("policy")
audit = json.loads((RUN / "audit.json").read_text(encoding="utf-8"))
cases = json.loads((RUN / "analysis/cases.json").read_text(encoding="utf-8"))
case1 = {x["policy"]: x for x in cases["case1"]["daily_metrics"]}
case2 = {x["policy"]: x for x in cases["case2"]["hourly_metrics"]}
assert cases["case1"]["higher_profit_and_error"]
p = case1["profit_only"]
q = case1["profit_tracking"]
h = case2["profit_tracking"]
b = case2["battery_rule"]
names = {"profit_only": "PPO 利润组", "profit_tracking": "PPO 跟踪组",
         "battery_rule": "储能规则", "no_battery_rule": "无储能规则"}
order = list(names)
date1 = cases["case1"]["date"]
date2 = cases["case2"]["date"]
hour = cases["case2"]["hour"]
assets = "../results/r2_main/analysis/"


def table(headers, rows):
    head = "".join(f"<th>{x}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def stat(policy, metric, digits=2, scale=1):
    row = summary.loc[policy]
    mean = f"{row[f'{metric}_mean'] / scale:,.{digits}f}"
    spread = row[f"{metric}_std"]
    return f"{mean} ± {spread / scale:,.{digits}f}" if pd.notna(spread) else mean


headers = ["策略", "日利润（万 KRW）", "日均需求 MAE（kW）", "偏差超 10%（h/日）"]
test_rows = [[names[k], stat(k, "profit_krw", scale=10000), stat(k, "demand_mae_kw"),
              stat(k, "failed_hours")] for k in order]
param_rows = [
    ["Yang 等 §2.1.1", "电池容量 1000 kWh，初始 SOC 50%，范围 20–80%，充放电效率各 95%"],
    ["Yang 等表 3", "PPO 学习率 3×10⁻⁴、batch 64、clip 0.2、GAE λ 0.95、γ 0.99"],
    ["沿用 R1 的假设", "电解槽 1000 kW，电池充放电 500 kW，电网购售各 1000 kW，1 h 步长，固定 52 kWh/kg"],
    ["R2 实验设计", "24 h 回合，7 维观测，2 维动作，利润/需求奖励，512 步采样，24,576 步预算"],
]
headline = "PPO、SAC、A2C 对照与奖励消融"

slides = [
("绿氢调度的小型 PPO 实验", f"""
<div class="eyebrow">R2 · 科研进展汇报 · 2026.11</div>
<h1>绿氢调度的<br>强化学习对照实验</h1>
<p class="coverlead">{headline}</p>
<p class="sub">基于 Yang 等（2026）的 PV–电池–电网–电解槽系统</p>
<p class="sub">软件 · Python 3.12.15 / Gymnasium 1.3.0 / SB3 2.9.0</p>"""),
("代码与物理约束", """
<p class="large">每个回合模拟一天。策略每小时决定电解槽目标功率和电池充放电请求。</p>
<div class="flow"><span>data/<small>分日输入</small></span><i>→</i><span>env.py<small>约束与奖励</small></span><i>→</i><span>experiment.py<small>训练与评估</small></span><i>→</i><span>analyze.py<small>曲线与诊断</small></span></div>
<div class="proof"><b>功率平衡</b><p>光伏＋放电＋购电 = 电解槽＋充电＋售电＋弃电</p><b>夜间手算</b><p>500 kW 目标，SOC 从 50% 到 20% 时最多放电 285 kW，电网补 215 kW。</p></div>
<p class="sub">5 项测试通过，包括 3 个解析场景、随机守恒与终态、SB3 接口。</p>"""),
("论文参数与实验假设", table(["出处", "生效设定"], param_rows) + """
<p class="sub">光伏采用 R1 保存的 PVGIS / ERA5 估算，电价取 KPX 分时统计叠加扰动，需求、氢价和 REC 为代理。</p>
<p class="sub">论文式（13）的单位与系数仍待核对。R2 以恒定耗电量估算产氢。</p>"""),
("奖励消融与数据划分", """
<p class="large">同一环境、同一 PPO 配置，只改变需求跟踪权重。</p>
<div class="proof"><b>每小时训练奖励</b><p>利润 / 100,000 − λ × |实际功率 − 需求功率| / 1000</p>
<p>利润组 λ = 0　　跟踪组 λ = 1</p></div>
<table><thead><tr><th>训练</th><th>验证</th><th>测试</th></tr></thead><tbody>
<tr><td>2023 年 6 月 · 30 天</td><td>7 月 · 30 天</td><td>8–9 月 · 60 天</td></tr></tbody></table>
<p class="sub">各组使用 3 个种子，每次 24,576 环境步。算法比较固定跟踪权重为 1，PPO 消融比较权重 0 和 1。</p>"""),
("PPO 训练曲线", f"""
<img class="training" src="{assets}训练曲线.png" alt="两种奖励的三个种子训练曲线">
<p class="sub">横轴为实际环境交互步数。细线是 25 回合滚动均值，粗线与阴影分别为三种子均值与 ±1 样本标准差。</p>
<p class="sub">两图纵轴随训练目标变化。跨组效果用同一测试指标比较。</p>"""),
("跟踪组改善了 PPO，规则的误差仍最低", table(headers, test_rows) + f"""
<p class="large">PPO 平均需求 MAE 降低 {100*(1-summary.loc["profit_tracking","demand_mae_kw_mean"]/summary.loc["profit_only","demand_mae_kw_mean"]):.1f}%。</p>
<p class="sub">先对 60 个测试日求平均，再跨种子统计。规则小于 0.00001 kW 的残差舍入为 0.00。</p>
<p class="sub">最大功率残差 {audit['power_balance_max_abs_kw']:.2e} kW，评估 SOC 维持在 20–80%。</p>"""),
("案例一　利润更高，整天偏离需求", f"""
<div class="case"><img src="{assets}案例1.png" alt="案例一的逐时功率与 SOC">
<div><p class="sub">{date1} · 种子 42</p>
<p>利润组日利润 <b>{p['profit_krw']/10000:.2f} 万 KRW</b>，偏差超 10% 达 <b>{p['failed_hours']} h</b>。</p>
<p>跟踪组日利润 {q['profit_krw']/10000:.2f} 万 KRW，偏差超 10% 为 {q['failed_hours']} h。</p>
<p>两组需求 MAE 分别是 <b>{p['demand_mae_kw']:.1f}</b> 和 <b>{q['demand_mae_kw']:.1f} kW</b>。</p></div></div>
<p class="sub">模型计入全部产氢收入。需求超额部分的销售价值也进入了利润。</p>"""),
("案例二　光伏充足时仍少产氢", f"""
<div class="case"><img src="{assets}案例2.png" alt="案例二的逐时功率与 SOC">
<div><p class="sub">{date2} · 当地 {hour:02d}:30 · 种子 42</p>
<p>光伏 <b>{h['pv_kw']:.1f}</b> kW，需求 <b>{h['demand_kw']:.1f}</b> kW。</p>
<p>PPO 请求且实际只供电 <b>{h['actual_kw']:.1f} kW</b>，额外光伏约 {h['grid_export_kw']:.1f} kW 上网。</p>
<p>储能规则供电 {b['actual_kw']:.1f} kW，跟踪误差约为 0。</p></div></div>
<p class="sub">当步的利润增量约 +0.538，需求惩罚为 −0.212。该小时的奖励仍偏向 PPO 的动作。</p>"""),
("结论与下一步实验", """
<div class="proof"><b>目前证据</b><p>加入需求惩罚改善了 PPO 的需求跟踪，但在本实验设备约束下，直接跟踪需求的规则表现更准。</p></div>
<div class="proof"><b>待检验假设</b><p>仅收紧电网购电上限，检验规则基线的跟踪优势是否仍然成立。用验证集确定方案，并预留最终测试数据。</p></div>
<p class="sub">后续阅读围绕四个问题展开。刘京鑫、赵亮的 SAC 与 MPC 对照，Cardona 等的滚动优化，Wang 等的设备联合调度，Dreher 等的奖励与预测。</p>
<p class="sub">结论范围为代理数据、独立日回合和短预算。每日重置 SOC，且未约束期末 SOC 回到初值。</p>"""),
]

css = """
:root{color-scheme:light;--ink:#15263a;--accent:#007c77;--muted:#43576c;--paper:#f9fbfc}
*{box-sizing:border-box}body{margin:0;background:#162637;color:var(--ink);font-family:'Microsoft YaHei','PingFang SC',sans-serif}
main{min-height:100vh;display:grid;place-items:center}
.slide{display:none;position:relative;width:min(100vw,177.778vh);height:min(56.25vw,100vh);container-type:inline-size;background:var(--paper);overflow:hidden}
.slide.active{display:block}.slide>.inner{padding:4.15cqw 5.5cqw 3cqw}
.slide:after{content:attr(data-num);position:absolute;right:5.5cqw;bottom:2.1cqw;color:var(--muted);font-size:1.04cqw}
.cover{background:#112838;color:white}.cover:after{color:#a5bbb9}.cover>.inner{padding-top:8cqw}.cover .sub{color:#bbd0d2}.eyebrow{color:#83d9cb;font-size:1.35cqw;letter-spacing:.08em}
h1{font-size:6cqw;line-height:1.12;letter-spacing:-.035em;margin:2cqw 0 2.5cqw}h2{font-size:3.12cqw;margin:0 0 1.7cqw;line-height:1.18;letter-spacing:-.018em}
p{font-size:1.75cqw;line-height:1.53;margin:.85cqw 0}.coverlead{font-size:2.35cqw;color:#83d9cb;margin-bottom:1.7cqw}.sub{font-size:1.35cqw;color:var(--muted)}.large{font-size:2.12cqw}
.proof{border-left:.34cqw solid var(--accent);padding:.3cqw 1.6cqw;margin:1.6cqw 0}.proof b{font-size:1.8cqw;color:var(--accent)}.proof p{margin:.35cqw 0 .9cqw}
.flow{display:flex;justify-content:space-between;gap:1cqw;align-items:center;margin:1.8cqw 0 2cqw;color:var(--accent)}
.flow span{font-size:1.53cqw;font-weight:bold;min-width:13cqw}.flow small{display:block;font-size:1.29cqw;color:var(--muted);font-weight:normal;margin-top:.45cqw}.flow i{font-size:2cqw;font-style:normal}
table{width:100%;border-collapse:collapse;margin:1.3cqw 0;font-size:1.46cqw;text-align:left;line-height:1.4}
th,td{padding:1.05cqw .92cqw;border-bottom:1px solid #cdd8df}th{color:white;background:#155950;font-weight:600}td:first-child{font-weight:600;white-space:nowrap}tr:nth-child(even){background:#edf3f5}
.training{width:100%;height:33cqw;object-fit:contain;display:block;background:white}
.case{display:grid;grid-template-columns:64% 1fr;gap:2.5cqw;align-items:center;margin-top:1.7cqw}.case img{width:100%;background:white}.case p{font-size:1.65cqw}.case .sub{font-size:1.32cqw}
nav{position:fixed;right:.6rem;bottom:.6rem;display:flex;gap:.25rem}button{background:#142e44;color:white;border:1px solid #647d90;border-radius:.24rem;padding:.25rem .52rem;cursor:pointer}
@page{size:13.333in 7.5in;margin:0}@media print{main{display:block}.slide,.slide.active{display:block;width:13.333in;height:7.5in;break-after:page}.slide:last-child{break-after:auto}body{-webkit-print-color-adjust:exact;print-color-adjust:exact}nav{display:none}}
"""
js = """
const slides=[...document.querySelectorAll('.slide')];
let i=0;
function show(n){i=Math.max(0,Math.min(slides.length-1,n));slides.forEach((s,j)=>s.classList.toggle('active',i===j));history.replaceState(null,'','#'+(i+1))}
function full(){if(document.fullscreenElement)document.exitFullscreen();else document.documentElement.requestFullscreen()}
document.addEventListener('keydown',e=>{if(['ArrowRight','ArrowDown','PageDown',' '].includes(e.key)){e.preventDefault();show(i+1)}if(['ArrowLeft','ArrowUp','PageUp'].includes(e.key))show(i-1);if(e.key==='Home')show(0);if(e.key==='End')show(slides.length-1);if(e.key.toLowerCase()==='f')full()});
document.querySelector('#prev').onclick=()=>show(i-1);
document.querySelector('#next').onclick=()=>show(i+1);
document.querySelector('#full').onclick=full;
show((parseInt(location.hash.slice(1))||1)-1);
"""
comparison, paper = build_section(table)
slides = slides[:4] + comparison + slides[4:8] + [paper] + slides[8:]
parts = []
for j, (title, body) in enumerate(slides, start=1):
    flags = " cover active" if j == 1 else ""
    title_html = "" if j == 1 else f"<h2>{title}</h2>"
    parts.append(f'<section class="slide{flags}" data-num="{j:02d} / {len(slides):02d}"><div class="inner">{title_html}{body}</div></section>')
page = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>R2 绿氢调度汇报</title><style>{css}</style>
<main>{''.join(parts)}</main>
<nav aria-label="放映控制"><button id="prev" title="上一页">←</button><button id="next" title="下一页">→</button><button id="full">全屏</button></nav>
<script>{js}</script></html>"""
(OUT / "R2汇报.html").write_text(page, encoding="utf-8")
