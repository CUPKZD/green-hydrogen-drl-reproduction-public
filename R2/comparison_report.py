"""Build the presentation section and technical appendix from the comparison outputs."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "results/algorithm_comparison"
ALGORITHMS = ["ppo", "sac", "a2c"]
POLICIES = ALGORITHMS + ["battery_rule", "no_battery_rule"]
NAMES = {"ppo": "PPO", "sac": "SAC", "a2c": "A2C",
         "battery_rule": "储能规则", "no_battery_rule": "无储能规则"}


def load():
    physical = pd.read_csv(RUN / "test_summary.csv").set_index("policy")
    reward = pd.read_csv(RUN / "test_reward_summary.csv").set_index("policy")
    components = pd.read_csv(RUN / "test_reward_components.csv").set_index("policy")
    inputs = json.loads((RUN / "test_input_stats.json").read_text(encoding="utf-8"))
    timing = pd.read_csv(RUN / "training_runs.csv").groupby("policy").training_wall_seconds.agg(["mean","std"])
    by_seed = pd.read_csv(RUN / "test_reward_by_seed.csv").pivot(index="seed", columns="policy", values="mean_daily_reward")
    return physical, reward, components, inputs, timing, by_seed


def value(center, spread, scale=1):
    out = f"{center / scale:,.2f}"
    return f"{out} ± {spread / scale:,.2f}" if pd.notna(spread) else out


def physical_value(physical, name, metric, scale=1):
    return value(physical.loc[name,f"{metric}_mean"], physical.loc[name,f"{metric}_std"], scale)


def build_section(table):
    physical, reward, parts, inputs, _, _ = load()
    best_return = reward.loc[ALGORITHMS,"mean"].idxmax()
    best_mae = physical.loc[ALGORITHMS,"demand_mae_kw_mean"].idxmin()
    best_profit = physical.loc[ALGORITHMS,"profit_krw_mean"].idxmax()
    rows = [[NAMES[name], value(*reward.loc[name,["mean","std"]]),
             physical_value(physical,name,"demand_mae_kw"),
             physical_value(physical,name,"profit_krw",10000)] for name in POLICIES]
    all_rows = [[NAMES[name], f"{parts.loc[name,'reward_profit']:.2f}",
                 f"{parts.loc[name,'reward_cost']:.2f}",
                 f"{physical.loc[name,'failed_hours_mean']:.2f}",
                 f"{physical.loc[name,'terminal_soc_mean']:.0%}"] for name in POLICIES]
    slides = [
        ("PPO、SAC 与 A2C 的对照设置", table(["算法", "训练方式", "取自论文表 3 的设置"], [
            ["PPO", "用本轮采样做裁剪更新", "学习率 3×10⁻⁴，batch 64，clip 0.2，λ 0.95"],
            ["SAC", "从回放缓冲区采样并自动调节熵", "学习率 3×10⁻⁴，batch 256，缓冲区 10⁶，自动熵系数，每次 1 步梯度更新"],
            ["A2C", "用本轮采样同步更新 Actor / Critic", "学习率 7×10⁻⁴，λ 1.0，熵系数 0.01，batch 64 映射为单环境每轮采样 64 步"],
        ]) + """
        <p class="sub">三者 γ 均为 0.99，使用同一奖励（跟踪权重 1）、数据、设备和 3 个种子。每次实际 24,576 环境步。</p>
        <p class="sub">网络宽度、PPO 采样长度和 SAC 预热为补充设置。等环境步预算允许各算法使用不同的更新方式。</p>"""),
        ("三算法训练曲线", """
        <img class="training" src="../results/algorithm_comparison/三算法训练曲线.png" alt="PPO、SAC、A2C 三种子的训练曲线">
        <p class="sub">实线为三个种子的 25 回合滑动均值再平均，阴影为种子间 ±1 样本标准差。三组奖励相同。</p>
        <p class="sub">训练采样含探索。下页对比独立测试日上冻结策略的确定性动作。</p>"""),
        ("三算法在独立测试日上的表现", table(["策略", "日奖励", "需求 MAE（kW）", "日利润（万 KRW）"], rows) + f"""
        <p class="large">在三种学习算法中，{NAMES[best_return]} 日奖励最高，{NAMES[best_mae]} 需求误差最低，{NAMES[best_profit]} 日利润最高。</p>
        <p class="sub">先对 60 个测试日求平均，再跨三个种子统计。规则无训练方差，近零误差按两位小数显示。</p>"""),
        ("利润与需求惩罚怎样影响得分", table(["策略", "利润奖励 / 日", "需求惩罚 / 日", "偏差 >10%（h/日）", "日末 SOC"], all_rows) + f"""
        <p class="sub">日奖励 = 利润奖励 − 需求惩罚。约 {inputs['export_higher_than_h2_value_fraction']:.0%} 的测试小时里，售电单价高于固定效率下每 kWh 的产氢收入。</p>
        <p class="sub">需求直接可见且电网可补足，所以规则能跟需求。每日重置 SOC，期末电量不同会影响日利润解释。</p>"""),
    ]
    compare_slide = ("与 Yang 等论文有何差异", table(["维度", "Yang 等 2026", "R2"], [
        ["算法表现", "图 7 选 PPO。稳态约 17,388，SAC 约 14,910。A2C 短时峰值 17,960，后期不稳",
         f"独立日奖励最高的学习算法为 {NAMES[best_return]}。需求跟踪以测试 MAE 判断"],
        ["奖励与预算", "四项归一化奖励。图 7 横轴到 100 万回合",
         "利润与跟踪两项。每个种子 24,576 环境步，按 24 h 回合汇总"],
        ["数据与模型", "现场电解槽数据与理论/预测模型。图 9、10 有夜间低需求",
         f"公开估算加代理输入，固定 52 kWh/kg。测试夜间平均需求 {inputs['night_demand_mean_kw']:.0f} kW"],
        ["消融结果", "表 6 的 Case III 回报、利润最高，Case II 产氢最高",
         "PPO 加跟踪项后误差下降，利润同时下降。消融定义不同"],
    ]) + """
    <p class="sub">论文与 R2 的奖励、回合长度、设备模型和测试口径均有差异，原始分数与累计产量无法直接作比值。</p>""")
    return slides, compare_slide


def make_markdown():
    physical, reward, parts, inputs, timing, by_seed = load()
    reward_rank = list(reward.loc[ALGORITHMS,"mean"].sort_values(ascending=False).index)
    mae_rank = list(physical.loc[ALGORITHMS,"demand_mae_kw_mean"].sort_values().index)
    lead = reward_rank[0]
    paired = by_seed.loc[by_seed.index != -1, ALGORITHMS]
    if len(paired) != 3 or paired.isna().any().any():
        raise ValueError("Expected three complete paired training seeds.")
    wins = paired.idxmax(axis=1).value_counts()
    row_lines = []
    for name in POLICIES:
        row_lines.append("| " + " | ".join([
            NAMES[name], value(*reward.loc[name,["mean","std"]]),
            physical_value(physical,name,"demand_mae_kw"),
            physical_value(physical,name,"profit_krw",10000),
            physical_value(physical,name,"hydrogen_kg"),
            physical_value(physical,name,"failed_hours"),
            physical_value(physical,name,"import_kwh",1000),
            f"{physical.loc[name,'terminal_soc_mean']:.1%}"
        ]) + " |")
    best_rule = reward.loc[POLICIES[3:], "mean"].idxmax()
    gap = reward.loc[lead, "mean"] - reward.loc[best_rule, "mean"]
    direction = "高" if gap >= 0 else "低"
    decomp = []
    for name in POLICIES:
        v = parts.loc[name]
        decomp.append(f"| {NAMES[name]} | {v.reward_profit:.3f} | {v.reward_cost:.3f} | {v.net_reward:.3f} | {v.bias_kw:+.2f} | {v.pv_onsite_fraction:.1%} |")
    money = []
    for name in POLICIES:
        v = parts.loc[name]
        money.append(f"| {NAMES[name]} | {v.h2_revenue/10000:.2f} | {v.export_revenue/10000:.2f} | {v.import_cost/10000:.2f} |")
    runner_up = reward_rank[1]
    profit_delta = parts.loc[lead, "reward_profit"] - parts.loc[runner_up, "reward_profit"]
    penalty_delta = parts.loc[lead, "reward_cost"] - parts.loc[runner_up, "reward_cost"]
    times = "、".join(f"{NAMES[name]} {timing.loc[name,'mean']:.1f} s" for name in ALGORITHMS)
    train_curve = pd.read_csv(RUN/"learning_curves.csv")
    first = train_curve.groupby(["policy","seed"]).nth(24).groupby("policy").rolling_return.mean()
    start_results = "、".join(f"{NAMES[name]} {first.loc[name]:.2f}" for name in ALGORITHMS)
    end = train_curve.groupby(["policy","seed"]).tail(1).groupby("policy").rolling_return.agg(["mean","std"])
    end_results = "、".join(f"{NAMES[name]} {value(*end.loc[name,['mean','std']])}" for name in ALGORITHMS)
    end_lead = end["mean"].idxmax()
    agreement = ("两者在各自评价下均选 PPO，但分数和时间尺度不同。"
                 if lead == "ppo" else f"原论文综合训练表现选 PPO。R2 独立测试的学习算法首位为 {NAMES[lead]}。")
    per_seed_lines = [f"| {int(seed)} | {row.ppo:.3f} | {row.sac:.3f} | {row.a2c:.3f} |"
                      for seed,row in by_seed.dropna(subset=ALGORITHMS).iterrows()]
    file = f"""# R2 三算法结果与论文差异分析

目标论文为 Yang 等（2026），Sustainable Energy, Grids and Networks 45, 102075。主要对照见 §3.2 图 7、§3.3 图 8 和表 6。 [论文 DOI](https://doi.org/10.1016/j.segan.2025.102075)

## 对照设计

三种算法统一使用 R2 的同一份环境、设备约束、跟踪权重 1、24 小时回合、0/42/123 三个种子。六月 30 天训练，七月保留验证，八月/九月前 30 天测试。每次实际 24,576 环境步，共 9 次训练、221,184 环境步。各模型存盘后重新加载，按确定性动作评估。两条规则基线保持同样的约束和数据。

| 算法 | 论文参数 | R2 补足与实现映射 |
| --- | --- | --- |
| PPO | 学习率 0.0003，batch 64，clip 0.2，GAE λ 0.95，γ 0.99 | 每轮 512 步、10 epochs、两层 64 单元 |
| SAC | 学习率 0.0003，batch 256，回放容量 10⁶，自动熵系数，1 步梯度更新，γ 0.99 | 前 100 步预热，每个环境步训练一次，两层 256 单元 |
| A2C | 学习率 0.0007，文中 batch 64，GAE λ 1.0，熵系数 0.01，γ 0.99 | SB3 A2C 的单环境每轮采样 64 步后同步更新，两层 64 单元 |

等环境交互预算适合比较基于相同交互量的表现。SAC 使用历史样本回放，PPO 对一批样本多轮更新，A2C 同步更新。各自的梯度更新次数、结构和算力投入并不相同。CPU 训练阶段平均墙钟时间为 {times}。任务最多三进程并行，部分 A2C 轮次在修正记录后补跑，CPU 竞争状态随轮次变化。计时用于说明本地预算。要比较计算效率，需要串行重复或等算力实验。

## 训练表现

同轴曲线采用每个种子的 25 回合滚动均值，阴影为种子间 ±1 样本标准差。前 25 回合的三种子平均回报为 {start_results}。最后 25 回合为 {end_results}（均值 ± 样本标准差）。训练采样包含探索，因此本节的回报和最终的确定性独立测试回报反映不同运行条件。末段回报趋势和种子离散程度可以描述，单次峰值不足以判断收敛。

[训练曲线](../results/algorithm_comparison/三算法训练曲线.png) · [绘图数据](../results/algorithm_comparison/learning_curves.csv) · [运行日志索引](../results/algorithm_comparison/training_runs.csv)

## 独立测试结果

每个种子先对 60 个测试日求均值，再计算三个种子的均值 ± 样本标准差。规则无训练随机性，约 10⁻⁶ kW 的误差按两位小数显示为 0.00。日奖励 = 日利润（KRW）/ 100,000 − 每小时绝对误差之和 / 1000。

| 策略 | 日奖励 | MAE（kW） | 日利润（万 KRW） | 产氢（kg/日） | 误差超 10%（h/日） | 购电（MWh/日） | 日末 SOC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(row_lines)}

三种学习策略的日奖励排序为 **{' > '.join(NAMES[k] for k in reward_rank)}**，需求 MAE 由小到大为 **{' < '.join(NAMES[k] for k in mae_rank)}**。{NAMES[lead]} 在 {int(wins.get(lead,0))}/3 个种子对应的比较中日奖励最高，比日奖励最高的规则（{NAMES[best_rule]}）{direction} {abs(gap):.2f}。三个种子适合描述当前实验的离散程度，无法建立算法间的普遍优越性。

| 种子 | PPO 日奖励 | SAC 日奖励 | A2C 日奖励 |
| --- | ---: | ---: | ---: |
{chr(10).join(per_seed_lines)}

| 策略 | 利润奖励 | 需求惩罚 | 日奖励 | 平均功率偏差（带符号，kW） | PV 留在站内比例 |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(decomp)}

相对日奖励排名第二的 {NAMES[runner_up]}，{NAMES[lead]} 的日利润奖励变化为 {profit_delta:+.3f}，需求惩罚变化为 {penalty_delta:+.3f}，两项作差得到总奖励变化 {profit_delta-penalty_delta:+.3f}。这个分解说明了当前排名由哪项指标拉动。

| 策略 | 售氢收入（万 KRW/日） | 售电收入（万 KRW/日） | 购电成本（万 KRW/日） |
| --- | ---: | ---: | ---: |
{chr(10).join(money)}

带符号偏差为实际功率减需求，日内过产和欠产可相互抵消，所以服务质量优先看 MAE 和超阈值小时。PV 留在站内比例为光伏扣除售出和弃电后的比例，包含电池充电。利润、需求惩罚的单位相同，在表中可以直接作差。两条规则直接按当前需求设负荷目标。测试需求最大 {inputs['demand_max_kw']:.1f} kW，低于电网进口和电解槽的 1000 kW 上限，所以即使无储能也能追踪。日末 SOC 的差异表明各政策使用了不同的电池库存，R2 每天重置 SOC 且未给剩余电量计价，日利润不能直接外推到连续多日。

在代理数据中，约 {inputs['export_higher_than_h2_value_fraction']:.1%} 的测试小时售电单价高于氢价除以 52 得出的单位电量产氢收入。第两个失败案例中，PPO 少供约 212 kW 并把光伏上网，单小时利润项的增加仍足以抵消跟踪惩罚。此处的价格比较解释了当步激励方向，策略形成还涉及 SOC、后续收益和训练过程。

[逐小时记录](../results/algorithm_comparison/hourly.csv) · [种子级指标](../results/algorithm_comparison/test_by_seed.csv) · [奖励及收入分解](../results/algorithm_comparison/test_reward_components.csv)

## 与论文结果不同的原因及证据强度

R2 训练末段平均回报最高的是 {NAMES[end_lead]}。{agreement}

| 证据 | 论文 | R2 | 如何解释 |
| --- | --- | --- | --- |
| 三算法排序 | §3.2 图 7 中，PPO 约 17,388（723 s），SAC 约 14,910（9,697 s）。A2C 短时峰值约 17,960，后期有明显下跌。论文综合速度、稳定性和回报选 PPO | 上表按独立测试日同奖励评分。训练曲线另列 | 原文排名用于训练综合表现。R2 同时看训练和确定性测试；单个短时峰值不能替代独立测试 |
| 预算与曲线 | 图 7 横轴写到 100 万回合。图 8 的 500,000 iterations 属于另一个 PPO 对照 | 每次 24,576 环境步，也即 1,024 个 24 小时回合 | 两种时标无可靠换算。网络、并行、库版本与硬件也有差异，不能从墙钟比直接推断算法效率 |
| 奖励口径 | 四项奖励涵盖经济、经济有利时产氢、可再生利用、需求跟踪。表 6 Case III 的回报 17,174、利润 2,139,666,453 KRW 最高，Case II 的产氢 100,245 kg 最高 | 利润与需求误差两项，统一报告日均值。PPO 跟踪组降低误差，同时利润下降 | R2 的奖励消融只改跟踪权重，Case III 还加入其他目标。金额、产量和奖励都有不同汇总时段和基准 |
| 数据与电解槽 | 用现场数据与理论/预测模型。图 9–10 局部需求夜间较低。图 8 模拟与实测研究的 PPO 回报分别 19,910 和 16,069 | PV 为公开估算，电价含模拟扰动，需求和氢价为代理。测试夜间平均需求 {inputs['night_demand_mean_kw']:.1f} kW，平均氢价 {inputs['hydrogen_price_mean']:.0f} KRW/kg。产氢按 52 kWh/kg | 供需和价格分布改变可能改变最优动作，缺少原始数据或在同一环境里替换变量的实验，无法量化每项对排名的影响 |
| 储能与电网 | 原论文使用其自身的运行序列和供能模式 | 按 24 小时重置 SOC，网侧容量可覆盖代理需求。约束内，规则能直接追踪 | 这是 R2 可核验的结构差异。若要检验 DRL 的优势，可在新的测试数据上增加有限购电或跨时段 SOC 约束 |

R1 的较长预算和 720 小时流程在其自身统一奖励下为 SAC 221.40、PPO 159.94、A2C 33.50，而无储能规则为 238.89。R1 的学习算法顺序为 SAC、PPO、A2C，R2 的独立测试则为 {"、".join(NAMES[k] for k in reward_rank)}。R1 与 R2 同时改变奖励、回合、预算和测试统计口径，这个对照说明排序依赖于任务定义。要辨别单项原因，需要固定其余设置再做消融。 [R1 实验结果](../../R1/results/main/analysis/RESULTS.md)

下一轮优先做一个受控实验。保持数据、算法、预算和初始 SOC 一致，只缩小购电上限，并在验证数据先确定比较方案，再用新保留的测试数据比较需求 MAE、缺供小时、利润和净 SOC。该设计能检验规则的优势是否来自当前电网兜底，仍需完成新一轮实验才能给出结论。
"""
    (ROOT/"汇报/三算法结果与论文差异.md").write_text(file.replace("第两个失败案例","第二个失败案例"),encoding="utf-8")


if __name__ == "__main__":
    make_markdown()
