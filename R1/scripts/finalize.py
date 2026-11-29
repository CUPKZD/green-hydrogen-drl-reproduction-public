"""仅在正式矩阵完整并独立审计通过后生成交付状态和SHA256清单。"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from experiment import ROOT, config, fingerprint
from forecast_audit import audit as forecast_audit
from pipeline import manifest, verify
from reporting import md_table


def main():
    root = ROOT/"results/main"
    complete = json.loads((root/"experiment_complete.json").read_text())
    assert complete == {"training_runs":18,"evaluation_runs":84}
    runs = list(root.glob("*/completed.json"))
    assert len(runs)==18
    assert all(json.loads(p.read_text(encoding="utf-8"))["fingerprint"]==fingerprint(config()) for p in runs)
    physical = json.loads((root/"analysis/validation.json").read_text())
    audit = json.loads((root/"analysis/independent_audit.json").read_text())
    assert physical["physical_checks_passed"] and audit["passed"] and audit["evaluation_files"]==84
    forecast_audit()
    if not (ROOT/"results/sensitivity/protocol.json").exists():
        from sensitivity import main as sensitivity
        sensitivity()
    stress = json.loads((ROOT/"results/sensitivity/protocol.json").read_text(encoding="utf-8"))
    assert stress["evaluation_count"]==108 and stress["physical_checks_passed"]
    forecast = json.loads((ROOT/"results/forecast/audit.json").read_text())
    runtime = json.loads((ROOT/"reports/runtime.json").read_text())
    assert runtime["packages"]["gymnasium"]=="1.3.0"
    assert runtime["packages"]["stable-baselines3"]=="2.9.0"
    tests = (ROOT/"logs/tests.log").read_text(encoding="utf-8")
    assert "Ran 22 tests" in tests and "\nOK" in tests
    (ROOT/"logs/tests_delivery.log").write_text(tests,encoding="utf-8")
    metrics = pd.read_csv(root/"analysis/evaluation_summary.csv")
    columns = ["algorithm","common_reward_mean","common_reward_std","profit_krw_mean","demand_tracking_mae_kw_mean"]
    comparison = metrics[(metrics.scenario=="case3")&(metrics.split=="test")][columns]
    times = pd.read_csv(root/"analysis/training_times.csv")
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S Asia/Shanghai")
    total_steps = int(times.actual_timesteps.sum())
    fc = pd.read_csv(ROOT/"results/forecast/summary.csv")
    fc_summary = fc.groupby("history_hours",as_index=False)[["lstm_mae_kw","seasonal_mae_kw","persistence_mae_kw"]].mean()
    status = f"""# R1 最终交付状态

完成时间：{stamp}。

状态：本次约定预算的方法级复现实验与文件核验完成。论文私有现场数据、准确奖励实现和电解槽标定资料仍不可恢复；不能据此宣称完成原论文绝对数值/现场验证。

## 环境

- 环境管理：uv；独立 `R1/.venv`；`.python-version=3.12.15`；`uv.lock`已冻结。
- 实际Python：{runtime['python'].splitlines()[0]}。
- Gymnasium：{runtime['packages']['gymnasium']}；SB3：{runtime['packages']['stable-baselines3']}；PyTorch：{runtime['packages']['torch']}。
- 全部算法CPU、每个训练进程1个torch线程，同时最多3个训练进程。

## 已完成证据

- 正式DRL：18个模型，累计{total_steps:,}环境交互步；PPO/SAC/A2C三个种子+PPO四场景消融。
- 正式评估：84条720小时轨迹，共{audit['physical_transitions']:,}次状态转移，全部独立重算通过。
- 数据假设敏感性：另外{stress['evaluation_count']}条轨迹，只评估冻结模型，检验白天需求轮廓/氢价量级变化；与正式结果分开保存。
- 保存模型重放：{audit['saved_model_replay_traces']}条模型/月份轨迹，各前12步动作和SOC与CSV一致。
- 功率平衡最大残差{physical['max_power_residual_kw']:.3e}kW；SOC更新最大残差{physical['max_soc_residual']:.3e}，SOC全部在20%—80%。
- LSTM：12个模型、{forecast['forecast_values']:,}个48h逐点预测；独立源数据/日重复基线/MAE重算通过。
- 相同种子两次LSTM训练参数指纹一致：{forecast['repeated_training_identical_weight_hashes']}。
- 物理/数据/API单元测试：22/22通过。
- 正式图表、回合原始奖励、逐小时动作/功率/价格/奖励分量、配置/版本/耗时和来源均保留。

## 独立测试月的实际结果

先跨测试月份平均，再跨训练种子计算均值和样本标准差。单个规则基线无训练随机性，标准差留空。

{md_table(comparison)}

完整场景和失败诊断见 [正式结果](../results/main/analysis/RESULTS.md)；不同策略目标冲突及规则基线是否更好，应按表中实际结果理解，不强行复述论文排名。

需求形状和氢价假设的域外影响见 [敏感性结果](../results/sensitivity/SENSITIVITY.md)。这是构造压力场景，不是原文现场数据验证。

## PV预测的实际结果

{md_table(fc_summary)}

历史长度与预测误差没有严格单调关系，未进一步用测试结果调参。

## 数据来源与复现边界

光伏来自欧盟JRC PVGIS/ERA5的2023年小时估算；电价以KPX《2023电力市场统计》陆地月度分时轮廓为基础，再叠加明确标注的随机波动。氢需求、REC、氢价和工程产氢代理属于补充假设。来源URL、原始文件、原页渲染、提取方法与SHA256均保留。

原式13在图示范围产生负产氢，本次训练使用52kWh/kg工程代理。论文Table2/Fig.6/Fig.8涉及的原始回归/物理参数/现场数据未取得，不伪造这些验证。100k步预算也不等于论文1million episodes。

阅读入口：[README](../README.md)、[来源与方法](methodology.md)、[人工核验](manual_review.md)、[论文覆盖矩阵](coverage.md)、[试跑修正记录](execution_notes.md)。

完整性校验：在R1执行 `uv run --frozen python scripts/pipeline.py verify`。编译缓存、虚拟环境和下载缓存不进入清单。
"""
    (ROOT/"reports/STATUS.md").write_text(status,encoding="utf-8")
    manifest()
    verify()
    print(f"Finalized {len(runs)} training runs, {total_steps} training steps, 84 evaluations",flush=True)


if __name__=="__main__":
    main()
