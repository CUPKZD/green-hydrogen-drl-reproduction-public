# R5 绿氢经济调度与强化学习对照

[打开综合结果](结果报告.html) · [详细结果分析](结果分析.md) · [实验设计](实验设计.md)

R5 将 R4.5 移植为独立的 Gymnasium 环境，验证逐小时等价后研究软需求、硬需求、储能经济目标和预测观测。按需规则、价格规则、MPC、完美预测 LP 与学习策略共用小时能量平衡、SOC、设备边界和经济口径。产氢沿用 52 kWh/kg 工程代理。 [论文依据](论文依据.md) · [R4 审计](R4审计报告.md) · [版本差异](版本区别.md)

## 重跑

先按[输入来源与复跑说明](../复跑说明.md)准备数据和历史对照所需产物。

从工作区根目录使用 R1 留存的 Python 3.12、PyTorch CPU、Stable-Baselines3 2.9.0、Gymnasium 1.3.0。SciPy 1.17.1 只安装到 R5 的本地依赖目录。

~~~powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
uv pip install --python R1/.venv/Scripts/python.exe --target R5/.deps --no-deps scipy==1.17.1
& .\R1\.venv\Scripts\python.exe .\R5\data.py
& .\R1\.venv\Scripts\python.exe .\R5\test_r5.py -v
& .\R1\.venv\Scripts\python.exe .\R5\diagnostics.py
& .\R1\.venv\Scripts\python.exe .\R5\experiment.py --phase traditional
& .\R1\.venv\Scripts\python.exe .\R5\experiment.py --phase pilot --workers 6
& .\R1\.venv\Scripts\python.exe .\R5\experiment.py --phase main --workers 9
& .\R1\.venv\Scripts\python.exe .\R5\analyze.py --select-expansion
& .\R1\.venv\Scripts\python.exe .\R5\experiment.py --phase extended --workers 9
& .\R1\.venv\Scripts\python.exe .\R5\analyze.py
& .\R1\.venv\Scripts\python.exe .\R5\rec_sensitivity.py
& .\R1\.venv\Scripts\python.exe .\R5\report.py
~~~

成功的训练按配置哈希保存在 results 之下，重复执行会复用同协议结果。主实验的 10 月和 11 月是新增月份，7 月为验证，8–9 月为旧结果可比块。REC=0 是额外探索性压力情景。

## 阅读入口

| 文件 | 用途 |
|---|---|
| [plant.py](plant.py) | 独立环境、逐时生产与储能守恒、奖励、预报 |
| [baselines.py](baselines.py) | 规则、LP 和滚动控制 |
| [experiment.py](experiment.py) | 复跑配置、训练批次、逐次保存 |
| [evaluate.py](evaluate.py) | 统一回放、现金流与需求/能量指标 |
| [diagnostics.py](diagnostics.py) | 单步奖励切片与固定动作对照 |
| [data/manifest.json](data/manifest.json) | 输入与代理数据的全部哈希、固定值 |
| [results/summary.csv](results/summary.csv) | 按月组、种子均值及标准差 |
| [results/metrics.csv](results/metrics.csv) | 每策略、种子、月份及压力情景 |
| [results/paired_changes.csv](results/paired_changes.csv) | 同种子和同月份的单因素与训练预算差值 |
| [results/training.csv](results/training.csv) | 更新、参数量、训练时长与收敛指标 |
| [results/serial_inference.csv](results/serial_inference.csv) | 相同工况下串行计时 |
| [results/verification.json](results/verification.json) | 守恒与逐模型重放的核验汇总 |

每次运行还包含模型、回合日志、逐小时压缩 CSV 和按块评价 CSV。传统方法使用相同轨迹格式，详见 results/traditional。单位产氢购电成本是购电总额除以代理产氢量，另给购电扣售电后的每公斤净电费。等效循环数按交流侧吞吐换算成库存侧吞吐后除以两倍可用容量。运行收益包括氢销售和购售电，并单列末端库存补偿。
