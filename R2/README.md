# R2 绿氢调度小型复现

三算法对照使用同一个跟踪目标。PPO、SAC、A2C 各运行三个种子，并与两条规则比较。结果分析与论文差异单列。 [三算法结果与论文差异](汇报/三算法结果与论文差异.md)

R2 针对 Yang 等（2026）的系统做了 24 小时的 PPO 代理实验。两组 PPO 只更改需求跟踪权重，各跑种子 0、42、123，每次 24,576 环境步。两条规则基线与冻结的 PPO 共享测试日期、初始 SOC 和设备约束。项目定义和实验程序由 AI 协助完成，汇报时请将亲自核对的内容与 AI 实现区分。

| 位置 | 内容 |
| --- | --- |
| `env.py` | Gymnasium 环境与规则动作。读取当前输入、解码动作、约束功率、更新 SOC、计算奖励 |
| `configs/experiment.json` | 生效的设备、时间、奖励、PPO 参数和预算 |
| `data/` | 来自 R1 的四个派生 CSV 及来源清单，训练前核对 SHA-256 |
| `experiment.py` | 按天划分数据、训练、冻结模型、规则评估、守恒审计 |
| `test_env.py` | 3 个解析场景、随机守恒和末步、SB3 接口检查 |
| `analyze.py` | 绘制训练与失败案例图，导出绘图数据 |
| `results/r2_main/` | 六个模型、Monitor 日志、逐小时轨迹、测试统计及两例诊断 |
| `results/algorithm_comparison/` | 三算法九次训练、统一测试指标、奖励分解、同轴训练曲线 |
| `compare_algorithms.py` / `analyze_comparison.py` | 固定跟踪权重训练三算法、生成独立评估与诊断数据 |
| `results/smoke/` | 两个 2,048 步试跑，产物不进入正式统计 |
| `汇报/` | 三算法结果及论文差异 |

在 PowerShell 从任意目录运行 R2 的 `run.ps1 setup` 可按锁重建环境。需要重跑时进入 R2，执行以下命令。新结果使用新的目录名。训练与结果分析需要先按[输入来源与复跑说明](../复跑说明.md)准备输入。全新电脑安装依赖需要能访问软件源或具备 uv 缓存。

```powershell
Set-Location ./R2
.\run.ps1 test
& .\.venv\Scripts\python.exe experiment.py --name rerun
& .\.venv\Scripts\python.exe analyze.py --name rerun
& .\.venv\Scripts\python.exe compare_algorithms.py --name comparison_rerun
& .\.venv\Scripts\python.exe analyze_comparison.py --name comparison_rerun
```

原始光伏响应目前缺失，R2 从哈希匹配的历史派生输入开始复跑。光伏为公开天气再分析估算，电价为公开分时统计加模拟波动，需求、氢价与 REC 为代理。代码不需要下载原始响应就能重新训练和评估。独立测试日期来自同一年两个相邻月份，外推能力需要另验。
