"""按节执行的人工阅读入口。运行时只读取结果并打印，详见 reports/manual_review.md。"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from green_h2 import GreenHydrogenEnv, GreenHydrogenEnvConfig, OperationalData, load_csv_data


def main():
    print("1. 手算：夜间PV=0，目标500kW，请求放电500kW")
    data = OperationalData(*(np.array([v],dtype=float) for v in (0,500,100,135,8000)))
    env = GreenHydrogenEnv(data)
    observation,_ = env.reset()
    print("initial observation:",observation)
    observation,reward,terminated,truncated,info = env.step(np.array([0,1],dtype=np.float32))
    for key in ("P_total","P_ess","P_grid","soc_before","soc","H_prod","profit_krw","projection_error","reward"):
        print(key,info[key])
    print("期望285kW放电、215kW购电、SOC=.2、氢气=500/52kg。")
    print("\n2. 原式数值与工程代理")
    for power in (0,100,300,500):
        print(power, "Eq13:",env.paper_polynomial_raw(power),"proxy:",env.hydrogen_production(power))
    print("\n3. 保存模型在7月独立数据上重放前3步")
    model_path = ROOT/"results/main/ppo_case3_seed42/model.zip"
    if not model_path.exists():
        raise FileNotFoundError("Formal PPO model not available yet")
    model = PPO.load(model_path,device="cpu")
    env = GreenHydrogenEnv(load_csv_data(ROOT/"data/test_2026.csv"))
    obs,_ = env.reset(seed=42)
    saved = pd.read_csv(ROOT/"results/main/evaluations/ppo_case3_seed42_test_2026.csv")
    for t in range(3):
        action,_ = model.predict(obs,deterministic=True)
        obs,reward,_,_,info = env.step(action)
        print(t,"action:",action,"reward:",reward,"SOC:",info["soc"])
        np.testing.assert_allclose(action,saved.loc[t,["action_electrolyzer","action_ess"]].to_numpy(float),atol=1e-6)
    print("\n4. 自行从功率列重算守恒，不依赖已保存的residual字段")
    residual = saved.pv_available_kw+saved.P_ess+saved.P_grid-saved.P_total-saved.curtailment_kw
    print("max power residual (kW):",abs(residual).max())
    print("请逐项核对 sources/paper.pdf、reports/methodology.md 和 green_h2/env.py。")


if __name__=="__main__":
    main()
