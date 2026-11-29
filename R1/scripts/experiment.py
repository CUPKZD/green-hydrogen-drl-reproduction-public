"""训练、评估与可追溯结果。仅从 R1 读取配置、数据和代码。"""
from __future__ import annotations

import hashlib
import copy
import importlib.metadata as md
import json
import platform
import sys
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from green_h2 import GreenHydrogenEnv, GreenHydrogenEnvConfig, load_csv_data

MODELS = {"ppo": PPO, "sac": SAC, "a2c": A2C}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def config():
    return json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))


def runtime():
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "processor": platform.processor(), "torch_threads": torch.get_num_threads(),
            "packages": {p: md.version(p) for p in ("gymnasium", "stable-baselines3", "torch", "numpy", "pandas", "matplotlib")}}


def enforce_versions():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("R1 requires Python 3.12")
    for name, version in (("gymnasium", "1.3.0"), ("stable-baselines3", "2.9.0")):
        if md.version(name) != version:
            raise RuntimeError(f"R1 requires {name}=={version}")


def fingerprint(cfg):
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for pattern in ("green_h2/*.py", "scripts/experiment.py", "data/train.csv", "uv.lock"):
        for path in sorted(ROOT.glob(pattern)):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


class Progress(BaseCallback):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.started = time.perf_counter()

    def _on_step(self):
        if self.num_timesteps % 10000 == 0:
            row = {"timesteps": self.num_timesteps, "seconds": time.perf_counter() - self.started}
            # 保存优化器、步数等 SB3 模型状态；未保存 replay buffer，不声称完全断点续训。
            with (self.folder / "progress.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            if self.num_timesteps % 50000 == 0:
                self.model.save(self.folder / "checkpoint.zip")
            print(f"{self.folder.name}: {self.num_timesteps} steps / {row['seconds']:.1f}s", flush=True)
        return True


def train(algo, seed, scenario, cfg, root):
    folder = root / f"{algo}_{scenario}_seed{seed}"
    token = fingerprint(cfg)
    if (folder / "completed.json").exists():
        old = json.loads((folder / "completed.json").read_text())
        if old["fingerprint"] != token:
            raise RuntimeError(f"Config/source/data changed: use another output directory: {folder}")
        return folder
    if folder.exists() and any(folder.iterdir()):
        raise RuntimeError(f"Incomplete run preserved; rename it before retry: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    env_cfg = GreenHydrogenEnvConfig(**cfg["environment"], reward_weights=tuple(cfg["scenarios"][scenario]))
    env = Monitor(GreenHydrogenEnv(load_csv_data(ROOT / "data/train.csv"), env_cfg, seed=seed),
                  filename=str(folder / "episodes"))
    torch.set_num_threads(cfg["torch_threads"])
    # SB3 SAC 默认 [256,256]；PPO/A2C 默认 [64,64]。此处显式冻结。
    # A2C 会原地向 policy_kwargs 加入 optimizer_class；不让 SB3 改写来源配置。
    model = MODELS[algo]("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **copy.deepcopy(cfg["algorithms"][algo]))
    settings = {"algorithm": algo, "seed": seed, "scenario": scenario, "requested_timesteps": cfg["timesteps"],
                "environment": asdict(env_cfg), "hyperparameters": cfg["algorithms"][algo], "runtime": runtime(),
                "fingerprint": token}
    write_json(folder / "settings.json", settings)
    started = time.perf_counter()
    model.learn(total_timesteps=cfg["timesteps"], callback=Progress(folder))
    model.save(folder / "model.zip")
    settings.update(actual_timesteps=model.num_timesteps, elapsed_seconds=time.perf_counter()-started)
    write_json(folder / "completed.json", settings)
    env.close()
    return folder


def rule_action(name, obs, env):
    idx = env._step
    cfg = env.config
    demand = env.data.h2_demand_kw[idx]
    # 明确作为人工基线，无未来信息。
    target = cfg.electrolyzer_max_kw if name == "max_h2" else demand
    if name == "no_storage":
        ess = 0.0
    else:
        ess = np.clip((target - env.data.pv_kw[idx]) / cfg.ess_power_max_kw, -1, 1)
    return np.array([2 * target / cfg.electrolyzer_max_kw - 1, ess], dtype=np.float32)


def summarize(frame, cfg):
    dt = cfg.dt_hours
    load = max(float(frame.P_total.sum() * dt), 1e-12)
    pv = max(float(frame.pv_available_kw.sum() * dt), 1e-12)
    error = (frame.P_total - frame.h2_demand_kw).abs()
    # 所有消融策略另用完整四项奖励统一评分，以免不同目标的 reward 直接相比。
    common = frame[["r1_profit", "r2_hydrogen", "r3_pv_utilization", "r4_demand_tracking"]].sum(axis=1)/4
    common -= cfg.constraint_penalty_scale * frame.projection_error
    return {"objective_reward": float(frame.reward.sum()), "common_reward": float(common.sum()),
            "profit_krw": float(frame.profit_krw.sum()), "hydrogen_kg": float(frame.H_prod.sum()),
            "demand_tracking_mae_kw": float(error.mean()),
            "demand_tracking_failure_hours": float((error > 0.1 * frame.h2_demand_kw).sum() * dt),
            "grid_import_kwh": float(frame.grid_import_kw.sum()*dt), "grid_export_kwh": float(frame.grid_export_kw.sum()*dt),
            "curtailment_kwh": float(frame.curtailment_kw.sum()*dt),
            "unserved_target_kwh": float(frame.unserved_energy_kw.sum()*dt),
            "demand_shortfall_equivalent_kg": float(((frame.h2_demand_kw-frame.P_total).clip(lower=0)*dt/52).sum()),
            "grid_dependency": float(frame.grid_import_kw.sum()*dt/load),
            "pv_uncurtailed_fraction": float(1-frame.curtailment_kw.sum()*dt/pv),
            "direct_pv_load_fraction": float(frame.pv_to_electrolyzer_kw.sum()*dt/load),
            "soc_min": float(frame.soc.min()), "soc_max": float(frame.soc.max()),
            "soc_final": float(frame.soc.iloc[-1]), "soc_net_change": float(frame.soc.iloc[-1]-cfg.soc_initial),
            "soc_boundary_hours": float(((frame.soc <= cfg.soc_min+1e-7)|(frame.soc >= cfg.soc_max-1e-7)).sum()*dt),
            "projection_error_mean": float(frame.projection_error.mean()),
            "balance_max_abs_kw": float(frame.balance_residual_kw.abs().max()),
            "soc_update_max_abs": float(frame.soc_residual.abs().max()),
            **{c+"_sum": float(frame[c].sum()) for c in ("r1_profit", "r2_hydrogen", "r3_pv_utilization", "r4_demand_tracking")}}


def evaluate(algo, seed, scenario, cfg, root, dataset, folder=None):
    env_cfg = GreenHydrogenEnvConfig(**cfg["environment"], reward_weights=tuple(cfg["scenarios"][scenario]))
    env = GreenHydrogenEnv(load_csv_data(ROOT / f"data/{dataset}.csv"), env_cfg, seed=seed)
    model = MODELS[algo].load(folder / "model.zip", device="cpu") if folder else None
    obs, _ = env.reset(seed=seed)
    rows = []
    for _ in range(env.data.horizon):
        action = model.predict(obs, deterministic=True)[0] if model else rule_action(algo, obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        rows.append({**info, "action_electrolyzer": float(action[0]), "action_ess": float(action[1])})
        if terminated or truncated:
            break
    frame = pd.DataFrame(rows)
    out = root / "evaluations" / f"{algo}_{scenario}_seed{seed}_{dataset}"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out.with_suffix(".csv"), index=False)
    result = {"algorithm": algo, "seed": seed, "scenario": scenario, "dataset": dataset,
              "split": "train" if dataset == "train" else "test", **summarize(frame, env_cfg)}
    write_json(out.with_suffix(".json"), result)
    env.close()
    return result


def experiments(cfg, root):
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "experiment_config.json", cfg)
    datasets = ["train"] + [f"test_{s}" for s in cfg["test_data_seeds"]]
    jobs = [(a, s, "case3") for a in MODELS for s in cfg["seeds"]]
    jobs += [("ppo", s, c) for c in ("base", "case1", "case2") for s in cfg["seeds"]]

    def run_job(job):
        algo, seed, scenario = job
        log = root / f"{algo}_{scenario}_seed{seed}.log"
        print(f"START {algo} {scenario} seed={seed}", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable, str(Path(__file__)), str(root), algo, str(seed), scenario],
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(f"DONE  {algo} {scenario} seed={seed}", flush=True)

    # 独立子进程各用一个 torch 线程，避免不同种子的全局 RNG 相互干扰。
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_job, jobs))
    for algo in ("no_storage", "rule", "max_h2"):
        for dataset in datasets:
            evaluate(algo, 0, "case3", cfg, root, dataset)
    write_json(root / "experiment_complete.json", {"training_runs": 6*len(cfg["seeds"]), "evaluation_runs": (6*len(cfg["seeds"])+3)*len(datasets)})


if __name__ == "__main__":
    root, algo, seed, scenario = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
    cfg = json.loads((root / "experiment_config.json").read_text(encoding="utf-8"))
    enforce_versions()
    folder = train(algo, seed, scenario, cfg, root)
    for dataset in ["train"] + [f"test_{s}" for s in cfg["test_data_seeds"]]:
        evaluate(algo, seed, scenario, cfg, root, dataset, folder)
