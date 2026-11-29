"""Prepare inputs, train independent policies, and evaluate frozen checkpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from env import DispatchEnv


ROOT = Path(__file__).resolve().parent
R1_DATA = ROOT.parent / "R1" / "data"
BLOCKS = {"train": ("train", 42), "july": ("test_2026", 2026),
          "august": ("test_2027", 2027), "september": ("test_2028", 2028)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_data(output, cfg):
    folder = output / "data"
    folder.mkdir(exist_ok=True)
    sources = json.loads((R1_DATA / "manifest.json").read_text(encoding="utf-8"))
    manifest = {}
    hp = cfg["hydrogen_price"]
    dt = 1 / hp["hours_per_year"]
    for name, (source, seed) in BLOCKS.items():
        input_path = R1_DATA / f"{source}.csv"
        checksum = sha256(input_path)
        if checksum != sources["blocks"][source]["sha256"]:
            raise ValueError(f"Unexpected proxy source data: {input_path}")
        data = pd.read_csv(input_path)
        hours = pd.to_datetime(data.timestamp).dt.hour.to_numpy()
        data["h2_demand_kw"] = np.asarray(cfg["demand_profile_kwh"])[hours]
        rng = np.random.default_rng(seed)
        drift = (hp["annual_drift"] - 0.5 * hp["annual_volatility"] ** 2) * dt
        diffusion = hp["annual_volatility"] * np.sqrt(dt) * rng.standard_normal(len(data) - 1)
        data["h2_price_krw_kg"] = hp["initial"] * np.exp(np.r_[0, np.cumsum(drift + diffusion)])
        path = folder / f"{name}.csv"
        data.to_csv(path, index=False)
        manifest[name] = {"source": f"R1/data/{source}.csv", "source_sha256": checksum,
                          "sha256": sha256(path), "price_seed": seed, "hours": len(data),
                          "first": data.timestamp.iloc[0], "last": data.timestamp.iloc[-1]}
    write_json(folder / "manifest.json", manifest)


def summarize(frame):
    demand_active = frame.P_h2 > 0
    absolute_error = (frame.P_total - frame.P_h2).abs()
    supply = frame.P_total.sum()
    grid_buy = frame.P_deficit.sum()
    return {"hours": len(frame), "reward": frame.reward.sum(), "common_reward": frame.common_reward.sum(),
            "profit_krw": frame.R1.sum(), "export_buy_price_credit_krw": frame.export_buy_price_credit.sum(),
            "hydrogen_eq13_kg": frame.H_prod.sum(),
            "negative_hydrogen_hours": int((frame.H_prod < 0).sum()),
            "tracking_mae_kwh": absolute_error.mean(),
            "active_tracking_mae_kwh": absolute_error[demand_active].mean(),
            "active_tracking_rate": frame.inside_band[demand_active].mean(),
            "off_demand_supply_kwh": frame.P_total[~demand_active].sum(),
            "load_kwh": supply, "grid_buy_kwh": grid_buy, "grid_sell_kwh": frame.P_surplus.sum(),
            "grid_share": grid_buy / supply if supply else 0.0,
            "soc_min": frame.SOC.min(), "soc_max": frame.SOC.max(),
            "soc_boundary_hours": int(((frame.SOC <= 0.2) | (frame.SOC >= 0.8)).sum()),
            "soc_flow_error_max": frame.soc_flow_residual.abs().max(),
            "soc_flow_error_hours": int((frame.soc_flow_residual.abs() > 1e-7).sum()),
            "balance_error_max_kwh": frame.balance_kwh.abs().max(),
            "price_gate_rate": frame.price_gate.mean(),
            **{f"{name}_sum": frame[name].sum() for name in ("R1", "R2", "R3", "R4")}}


def evaluate(output, folder, cfg, case, algorithm, seed, model=None):
    tables, scores = [], []
    for block in BLOCKS:
        data = pd.read_csv(output / "data" / f"{block}.csv")
        env = DispatchEnv(data, cfg, case)
        obs, _ = env.reset(seed=seed)
        rows = []
        for hour in range(len(data)):
            if model is None:
                demand = data.h2_demand_kw.iloc[hour]
                action = np.array([2 * demand / cfg["plant_max_kwh"] - 1, 1], dtype=np.float64)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, _, done, info = env.step(action)
            if done != (hour == len(data) - 1):
                raise RuntimeError("Unexpected evaluation horizon")
            rows.append(info)
        frame = pd.DataFrame(rows).assign(block=block, timestamp=data.timestamp)
        scores.append({"algorithm": algorithm, "case": case, "seed": seed, "block": block, **summarize(frame)})
        tables.append(frame)
        env.close()
    pd.concat(tables, ignore_index=True).to_csv(folder / "dispatch.csv.gz", index=False)
    pd.DataFrame(scores).to_csv(folder / "metrics.csv", index=False)


def train(output, cfg, algorithm, case, seed):
    import torch
    from stable_baselines3 import A2C, PPO, SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    class Progress(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 2048 == 0:
                print(f"{self.num_timesteps}/{cfg['timesteps']} steps  {time.perf_counter() - started:.1f}s", flush=True)
            return True

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = output / f"{algorithm}_{case}_{seed}"
    folder.mkdir(exist_ok=True)
    if (folder / "training.json").exists():
        return
    data = pd.read_csv(output / "data" / "train.csv")
    env = Monitor(DispatchEnv(data, cfg, case), str(folder / "episodes.monitor.csv"))
    cls = {"A2C": A2C, "PPO": PPO, "SAC": SAC}[algorithm]
    # A2C's policy constructor mutates optimizer kwargs.
    parameters = json.loads(json.dumps(cfg["algorithms"][algorithm]))
    model = cls("MlpPolicy", env, seed=seed, device="cpu", **parameters)
    started = time.perf_counter()
    model.learn(total_timesteps=cfg["timesteps"], callback=Progress())
    elapsed = time.perf_counter() - started
    model.save(folder / "model.zip")
    env.close()
    evaluate(output, folder, cfg, case, algorithm, seed, model)
    write_json(folder / "training.json", {"algorithm": algorithm, "case": case, "seed": seed,
                                          "timesteps": model.num_timesteps, "training_seconds": elapsed,
                                          "updates": model._n_updates})


def run(output, cfg, workers):
    output.mkdir(parents=True, exist_ok=True)
    config_file = output / "config.json"
    fidelity = {name: sha256(ROOT / name) for name in ("experiment.py", "env.py")}
    if config_file.exists():
        if json.loads(config_file.read_text(encoding="utf-8")) != cfg or json.loads(
            (output / "runtime.json").read_text(encoding="utf-8")
        )["source_hashes"] != fidelity:
            raise ValueError("Use a new output directory after changing configuration or code")
    else:
        write_json(config_file, cfg)
        write_json(output / "runtime.json", {"python": sys.version, "device": "cpu", "torch_threads_per_run": 1,
                   "source_hashes": fidelity, "packages": {name: importlib.metadata.version(name)
                   for name in ("gymnasium", "stable-baselines3", "torch", "numpy", "pandas", "matplotlib")}})
    prepare_data(output, cfg)
    jobs = [("SAC", "III", seed) for seed in cfg["seeds"]]
    jobs += [("PPO", case, seed) for case in ("III", "Base", "I", "II") for seed in cfg["seeds"]]
    jobs += [("A2C", "III", seed) for seed in cfg["seeds"]]

    def call(job):
        algorithm, case, seed = job
        tag = f"{algorithm}_{case}_{seed}"
        if (output / tag / "training.json").exists():
            return tag
        with (output / f"{tag}.log").open("w", encoding="utf-8") as log:
            command = [sys.executable, str(Path(__file__).resolve()), "--out", str(output), "--job", algorithm, case, str(seed)]
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, check=True,
                           env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        return tag

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(call, job) for job in jobs]):
            print(f"Complete {future.result()}", flush=True)
    rule = output / "Rule_III_0"
    rule.mkdir(exist_ok=True)
    evaluate(output, rule, cfg, "III", "Rule", 0)
    metrics = pd.concat([pd.read_csv(folder / "metrics.csv") for folder in sorted(output.iterdir())
                         if (folder / "metrics.csv").is_file()], ignore_index=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    training = [json.loads((folder / "training.json").read_text(encoding="utf-8")) for folder in sorted(output.iterdir())
                if (folder / "training.json").is_file()]
    pd.DataFrame(training).to_csv(output / "training.csv", index=False)
    write_json(output / "complete.json", {"policy_runs": len(training), "metric_rows": len(metrics)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "main")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--job", nargs=3, metavar=("ALGORITHM", "CASE", "SEED"))
    args = parser.parse_args()
    output = args.out.resolve()
    if args.job:
        algorithm, case, seed = args.job
        cfg = json.loads((output / "config.json").read_text(encoding="utf-8"))
        train(output, cfg, algorithm, case, int(seed))
        return
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if args.steps is not None:
        if args.steps < 2048 or args.steps % 2048:
            parser.error("--steps must be a positive multiple of 2048 for matched budgets")
        cfg["timesteps"] = args.steps
    run(output, cfg, args.workers)


if __name__ == "__main__":
    main()
