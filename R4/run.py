"""Train and evaluate control-variable experiments against the frozen R3 benchmark."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from controlled_env import ControlledEnv, ROOT, R3, operating_values
from experiment import BLOCKS, sha256, write_json


BASELINE = R3 / "results" / "main"
OUTPUT = ROOT / "results"


def protocol():
    cfg = json.loads((BASELINE / "config.json").read_text(encoding="utf-8"))
    design = json.loads((ROOT / "design.json").read_text(encoding="utf-8"))
    return cfg, design


def metrics(frame):
    active = frame.P_h2 > 0
    error = (frame.P_total - frame.P_h2).abs()
    total = frame.P_total.sum()
    return dict(hours=len(frame), objective=frame.reward.sum(), common=frame.common_reward.sum(),
                active_mae_kwh=error[active].mean(), all_mae_kwh=error.mean(),
                tracking_rate=frame.inside_band[active].mean(), demand_coverage=np.minimum(frame.P_total, frame.P_h2).sum() / frame.P_h2.sum(),
                load_kwh=total, off_demand_kwh=frame.P_total[~active].sum(),
                pv_to_load_kwh=frame.pv_to_load_kwh.sum(), grid_buy_kwh=frame.P_deficit.sum(),
                grid_sell_kwh=frame.P_surplus.sum(), charge_kwh=(-frame.P_ess.clip(upper=0)).sum(),
                discharge_kwh=frame.P_ess.clip(lower=0).sum(), comparable_h2_kg=frame.comparable_h2_kg.sum(),
                modeled_h2_kg=frame.H_prod.sum(), negative_h2_hours=int((frame.H_prod < 0).sum()),
                comparable_profit_krw=frame.comparable_profit_krw.sum(), own_profit_krw=frame.R1.sum(),
                gate_rate=frame.price_gate.mean(), soc_error_max=frame.soc_flow_residual.abs().max(),
                soc_error_hours=int((frame.soc_flow_residual.abs() > 1e-7).sum()),
                terminal_soc=frame.SOC.iloc[-1], max_balance_error=frame.balance_kwh.abs().max(),
                **{col: frame[col].sum() for col in ("training_profit", "training_hydrogen", "training_renewable", "training_tracking")})


def score_baseline(frame, cfg, specific_energy):
    rows = [operating_values(row, cfg["plant_max_kwh"], specific_energy) for row in frame.to_dict("records")]
    pv_used, h2, profit, gate, track = np.array(rows).T
    return frame.assign(comparable_h2_kg=h2, pv_to_load_kwh=pv_used, comparable_profit_krw=profit,
                        common_reward=profit/cfg["reward_scales"][0] + h2*gate/cfg["reward_scales"][1] + pv_used/cfg["plant_max_kwh"] + track,
                        training_profit=frame.R1/cfg["reward_scales"][0], training_hydrogen=frame.R2/cfg["reward_scales"][1],
                        training_renewable=frame.R3, training_tracking=frame.R4/cfg["reward_scales"][3])


def evaluate(cfg, design, changes, tracking_weight, model=None, rule=None, seed=0):
    frames = []
    for block in BLOCKS:
        data = pd.read_csv(BASELINE / "data" / f"{block}.csv")
        env = ControlledEnv(data, cfg, changes, design["specific_energy_kwh_kg"], tracking_weight)
        obs, _ = env.reset(seed=seed)
        rows = []
        for hour, (pv, demand) in enumerate(zip(data.pv_kw, data.h2_demand_kw)):
            if model is None:
                power, battery = {"stop": (0, -1), "demand": (demand, 1), "pv_demand": (min(pv, demand), -1)}[rule]
                action = np.array([2 * power / cfg["plant_max_kwh"] - 1, battery], dtype=np.float64)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, _, done, row = env.step(action)
            if done != (hour == len(data)-1):
                raise ValueError("Unexpected episode length")
            rows.append(row)
        env.close()
        frames.append(pd.DataFrame(rows).assign(block=block, timestamp=data.timestamp))
    return pd.concat(frames, ignore_index=True)


def save_metrics(folder, frame, variant, algo, seed):
    scores = [{"variant": variant, "algorithm": algo, "seed": seed, "block": block, **metrics(group)}
              for block, group in frame.groupby("block", sort=False)]
    frame.to_csv(folder / "dispatch.csv.gz", index=False)
    pd.DataFrame(scores).to_csv(folder / "metrics.csv", index=False)


def train(cfg, design, variant, algo, seed, steps, changes, tracking_weight):
    import torch
    from stable_baselines3 import A2C, PPO, SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    class Progress(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 2048 == 0:
                print(f"{self.num_timesteps}/{steps} steps in {time.perf_counter()-start:.1f}s", flush=True)
            return True

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = OUTPUT / f"{variant}_{algo}_{seed}"
    folder.mkdir(exist_ok=True)
    record = {"variant": variant, "algorithm": algo, "seed": seed, "timesteps": steps,
              "changes": changes, "tracking_weight": tracking_weight}
    stamp = folder / "training.json"
    if stamp.exists():
        previous = json.loads(stamp.read_text(encoding="utf-8"))
        if any(previous[k] != value for k, value in record.items()):
            raise ValueError(f"Configuration differs from {stamp}")
        return
    data = pd.read_csv(BASELINE / "data" / "train.csv")
    env = Monitor(ControlledEnv(data, cfg, changes, design["specific_energy_kwh_kg"], tracking_weight),
                  str(folder / "episodes.monitor.csv"))
    cls = {"PPO": PPO, "A2C": A2C, "SAC": SAC}[algo]
    hyper = json.loads(json.dumps(cfg["algorithms"][algo]))
    model = cls("MlpPolicy", env, seed=seed, device="cpu", **hyper)
    start = time.perf_counter()
    model.learn(total_timesteps=steps, callback=Progress())
    training_seconds = time.perf_counter() - start
    if model.num_timesteps != steps:
        raise ValueError("Unexpected number of steps")
    model.save(folder / "model.zip")
    env.close()
    frame = evaluate(cfg, design, changes, tracking_weight, model=model, seed=seed)
    save_metrics(folder, frame, variant, algo, seed)
    write_json(stamp, {**record, "training_seconds": training_seconds, "updates": model._n_updates})


def validate_protocol(cfg, design):
    OUTPUT.mkdir(exist_ok=True)
    manifest = json.loads((BASELINE / "data" / "manifest.json").read_text(encoding="utf-8"))
    hashes = {name: sha256(BASELINE / "data" / f"{name}.csv") for name in BLOCKS}
    if any(manifest[name]["sha256"] != digest for name, digest in hashes.items()):
        raise ValueError("R3 frozen inputs differ from their original checksums")
    packages = {name: importlib.metadata.version(name) for name in ("gymnasium", "stable-baselines3", "torch", "numpy", "pandas")}
    r3_runtime = json.loads((BASELINE / "runtime.json").read_text(encoding="utf-8"))
    if any(r3_runtime["packages"][name] != version for name, version in packages.items()):
        raise ValueError("Run R4 using the same package versions as R3")
    record = {"baseline": cfg, "design": design, "data_hashes": hashes, "runtime": packages,
              "source_hashes": {str(path.relative_to(ROOT.parent)): sha256(path) for path in
                                (ROOT/"run.py", ROOT/"controlled_env.py", ROOT/"design.json", R3/"env.py")}}
    stamp = OUTPUT / "protocol.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != record:
        raise ValueError("R4 protocol has changed")
    write_json(stamp, record)


def enqueue(jobs, workers):
    def call(job):
        variant, algo, seed, tracking_weight = job
        tag = f"{variant}_{algo}_{seed}"
        if (OUTPUT / tag / "training.json").exists():
            return tag
        with (OUTPUT / f"{tag}.log").open("w", encoding="utf-8") as log:
            command = [sys.executable, str(Path(__file__).resolve()), "--job", variant, algo, str(seed), str(tracking_weight)]
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1", "PYTHONDONTWRITEBYTECODE":"1"})
        return tag

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(call, job) for job in jobs]):
            print(f"Complete {future.result()}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--job", nargs=4)
    parser.add_argument("--tracking-probe", type=float)
    args = parser.parse_args()
    cfg, design = protocol()
    if args.job:
        variant, algo, seed, weight = args.job
        key = "R4.5" if variant == "tracking_probe" else variant
        train(cfg, design, variant, algo, int(seed), cfg["timesteps"], design["variants"][key], float(weight))
        return
    validate_protocol(cfg, design)
    seeds = cfg["seeds"]
    if args.tracking_probe is not None:
        choice = OUTPUT / "probe.json"
        probe = {"tracking_weight": args.tracking_probe, "selection_block": design["validation_block"]}
        if choice.exists() and json.loads(choice.read_text(encoding="utf-8")) != probe:
            raise ValueError("A different follow-up has already been registered")
        write_json(choice, probe)
        jobs = [("tracking_probe", "PPO", seed, args.tracking_probe) for seed in seeds]
    else:
        jobs = [("R4.5", "SAC", seed, 1) for seed in seeds]
        jobs += [(v, "PPO", seed, 1) for v in design["variants"] for seed in seeds]
        jobs += [("R4.5", "A2C", seed, 1) for seed in seeds]
    enqueue(jobs, args.workers)


if __name__ == "__main__":
    main()
