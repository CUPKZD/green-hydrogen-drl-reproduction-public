"""Compare PPO, SAC and A2C with the same R2 tracking objective and data."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from importlib.metadata import version
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import pandas as pd
import torch
from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.monitor import Monitor

from env import DispatchEnv
from experiment import ROOT, evaluate, read_data, save_metrics

MODELS = {"ppo": PPO, "sac": SAC, "a2c": A2C}


def train(task):
    name, seed, config, settings, folder = task
    torch.set_num_threads(1)
    data = read_data()
    folder.mkdir()
    hyperparameters = settings[name]
    with Monitor(DispatchEnv(list(data["train"].values()), config), str(folder / "episodes")) as env:
        model = MODELS[name]("MlpPolicy", env, seed=seed, device="cpu", **deepcopy(hyperparameters))
        start = time.perf_counter()
        model.learn(total_timesteps=config["timesteps"])
        elapsed = time.perf_counter() - start
        if model.num_timesteps != config["timesteps"]:
            raise RuntimeError(f"{name} exceeded the agreed comparison budget.")
        model.save(folder / "model.zip")
        record = dict(policy=name, seed=seed, steps=model.num_timesteps, training_wall_seconds=elapsed,
                      hyperparameters=hyperparameters)
    frozen = MODELS[name].load(folder / "model.zip", device="cpu")
    frames = [evaluate(config, days, split, name, seed, frozen)
              for split, days in data.items() if split != "train"]
    pd.concat(frames, ignore_index=True).to_csv(folder / "hourly.csv", index=False)
    (folder / "training.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"{name}, seed {seed}: {model.num_timesteps} steps, {elapsed:.1f} s", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="algorithm_comparison")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Retain successfully recorded models and retry incomplete runs")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".", "..") or args.workers < 1:
        parser.error("Use a simple result directory name and at least one worker.")
    packages = {p: version(p) for p in ("gymnasium", "stable-baselines3", "torch", "numpy", "pandas")}
    if sys.version_info[:2] != (3, 12) or packages["gymnasium"] != "1.3.0" or packages["stable-baselines3"] != "2.9.0":
        raise RuntimeError("Use the R2 locked environment.")
    config = json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))
    settings = json.loads((ROOT / "configs/algorithm_comparison.json").read_text(encoding="utf-8"))
    settings["ppo"] = config["ppo"]
    data = read_data()
    output = ROOT / "results" / args.name
    output.mkdir(parents=True, exist_ok=args.resume)
    keys = ["env.py", "experiment.py", "compare_algorithms.py", "configs/experiment.json",
            "configs/algorithm_comparison.json", "uv.lock"]
    protocol = dict(config=config, algorithms=settings, tracking_weight=1, workers=args.workers,
                    python=sys.version, packages=packages, splits={k:list(v) for k,v in data.items()},
                    input_sha256={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in keys},
                    budget_unit="environment transitions", final_evaluation="deterministic, no checkpoint selection")
    protocol_path = output / "protocol.json"
    if args.resume:
        previous = json.loads(protocol_path.read_text(encoding="utf-8"))
        for key in ("config", "algorithms", "tracking_weight", "workers", "python", "packages", "splits"):
            if previous[key] != protocol[key]:
                raise RuntimeError(f"Resume rejected because {key} changed.")
        for key in keys:
            if key != "compare_algorithms.py" and previous["input_sha256"][key] != protocol["input_sha256"][key]:
                raise RuntimeError(f"Resume rejected because {key} changed.")
        protocol["initial_comparison_script_sha256"] = previous.get(
            "initial_comparison_script_sha256", previous["input_sha256"]["compare_algorithms.py"])
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    # Interleave algorithms. Timings are concurrent CPU wall times and reflect resource contention.
    tasks = [(name, seed, config, settings, output/f"{name}_seed{seed}") for seed in config["seeds"] for name in MODELS]
    pending = []
    for task in tasks:
        name, seed, _, _, folder = task
        if folder.exists() and args.resume:
            if all((folder / name).is_file() for name in ("training.json", "model.zip", "hourly.csv", "episodes.monitor.csv")):
                continue
            if folder.resolve().parent != output.resolve():
                raise RuntimeError(f"Unexpected incomplete run path: {folder}")
            archived = folder.with_name(folder.name + "_incomplete")
            if archived.exists():
                raise RuntimeError(f"An incomplete run is already archived at {archived}.")
            folder.rename(archived)
        pending.append(task)
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(train, pending))
    records = [json.loads((folder / "training.json").read_text(encoding="utf-8"))
               for *_, folder in tasks]
    pd.DataFrame(records).drop(columns="hyperparameters").to_csv(output / "training_runs.csv", index=False)

    evaluation = [pd.read_csv(folder / "hourly.csv") for *_, folder in tasks]
    for name in ("battery_rule", "no_battery_rule"):
        for split, days in data.items():
            if split != "train":
                evaluation.append(evaluate(config, days, split, name, -1))
    frame = pd.concat(evaluation, ignore_index=True)
    frame.to_csv(output / "hourly.csv", index=False)
    save_metrics(frame, config, output)
    test = frame[frame.split.str.startswith("test_")]
    daily_reward = test.groupby(["policy", "seed", "date"]).reward.sum()
    seed_reward = daily_reward.groupby(["policy", "seed"]).mean().rename("mean_daily_reward")
    seed_reward.to_csv(output / "test_reward_by_seed.csv")
    seed_reward.groupby("policy").agg(["mean", "std"]).to_csv(output / "test_reward_summary.csv")


if __name__ == "__main__":
    main()
