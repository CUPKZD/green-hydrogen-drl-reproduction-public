"""Train two PPO reward variants and evaluate frozen policies on held-out days."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from env import COLUMNS, DispatchEnv

ROOT = Path(__file__).resolve().parent
SPLITS = {
    "train": ("train_june", "train"),
    "validation": ("validation_july", "test_2026"),
    "test_august": ("test_august", "test_2027"),
    "test_september": ("test_september", "test_2028"),
}


def read_data():
    provenance = json.loads((ROOT / "data/r1_source_manifest.json").read_text(encoding="utf-8"))
    result = {}
    all_dates = set()
    for split, (name, r1_key) in SPLITS.items():
        path = ROOT / "data" / f"{name}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != provenance["blocks"][r1_key]["sha256"]:
            raise ValueError(f"Data hash differs from the R1 source manifest: {path}")
        frame = pd.read_csv(path)
        stamp = pd.to_datetime(frame.timestamp, utc=True).dt.tz_convert("Asia/Seoul")
        date = stamp.dt.strftime("%Y-%m-%d")
        if set(date) & all_dates:
            raise ValueError("Dates overlap across training, validation or testing.")
        all_dates.update(date)
        days = {}
        for day, block in frame.groupby(date, sort=True):
            hours = stamp.loc[block.index].dt.hour.to_list()
            values = block[COLUMNS].to_numpy(dtype=float)
            if hours != list(range(24)) or not np.isfinite(values).all() or (values[:, :2] < 0).any():
                raise ValueError(f"Invalid day: {day}")
            days[day] = values
        result[split] = days
    return result


def evaluate(config, days, split, name, seed, model=None):
    dates = list(days)
    env = DispatchEnv(list(days.values()), config, config["tracking_weight"].get(name, 1))
    rows = []
    for index, date in enumerate(dates):
        obs, _ = env.reset(options={"day": index})
        for _ in range(config["horizon"]):
            action = (model.predict(obs, deterministic=True)[0] if model is not None
                      else env.rule_action(use_battery=name == "battery_rule"))
            obs, _, _, _, info = env.step(action)
            rows.append(dict(split=split, policy=name, seed=seed, date=date,
                             action_load=action[0], action_battery=action[1], **info))
    env.close()
    return pd.DataFrame(rows)


def save_metrics(frame, config, root):
    d = config["device"]
    dt = d["dt_hours"]
    power_error = (frame.pv_kw + frame.discharge_kw + frame.grid_import_kw
                   - frame.actual_kw - frame.charge_kw - frame.grid_export_kw - frame.curtail_kw)
    expected_soc = frame.soc_before + (frame.charge_kw * d["eta_charge"]
                   - frame.discharge_kw / d["eta_discharge"]) * dt / d["battery_kwh"]
    expected_profit = frame.hydrogen_kg * frame.h2_price + (
        frame.grid_export_kw * frame.sell_price - frame.grid_import_kw * frame.buy_price) * dt
    audit = {
        "hourly_rows": len(frame),
        "power_balance_max_abs_kw": float(power_error.abs().max()),
        "soc_update_max_abs": float((expected_soc - frame.soc).abs().max()),
        "profit_max_abs_krw": float((expected_profit - frame.profit_krw).abs().max()),
        "soc_min": float(frame.soc.min()),
        "soc_max": float(frame.soc.max()),
        "simultaneous_grid_trade_hours": int(((frame.grid_import_kw > 0) & (frame.grid_export_kw > 0)).sum()),
        "simultaneous_charge_discharge_hours": int(((frame.charge_kw > 0) & (frame.discharge_kw > 0)).sum()),
    }
    if (audit["power_balance_max_abs_kw"] > 1e-8 or audit["soc_update_max_abs"] > 1e-9
            or audit["profit_max_abs_krw"] > 1e-7 or audit["soc_min"] < d["soc_min"] - 1e-9
            or audit["soc_max"] > d["soc_max"] + 1e-9 or audit["simultaneous_grid_trade_hours"]
            or audit["simultaneous_charge_discharge_hours"]):
        raise RuntimeError(f"Physical audit failed: {audit}")
    (root / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    daily = (frame.assign(failed=frame.tracking_error_kw > frame.demand_kw * .1 + 1e-8,
                          soc_boundary=np.isclose(frame.soc, d["soc_min"], atol=1e-8, rtol=0)
                          | np.isclose(frame.soc, d["soc_max"], atol=1e-8, rtol=0))
             .groupby(["split", "policy", "seed", "date"], sort=True)
             .agg(profit_krw=("profit_krw", "sum"), hydrogen_kg=("hydrogen_kg", "sum"),
                  demand_mae_kw=("tracking_error_kw", "mean"), failed_hours=("failed", "sum"),
                  import_kwh=("grid_import_kw", "sum"), export_kwh=("grid_export_kw", "sum"),
                  curtail_kwh=("curtail_kw", "sum"), boundary_hours=("soc_boundary", "sum"),
                  terminal_soc=("soc", "last"))
             .reset_index())
    daily.to_csv(root / "daily_metrics.csv", index=False)
    test = daily[daily.split.str.startswith("test_")]
    metrics = list(daily.columns[4:])
    per_seed = test.groupby(["policy", "seed"])[metrics].mean()
    per_seed.to_csv(root / "test_by_seed.csv")
    summary = per_seed.groupby("policy").agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    summary.to_csv(root / "test_summary.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="r2_main", help="New name beneath results/")
    parser.add_argument("--smoke", action="store_true", help="Run only 2048 steps per reward and one seed")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("--name must be a simple directory name")
    packages = {p: version(p) for p in ("gymnasium", "stable-baselines3", "torch", "pandas", "numpy", "matplotlib")}
    if sys.version_info[:2] != (3, 12) or packages["gymnasium"] != "1.3.0" or packages["stable-baselines3"] != "2.9.0":
        raise RuntimeError("Use the R2 locked environment.")
    config = json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))
    if args.smoke:
        config.update(seeds=[42], timesteps=2048)
    data = read_data()
    root = ROOT / "results" / args.name
    root.mkdir(parents=True, exist_ok=False)
    (root / "protocol.json").write_text(json.dumps({
        "config": config, "python": sys.version, "packages": packages,
        "splits": {key: list(days) for key, days in data.items()},
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in ("env.py", "experiment.py", "uv.lock")},
        "notes": "Same budgets, seeds and initial SOC. Test months used for final assessment. No tuning or model selection."
    }, indent=2), encoding="utf-8")

    torch.set_num_threads(1)
    evaluation = []
    for name, weight in config["tracking_weight"].items():
        for seed in config["seeds"]:
            run = root / f"{name}_seed{seed}"
            run.mkdir()
            with Monitor(DispatchEnv(list(data["train"].values()), config, weight), str(run / "episodes")) as env:
                model = PPO("MlpPolicy", env, seed=seed, device="cpu", **config["ppo"])
                model.learn(total_timesteps=config["timesteps"])
                model.save(run / "model.zip")
                actual = model.num_timesteps
            (run / "training.json").write_text(json.dumps({"seed": seed, "tracking_weight": weight,
                "requested_steps": config["timesteps"], "actual_steps": actual}, indent=2), encoding="utf-8")
            frozen = PPO.load(run / "model.zip", device="cpu")
            for split, days in data.items():
                if split != "train":
                    evaluation.append(evaluate(config, days, split, name, seed, frozen))
            print(f"{name}, seed {seed}: {actual} environment steps", flush=True)

    for name in ("battery_rule", "no_battery_rule"):
        for split, days in data.items():
            if split != "train":
                evaluation.append(evaluate(config, days, split, name, -1))
    frame = pd.concat(evaluation, ignore_index=True)
    frame.to_csv(root / "hourly.csv", index=False)
    save_metrics(frame, config, root)


if __name__ == "__main__":
    main()
