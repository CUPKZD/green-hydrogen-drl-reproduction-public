"""Compare the printed Eq. (13) against the native R1/R2 linear models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.monitor import Monitor

HERE = Path(__file__).resolve().parent
MODES = ("linear", "printed", "zero_floor")
MODELS = {"ppo": PPO, "sac": SAC, "a2c": A2C}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def printed(energy):
    return 0.046 * energy - 0.0003 * energy**2 - 1e-9 * energy**4 + 0.101


def substitute(energy, mode):
    mass = printed(energy)
    if mode == "zero_floor":
        return max(mass, 0.0) if energy > 0 else 0.0
    return mass


def load_project(project):
    root = HERE.parent / project
    sys.path.insert(0, str(root))
    if project == "R1":
        from scripts import experiment as native
    else:
        # The two scripts share a name, so give R2's native script a unique module name.
        import importlib.util
        spec = importlib.util.spec_from_file_location("r2_native_experiment", root / "experiment.py")
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
    return root, native


def build_r1(native, cfg, scenario, data, seed, mode):
    class EquationEnv(native.GreenHydrogenEnv):
        def hydrogen_production(self, power_kw):
            return substitute(power_kw * self.config.dt_hours, mode)

    settings = native.GreenHydrogenEnvConfig(**cfg["environment"], reward_weights=tuple(cfg["scenarios"][scenario]))
    env_class = native.GreenHydrogenEnv if mode == "linear" else EquationEnv
    return env_class(data, settings, seed=seed)


def build_r2(native, cfg, scenario, days, mode):
    class EquationEnv(native.DispatchEnv):
        def step(self, action):
            obs, _, done, truncated, info = super().step(action)
            dt = self.device["dt_hours"]
            mass = substitute(info["actual_kw"] * dt, mode)
            trade = (info["grid_export_kw"] * info["sell_price"] -
                     info["grid_import_kw"] * info["buy_price"]) * dt
            profit = mass * info["h2_price"] + trade
            reward_profit = profit / self.profit_scale
            reward = float(reward_profit + info["reward_tracking"])
            info.update(hydrogen_kg=mass, profit_krw=profit, reward_profit=reward_profit, reward=reward)
            return obs, reward, done, truncated, info

    env_class = native.DispatchEnv if mode == "linear" else EquationEnv
    return env_class(days, cfg, cfg["tracking_weight"].get(scenario, 1))


def run_episode(env, native, project, policy, seed, model=None, actions=None, day=None):
    options = {"day": day} if day is not None else None
    observation, _ = env.reset(seed=max(seed, 0), options=options)
    rows = []
    while True:
        if actions is not None:
            action = actions[len(rows)]
        elif model is not None:
            action = model.predict(observation, deterministic=True)[0]
        elif project == "R1":
            action = native.rule_action(policy, observation, env)
        else:
            action = env.rule_action(use_battery=policy == "battery_rule")
        observation, reward, terminated, truncated, info = env.step(action)
        rows.append({**info, "action_load": float(action[0]), "action_battery": float(action[1])})
        if not np.isfinite(observation).all() or not np.isfinite(reward):
            raise RuntimeError("Non-finite transition")
        if terminated or truncated:
            break
    return pd.DataFrame(rows)


def metrics(frame, project, dt):
    if project == "R1":
        mass, load, demand, price = ("H_prod", "P_total", "h2_demand_kw", "price_h2")
        buy, sell = "price_buy", "price_sell"
        power_error = frame.balance_residual_kw
        soc_error = frame.soc_residual
    else:
        mass, load, demand, price = ("hydrogen_kg", "actual_kw", "demand_kw", "h2_price")
        buy, sell = "buy_price", "sell_price"
        power_error = (frame.pv_kw + frame.discharge_kw + frame.grid_import_kw -
                       frame[load] - frame.charge_kw - frame.grid_export_kw - frame.curtail_kw)
        soc_error = frame.soc - frame.soc_before - (frame.charge_kw * .95 - frame.discharge_kw / .95) * dt / 1000
    trade = (frame.grid_export_kw * frame[sell] - frame.grid_import_kw * frame[buy]) * dt
    profit_error = frame.profit_krw - frame[mass] * frame[price] - trade
    assert power_error.abs().max() < 1e-8 and soc_error.abs().max() < 1e-9
    assert profit_error.abs().max() < 1e-7 and frame.soc.between(.2 - 1e-9, .8 + 1e-9).all()
    return {
        "hours": len(frame) * dt,
        "hydrogen_kg": frame[mass].sum(),
        "hydrogen_revenue_krw": (frame[mass] * frame[price]).sum(),
        "profit_krw": frame.profit_krw.sum(),
        "reward": frame.reward.sum(),
        "negative_h2_hours": (frame[mass] < 0).sum() * dt,
        "zero_h2_hours": (frame[mass] == 0).sum() * dt,
        "off_positive_h2_hours": ((frame[load] == 0) & (frame[mass] > 0)).sum() * dt,
        "mean_load_kw": frame[load].mean(),
        "demand_mae_kw": (frame[load] - frame[demand]).abs().mean(),
        "grid_import_kwh": frame.grid_import_kw.sum() * dt,
        "grid_export_kwh": frame.grid_export_kw.sum() * dt,
        "power_error_max_kw": power_error.abs().max(),
        "soc_error_max": soc_error.abs().max(),
        "profit_error_max_krw": profit_error.abs().max(),
    }


def evaluate(project, native, cfg, datasets, policy, scenario, seed, model, stage, modes):
    hours, totals = [], []
    for split, data in datasets.items():
        day_list = [(None, data)] if project == "R1" else list(enumerate(data))
        for index, period in day_list:
            baseline = None
            for mode in modes:
                if project == "R1":
                    env = build_r1(native, cfg, scenario, data, seed, mode)
                    dt = env.config.dt_hours
                else:
                    env = build_r2(native, cfg, scenario, list(data.values()), mode)
                    dt = env.device["dt_hours"]
                frame = run_episode(env, native, project, policy, seed, model, day=index)
                env.close()
                cases = [("closed_loop", frame)]
                if mode == "linear":
                    baseline = frame
                elif stage == "frozen":
                    # R2 observes no hydrogen/reward. Feedforward policies are exactly invariant.
                    # R1 observes prior hydrogen, so original actions are also replayed separately.
                    load, mass = ("P_total", "H_prod") if project == "R1" else ("actual_kw", "hydrogen_kg")
                    if project == "R1":
                        actions = baseline[["action_load", "action_battery"]].to_numpy()
                        replay = run_episode(env, native, project, policy, seed, actions=actions)
                    else:
                        replay = frame
                    physical = [load, "soc", "grid_import_kw", "grid_export_kw", "action_load", "action_battery"]
                    np.testing.assert_allclose(replay[physical], baseline[physical], atol=1e-8, rtol=0)
                    target = [substitute(energy, mode) for energy in replay[load] * dt]
                    np.testing.assert_allclose(replay[mass], target, atol=1e-9, rtol=0)
                    cases.append(("fixed_actions", replay))
                for deployment, values in cases:
                    labels = dict(project=project, split=split, period=period if index is not None else split,
                                  policy=policy, scenario=scenario, seed=seed, stage=stage, mode=mode,
                                  deployment=deployment)
                    hours.append(values.assign(**labels))
                    totals.append({**labels, **metrics(values, project, dt)})
    return pd.concat(hours, ignore_index=True), pd.DataFrame(totals)


def r1_inputs(root, native):
    cfg = read_json(root / "results/main/experiment_config.json")
    train = native.load_csv_data(root / "data/train.csv")
    tests = {f"test_{seed}": native.load_csv_data(root / f"data/test_{seed}.csv") for seed in cfg["test_data_seeds"]}
    return cfg, train, tests


def frozen_runs(project, root, cfg):
    if project == "R1":
        for scenario in cfg["scenarios"]:
            for algo in MODELS if scenario == "case3" else ("ppo",):
                for seed in cfg["seeds"]:
                    yield algo, scenario, seed, root / "results/main" / f"{algo}_{scenario}_seed{seed}/model.zip"
        for policy in ("rule", "no_storage", "max_h2"):
            yield policy, "case3", 0, None
    else:
        for algo in MODELS:
            for seed in cfg["seeds"]:
                yield algo, "algorithms", seed, root / "results/algorithm_comparison" / f"{algo}_seed{seed}/model.zip"
        for scenario in cfg["tracking_weight"]:
            for seed in cfg["seeds"]:
                yield "ppo", scenario, seed, root / "results/r2_main" / f"{scenario}_seed{seed}/model.zip"
        for policy in ("battery_rule", "no_battery_rule"):
            yield policy, "algorithms", -1, None


def inputs(project, root, native):
    if project == "R1":
        return r1_inputs(root, native)
    cfg = read_json(root / "configs/experiment.json")
    data = native.read_data()
    return cfg, data["train"], {split: days for split, days in data.items() if split.startswith("test")}


def train_one(task):
    project, scenario, seed, mode = task
    torch.set_num_threads(1)
    root, native = load_project(project)
    cfg, training, tests = inputs(project, root, native)
    folder = HERE / project / "retrained" / f"ppo_{scenario}_seed{seed}_{mode}"
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "model.zip"
    if (folder / "metrics.csv").is_file() and model_path.is_file() and (folder / "hourly.csv.gz").is_file():
        return
    if project == "R1":
        env = build_r1(native, cfg, scenario, training, seed, mode)
        kwargs = cfg["algorithms"]["ppo"]
    else:
        env = build_r2(native, cfg, scenario, list(training.values()), mode)
        kwargs = cfg["ppo"]
    start = perf_counter()
    with Monitor(env, str(folder / "episodes")) as monitored:
        model = PPO("MlpPolicy", monitored, seed=seed, device="cpu", **deepcopy(kwargs))
        model.learn(total_timesteps=cfg["timesteps"])
        model.save(model_path)
    expected = ((cfg["timesteps"] + kwargs["n_steps"] - 1) // kwargs["n_steps"]) * kwargs["n_steps"]
    assert model.num_timesteps == expected
    dump_json(folder / "training.json", dict(project=project, scenario=scenario, seed=seed, mode=mode,
              requested_steps=cfg["timesteps"], actual_steps=model.num_timesteps,
              elapsed_seconds=perf_counter() - start, hyperparameters=kwargs))
    frozen = PPO.load(model_path, device="cpu")
    hourly, summary = evaluate(project, native, cfg, tests, "ppo", scenario, seed, frozen, "retrained", [mode])
    hourly.to_csv(folder / "hourly.csv.gz", index=False)
    summary.to_csv(folder / "metrics.csv", index=False)
    print(project, scenario, seed, mode, model.num_timesteps, "steps complete", flush=True)


def run_frozen(project, root, native, cfg, tests, output):
    hours, totals = [], []
    runs = list(frozen_runs(project, root, cfg))
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted((root / "data").glob("*.csv"))}
    for policy, scenario, seed, path in runs:
        model = MODELS[policy].load(path, device="cpu") if path else None
        if path:
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        hourly, summary = evaluate(project, native, cfg, tests, policy, scenario, seed, model, "frozen", MODES)
        hours.append(hourly)
        totals.append(summary)
    pd.concat(hours, ignore_index=True).to_csv(output / "frozen_hourly.csv.gz", index=False)
    pd.concat(totals, ignore_index=True).to_csv(output / "frozen_metrics.csv", index=False)
    dump_json(output / "protocol.json", dict(config=cfg, test_splits=list(tests), modes=MODES, input_sha256=hashes))
    print(project, len(runs), "frozen policies and rules complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=["R1", "R2"])
    parser.add_argument("phase", choices=["frozen", "train"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root, native = load_project(args.project)
    cfg, _, tests = inputs(args.project, root, native)
    output = HERE / args.project
    output.mkdir(exist_ok=True)
    if args.phase == "frozen":
        run_frozen(args.project, root, native, cfg, tests, output)
    else:
        scenario = "case3" if args.project == "R1" else "profit_tracking"
        tasks = [(args.project, scenario, seed, mode) for mode in ("printed", "zero_floor") for seed in cfg["seeds"]]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(train_one, tasks))


if __name__ == "__main__":
    main()
