"""Validate matched experiments, compute paired effects, and replay fixed actions."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from run import BASELINE, BLOCKS, OUTPUT, evaluate, metrics, protocol, score_baseline, write_json
from controlled_env import ControlledEnv
from extend_budget import LEVELS


ALGOS = ("PPO", "SAC", "A2C")
STAGES = ("R3", "R4.1", "R4.2", "R4.3", "R4.3_cash", "R4.4", "R4.5")
LABELS = {"R3": "R3 原式", "R4.1": "产氢", "R4.2": "需求", "R4.3": "光伏",
          "R4.3_cash": "仅加现金流", "R4.4": "价格换算", "R4.5": "SOC",
          "only_tracking": "仅需求", "only_renewable": "仅光伏", "only_cash": "仅现金流",
          "only_gate": "仅价格换算", "only_soc": "仅 SOC", "tracking_probe": "需求权重 2",
          "budget_x4": "权重 1 · 四倍步数", "budget_tracking_x4": "权重 2 · 四倍步数"}
COMPARISONS = tuple(("阶梯", a, b) for a, b in zip(STAGES, STAGES[1:])) + tuple(
    ("单因素", "R3", v) for v in ("R4.1", "only_tracking", "only_renewable", "only_cash", "only_gate", "only_soc"))


def read_validation():
    """Use July only to nominate a training follow-up after the staged PPO runs."""
    cfg, design = protocol()
    rows = [pd.read_csv(OUTPUT / f"{stage}_PPO_{seed}" / "metrics.csv")
            for stage in STAGES[1:] for seed in cfg["seeds"]]
    data = pd.concat(rows, ignore_index=True)
    fields = ["active_mae_kwh", "tracking_rate", "off_demand_kwh", "pv_to_load_kwh",
              "comparable_profit_krw", "gate_rate", "soc_error_hours"]
    means = data[data.block.eq(design["validation_block"])].groupby("variant")[fields].mean()
    means.to_csv(OUTPUT / "validation_stages.csv")
    print(means.round(3).to_string())
    return means


def load_metrics(cfg, design):
    """Gather frozen R3 rollouts and all R4 runs in the matched design."""
    import torch
    from stable_baselines3 import A2C, PPO, SAC

    torch.set_num_threads(1)
    classes = {"A2C": A2C, "SAC": SAC, "PPO": PPO}
    results, curves, runtimes, checks = [], [], [], []
    expected = [(v, "PPO", seed) for v in design["variants"] for seed in cfg["seeds"]]
    expected += [("R4.5", algo, seed) for algo in ("SAC", "A2C") for seed in cfg["seeds"]]
    probe = (OUTPUT / "probe.json").exists()
    budget = (OUTPUT / "budget_probe.json").exists()
    if probe:
        expected += [("tracking_probe", "PPO", seed) for seed in cfg["seeds"]]
    if budget:
        expected += [(variant, "PPO", seed) for variant in LEVELS for seed in cfg["seeds"]]
    followups = {"tracking_probe", *LEVELS}
    day_data = pd.read_csv(BASELINE / "data" / "august.csv")
    for variant, algo, seed in expected:
        folder = OUTPUT / f"{variant}_{algo}_{seed}"
        stamp = json.loads((folder / "training.json").read_text(encoding="utf-8"))
        expected_steps = cfg["timesteps"] * (4 if variant in LEVELS else 1)
        assert stamp["timesteps"] == expected_steps
        assert stamp["tracking_weight"] == LEVELS.get(variant, 2 if variant == "tracking_probe" else 1)
        assert (variant, algo, seed) == (stamp["variant"], stamp["algorithm"], stamp["seed"])
        expected_changes = design["variants"]["R4.5" if variant in followups else variant]
        assert stamp["changes"] == expected_changes
        steps = pd.read_csv(folder / "episodes.monitor.csv", skiprows=1)
        assert len(steps) == expected_steps // cfg["episode_hours"] and steps.l.eq(cfg["episode_hours"]).all()
        if variant == "R4.5":
            curves.append(pd.DataFrame({"algorithm": algo, "seed": seed, "episode": np.arange(len(steps)) + 1,
                                        "reward": steps.r, "rolling10": steps.r.rolling(10).mean()}))
        r = pd.read_csv(folder / "metrics.csv")
        frame = pd.read_csv(folder / "dispatch.csv.gz")
        assert set(frame.block) == set(r.block) == set(BLOCKS) and len(r) == len(BLOCKS)
        assert frame.groupby("block").size().eq(cfg["episode_hours"]).all()
        assert frame.SOC.between(cfg["soc_min"], cfg["soc_max"]).all()
        np.testing.assert_allclose(frame.P_pv + frame.P_ess + frame.P_grid, frame.P_total, atol=1e-8, rtol=0)
        parts = ["training_profit", "training_hydrogen", "training_renewable", "training_tracking"]
        np.testing.assert_allclose(frame.reward, frame[parts].sum(axis=1), atol=1e-10, rtol=0)
        if "hydrogen" in expected_changes:
            np.testing.assert_allclose(frame.H_prod, frame.P_total/design["specific_energy_kwh_kg"], atol=1e-9, rtol=0)
        if "soc" in expected_changes:
            flow = (-frame.P_ess.clip(upper=0)) * cfg["eta_charge"] - frame.P_ess.clip(lower=0) / cfg["eta_discharge"]
            np.testing.assert_allclose(frame.SOC-frame.SOC_before, flow/cfg["ess_capacity_kwh"], atol=1e-10, rtol=0)
        for block, interval in frame.groupby("block"):
            assert interval.hour.tolist() == list(range(cfg["episode_hours"]))
            computed = metrics(interval)
            recorded = r.loc[r.block == block, list(computed)].to_numpy()[0]
            np.testing.assert_allclose(recorded, list(computed.values()), atol=1e-6, rtol=1e-9)
        model = classes[algo].load(folder / "model.zip", device="cpu")
        env = ControlledEnv(day_data, cfg, expected_changes, design["specific_energy_kwh_kg"], stamp["tracking_weight"])
        obs, _ = env.reset(seed=seed)
        for row in frame[frame.block == "august"].head(24).itertuples():
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, _, _, item = env.step(action)
            np.testing.assert_allclose([item["P_total"], item["P_ess"], item["H_prod"], item["SOC"], reward],
                                       [row.P_total, row.P_ess, row.H_prod, row.SOC, row.reward], atol=1e-8, rtol=0)
        env.close()
        results.append(r)
        runtimes.append(stamp)
        checks.append({"variant": variant, "algorithm": algo, "seed": seed, "hours_audited": len(frame),
                       "max_balance_error_kwh": frame.balance_kwh.abs().max(), "model_replayed_hours": 24})
    baseline = []
    operating = []
    for algo in ALGOS:
        for seed in cfg["seeds"]:
            folder = BASELINE / f"{algo}_III_{seed}"
            frame = score_baseline(pd.read_csv(folder / "dispatch.csv.gz"), cfg, design["specific_energy_kwh_kg"])
            for block, group in frame.groupby("block"):
                baseline.append({"variant": "R3", "algorithm": algo, "seed": seed, "block": block, **metrics(group)})
    for rule in ("stop", "demand", "pv_demand"):
        for variant, changes in {"R3": [], **design["variants"]}.items():
            frame = evaluate(cfg, design, changes, 1, rule=rule)
            for block, group in frame.groupby("block"):
                operating.append({"variant": variant, "rule": rule, "block": block, **metrics(group)})
    return (pd.concat([pd.DataFrame(baseline), *results], ignore_index=True), pd.concat(curves, ignore_index=True),
            pd.DataFrame(runtimes), pd.DataFrame(checks), pd.DataFrame(operating))


def paired(data, probe, budget):
    rows = []
    comparisons = COMPARISONS + (("追加实验", "R4.5", "tracking_probe"),) if probe else COMPARISONS
    if budget:
        comparisons += (("训练预算", "R4.5", "budget_x4"), ("训练预算", "tracking_probe", "budget_tracking_x4"),
                        ("四倍预算下的权重", "budget_x4", "budget_tracking_x4"))
    columns = ("active_mae_kwh", "tracking_rate", "demand_coverage", "off_demand_kwh", "pv_to_load_kwh",
               "comparable_profit_krw", "grid_buy_kwh", "common", "soc_error_hours")
    for kind, a, b in comparisons:
        for col in columns:
            left = data[(data.variant == a) & (data.algorithm == "PPO")].set_index(["seed", "block"])[col]
            right = data[(data.variant == b) & (data.algorithm == "PPO")].set_index(["seed", "block"])[col]
            assert set(left.index) == set(right.index)
            for (seed, block), delta in (right - left).items():
                rows.append(dict(comparison=kind, before=a, after=b, metric=col, seed=seed, block=block, delta=delta))
    return pd.DataFrame(rows)


def price_stress(cfg, design):
    """Freeze July demand-serving actions and change only the hydrogen price level."""
    rows = []
    block = design["validation_block"]
    data = pd.read_csv(BASELINE / "data" / f"{block}.csv")
    full = design["variants"]["R4.5"]
    for multiplier in (0.30, 0.60, 1.00):
        alternative = data.assign(h2_price_krw_kg=data.h2_price_krw_kg * multiplier)
        for setting, changes in (("direct", [x for x in full if x != "gate"]), ("converted", full)):
            env = ControlledEnv(alternative, cfg, changes, design["specific_energy_kwh_kg"])
            env.reset()
            records = [env.step(np.array([2 * demand/cfg["plant_max_kwh"] - 1, 1], dtype=np.float64))[4]
                       for demand in alternative.h2_demand_kw]
            rows.append({"block": block, "hydrogen_price_multiplier": multiplier, "gate": setting,
                         **metrics(pd.DataFrame(records))})
            env.close()
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.validation_only:
        read_validation()
        return
    cfg, design = protocol()
    results, curves, runtimes, audit, rules = load_metrics(cfg, design)
    effects = paired(results, (OUTPUT / "probe.json").exists(), (OUTPUT / "budget_probe.json").exists())
    stress = price_stress(cfg, design)
    for name, frame in {"metrics": results, "matched_differences": effects, "learning_curves": curves,
                        "training_runs": runtimes, "audit_hours": audit, "fixed_action_replay": rules,
                        "price_stress": stress}.items():
        frame.to_csv(OUTPUT / f"{name}.csv", index=False)
    heldout = results[results.block.isin(design["heldout_blocks"])]
    heldout.groupby(["variant", "algorithm"]).mean(numeric_only=True).drop(columns="seed").to_csv(OUTPUT / "heldout_means.csv")
    write_json(OUTPUT / "audit.json", {"trained_runs": len(runtimes), "new_evaluation_hours": int(audit.hours_audited.sum()),
               "replayed_model_hours": int(audit.model_replayed_hours.sum()),
               "max_balance_error_kwh": audit.max_balance_error_kwh.max(), "paired_deltas": len(effects)})


if __name__ == "__main__":
    main()
