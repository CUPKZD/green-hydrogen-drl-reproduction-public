"""Verify historical linear replays and summarize paired comparisons."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment import printed

HERE = Path(__file__).resolve().parent
GROUPS = ["project", "scenario", "policy", "seed", "stage", "mode", "deployment"]
METRICS = ["hydrogen_kg", "hydrogen_revenue_krw", "profit_krw", "reward", "mean_load_kw",
           "demand_mae_kw", "grid_import_kwh", "grid_export_kwh", "negative_pct", "zero_pct",
           "off_positive_pct"]


def verify_historical(project):
    local = pd.read_csv(HERE / project / "frozen_hourly.csv.gz")
    linear = local[local["mode"].eq("linear")].copy()
    root = HERE.parent / project / "results"
    checkpoints = []
    if project == "R1":
        keys = ["policy", "scenario", "seed", "split"]
        for (policy, scenario, seed, split), block in linear.groupby(keys):
            filename = root / "main/evaluations" / f"{policy}_{scenario}_seed{seed}_{split}.csv"
            previous = pd.read_csv(filename).rename(columns={"action_electrolyzer": "action_load", "action_ess": "action_battery"})
            checkpoints.append((block, previous, ["step", "P_total", "H_prod"]))
    else:
        for folder in ("algorithm_comparison", "r2_main"):
            in_comparison = folder == "algorithm_comparison"
            block = linear[linear.scenario.eq("algorithms").eq(in_comparison)].copy()
            if not in_comparison:
                block["policy"] = block["scenario"]
            previous = pd.read_csv(root / folder / "hourly.csv")
            previous = previous.loc[previous.split.str.startswith("test_")]
            if not in_comparison:
                previous = previous.loc[previous.policy.isin(block.policy.unique())]
            keys = ["split", "policy", "seed", "date", "hour"]
            block = block.rename(columns={"period": "date"}).sort_values(keys)
            previous = previous.sort_values(keys)
            assert block[keys].reset_index(drop=True).equals(previous[keys].reset_index(drop=True))
            checkpoints.append((block, previous, ["actual_kw", "hydrogen_kg"]))
    differences = []
    for actual, previous, metrics in checkpoints:
        columns = metrics + ["action_load", "action_battery", "grid_import_kw", "grid_export_kw", "soc", "profit_krw", "reward"]
        np.testing.assert_allclose(actual[columns], previous[columns], atol=1e-6, rtol=1e-7)
        differences.append(np.abs(actual[columns].to_numpy() - previous[columns].to_numpy()).max())
    return {"original_linear_hours_verified": len(linear), "max_abs_difference": max(differences)}


def collect():
    frames, audit = [], {}
    for project in ("R1", "R2"):
        output = HERE / project
        expected = {"R1": (21 * 3 * 5, 6 * 3), "R2": (17 * 60 * 5, 6 * 60)}
        files = sorted((output / "retrained").glob("*/metrics.csv"))
        frozen = pd.read_csv(output / "frozen_metrics.csv")
        retrained = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
        assert len(files) == 6 and (len(frozen), len(retrained)) == expected[project]
        combined = pd.concat([frozen, retrained], ignore_index=True)
        audit[project] = {
            **verify_historical(project),
            "evaluated_episodes_including_fixed_action_replay": len(combined),
            "power_balance_max_abs_kw": combined.power_error_max_kw.max(),
            "soc_update_max_abs": combined.soc_error_max.max(),
            "profit_max_abs_krw": combined.profit_error_max_krw.max(),
        }
        frames.append(combined)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(HERE / "episode_metrics.csv", index=False)
    for name in ("negative", "zero", "off_positive"):
        source = {"negative": "negative_h2_hours", "zero": "zero_h2_hours", "off_positive": "off_positive_h2_hours"}[name]
        frame[f"{name}_pct"] = frame[source] / frame.hours * 100
    closed = frame.loc[frame.deployment.eq("closed_loop") & frame["mode"].eq("linear")]
    reference = pd.concat([closed, closed.assign(deployment="fixed_actions")])
    baseline_keys = GROUPS[:4] + ["deployment", "split", "period"]
    ref = reference[baseline_keys + METRICS]
    paired = frame.merge(ref, on=baseline_keys, how="left", suffixes=("", "_linear"), validate="many_to_one")
    assert paired[[f"{m}_linear" for m in METRICS]].notna().all().all()
    for metric in METRICS:
        paired[f"delta_{metric}"] = paired[metric] - paired[f"{metric}_linear"]
    paired.to_csv(HERE / "paired_episode_metrics.csv.gz", index=False)
    columns = METRICS + [f"{metric}_linear" for metric in METRICS] + [f"delta_{metric}" for metric in METRICS]
    seeds = paired.groupby(GROUPS)[columns].mean().reset_index()
    seeds.to_csv(HERE / "by_seed.csv", index=False)
    grouped = seeds.groupby([key for key in GROUPS if key != "seed"])
    policy = grouped[columns].mean()
    policy["seeds"] = grouped.size()
    policy["hydrogen_change_pct"] = policy.delta_hydrogen_kg / policy.hydrogen_kg_linear * 100
    policy.to_csv(HERE / "by_policy.csv")
    (HERE / "verification.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return policy.reset_index()


def plot_equation():
    energy = np.linspace(0, 1000, 2001)
    mass = printed(energy)
    floored = np.maximum(mass, 0)
    floored[0] = 0
    pd.DataFrame(dict(energy_kwh=energy, linear_kg=energy / 52, printed_kg=mass,
                      zero_floor_kg=floored)).to_csv(HERE / "equation_curve.csv", index=False)
    fig, panels = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, limit in zip(panels, (1000, 180)):
        ax.plot(energy, energy / 52, label="Linear (52 kWh/kg)", color="#126879", linewidth=2)
        ax.plot(energy, mass, label="Printed Eq. (13)", color="#a42b33", linewidth=2)
        ax.plot(energy, floored, label="With zero floor", color="#d48a1e", linestyle="--", linewidth=1.7)
        ax.set(xlim=(0, limit), xlabel="Electricity input (kWh per step)")
        ax.set_ylim(-1350, 60) if limit == 1000 else ax.set_ylim(-2.8, 4)
        ax.axhline(0, color="#606d77", linewidth=.7)
        ax.grid(alpha=.22)
    panels[0].set(ylabel="Hydrogen (kg per step)", title="R1/R2 operating range")
    panels[0].scatter([475], [9], color="#222222", marker="x", s=45, zorder=5, label="Approx. Fig. 2 endpoint")
    panels[0].legend(loc="lower left", fontsize=8)
    panels[1].set(title="Low-input detail")
    peak = energy[mass.argmax()]
    panels[1].scatter([peak], [printed(peak)], color="#a42b33", s=25, zorder=5)
    fig.savefig(HERE / "equation_curve.png", dpi=180)
    plt.close(fig)


def plot_deployment(policy):
    fig, panels = plt.subplots(2, 2, figsize=(10, 6.3), layout="constrained")
    for row, project in enumerate(("R1", "R2")):
        scenario = "case3" if project == "R1" else "profit_tracking"
        block = policy[(policy.project == project) & (policy.scenario == scenario) &
                       (policy.policy == "ppo") & (policy.deployment == "closed_loop")]
        indexed = block.set_index(["stage", "mode"])
        order = [("frozen", "linear"), ("frozen", "printed"), ("retrained", "printed"),
                 ("frozen", "zero_floor"), ("retrained", "zero_floor")]
        labels = ["Linear", "Printed\nfrozen", "Printed\nretrained", "Floor\nfrozen", "Floor\nretrained"]
        colors = ["#126879", "#a42b33", "#d37778", "#b47414", "#e0b25d"]
        block = indexed.loc[order]
        for col, (field, unit) in enumerate([
            ("hydrogen_kg", "Hydrogen (kg)"), ("demand_mae_kw", "Demand MAE (kW)")
        ]):
            ax = panels[row, col]
            ax.bar(labels, block[field], color=colors)
            ax.axhline(0, color="#606d77", linewidth=.7)
            ax.set_title(f"{project} PPO · " + ("720 h test block" if project == "R1" else "24 h test day"))
            ax.set_ylabel(unit)
            ax.grid(axis="y", alpha=.24)
    fig.savefig(HERE / "ppo_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_equation()
    plot_deployment(collect())
