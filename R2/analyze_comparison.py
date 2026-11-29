"""Draw a shared-axis learning curve and derive evidence for the comparison report."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from analyze import apply_style
from experiment import ROOT

LABELS = {"ppo": "PPO", "sac": "SAC", "a2c": "A2C",
          "battery_rule": "储能规则", "no_battery_rule": "无储能规则"}
COLORS = {"ppo": "#007C77", "sac": "#B45033", "a2c": "#385A83"}


def learning_plot(run, config):
    seed_curves = []
    fig, ax = plt.subplots(figsize=(11.3, 4), layout="constrained")
    for name in COLORS:
        curves = []
        for seed in config["seeds"]:
            raw = pd.read_csv(run / f"{name}_seed{seed}/episodes.monitor.csv", skiprows=1)
            raw["steps"] = raw.l.cumsum()
            raw["rolling_return"] = raw.r.rolling(25, min_periods=1).mean()
            raw["policy"], raw["seed"] = name, seed
            seed_curves.append(raw)
            curves.append(raw.rolling_return.to_numpy())
        curves = np.asarray(curves)
        center = curves.mean(axis=0)
        spread = curves.std(axis=0, ddof=1)
        ax.plot(raw.steps, center, linewidth=1.8, label=LABELS[name], color=COLORS[name])
        ax.fill_between(raw.steps, center-spread, center+spread, color=COLORS[name], alpha=.15)
    ax.set(xlabel="环境交互步数", ylabel="每 24 小时回合训练回报")
    ax.legend(loc="best", ncol=3, frameon=False)
    ax.set_xlim(0, config["timesteps"])
    fig.savefig(run / "三算法训练曲线.png")
    plt.close(fig)
    pd.concat(seed_curves).to_csv(run / "learning_curves.csv", index=False)


def summarize(run):
    # Monetary decomposition includes export revenue, sale revenue, and import cost.
    test = pd.read_csv(run / "hourly.csv")
    test = test[test.split.str.startswith("test_")].copy()
    test["h2_revenue"] = test.hydrogen_kg * test.h2_price
    test["export_revenue"] = test.grid_export_kw * test.sell_price
    test["import_cost"] = test.grid_import_kw * test.buy_price
    test["reward_cost"] = -test.reward_tracking
    test["pv_onsite_kw"] = test.pv_kw - test.grid_export_kw - test.curtail_kw
    test["load_error_signed"] = test.actual_kw - test.demand_kw
    daily = test.groupby(["policy", "seed", "date"]).agg(
        h2_revenue=("h2_revenue", "sum"), export_revenue=("export_revenue", "sum"),
        import_cost=("import_cost", "sum"), reward_profit=("reward_profit", "sum"),
        reward_cost=("reward_cost", "sum"), net_reward=("reward", "sum"),
        bias_kw=("load_error_signed", "mean"),
        local_pv_kwh=("pv_onsite_kw", "sum"), total_pv_kwh=("pv_kw", "sum"),
    )
    avg = daily.groupby(["policy","seed"]).mean().groupby("policy").mean()
    avg["pv_onsite_fraction"] = avg.local_pv_kwh / avg.total_pv_kwh
    np.testing.assert_allclose(avg.reward_profit - avg.reward_cost, avg.net_reward, atol=1e-10)
    avg.to_csv(run / "test_reward_components.csv")
    original = test[(test.policy == "battery_rule")]
    pv_surplus_sale = original.sell_price
    # This fraction describes incentives under the current linear conversion approximation.
    stats = dict(
        demand_min_kw=float(original.demand_kw.min()),
        demand_max_kw=float(original.demand_kw.max()),
        night_demand_mean_kw=float(original.loc[original.hour.isin([0,1,2,3,4,5,22,23]), "demand_kw"].mean()),
        hydrogen_price_mean=float(original.h2_price.mean()),
        hydrogen_price_min=float(original.h2_price.min()),
        hydrogen_price_max=float(original.h2_price.max()),
        export_higher_than_h2_value_fraction=float((pv_surplus_sale > original.h2_price/52).mean()),
    )
    (run / "test_input_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="algorithm_comparison")
    args = parser.parse_args()
    run = ROOT / "results" / args.name
    config = json.loads((run / "protocol.json").read_text(encoding="utf-8"))["config"]
    apply_style()
    learning_plot(run, config)
    summarize(run)


if __name__ == "__main__":
    main()
