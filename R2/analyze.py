"""Turn a finished R2 experiment into figures and auditable failure cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COLORS = {"profit_only": "#AE4D2E", "profit_tracking": "#007C77",
          "battery_rule": "#375A7F", "no_battery_rule": "#77828E"}
NAMES = {"profit_only": "PPO 利润组", "profit_tracking": "PPO 跟踪组",
         "battery_rule": "储能规则", "no_battery_rule": "无储能规则"}


def apply_style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
                 if name in available), None)
    if font is None:
        raise RuntimeError("Install a CJK font for the Chinese scientific figures.")
    plt.rcParams.update({"font.family": font, "font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .2,
                         "axes.unicode_minus": False, "savefig.dpi": 180})


def learning_figure(run, dest, config):
    points = np.linspace(0, config["timesteps"], 129)[1:]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1), layout="constrained", sharey=False)
    raw = []
    for ax, name in zip(axes, config["tracking_weight"]):
        curves = []
        for seed in config["seeds"]:
            records = pd.read_csv(run / f"{name}_seed{seed}/episodes.monitor.csv", skiprows=1)
            records["steps"] = records.l.cumsum()
            records["return_ma25"] = records.r.rolling(25, min_periods=1).mean()
            records["policy"], records["seed"] = name, seed
            raw.append(records)
            ax.plot(records.steps, records.return_ma25, linewidth=1, alpha=.32, color=COLORS[name])
            curves.append(np.interp(points, records.steps, records.return_ma25))
        curves = np.asarray(curves)
        spread = curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros(len(points))
        avg = curves.mean(axis=0)
        ax.fill_between(points, avg-spread, avg+spread, color=COLORS[name], alpha=.14)
        ax.plot(points, avg, linewidth=2.1, color=COLORS[name])
        ax.set(title=NAMES[name], xlabel="环境交互步数", ylabel="回合训练回报")
        ax.ticklabel_format(axis="x", style="plain")
    fig.savefig(dest / "训练曲线.png")
    plt.close(fig)
    pd.concat(raw).to_csv(dest / "learning_curve.csv", index=False)


def choose_cases(hourly, daily):
    test = daily[daily.split.str.startswith("test_")]
    days = test[test.seed.eq(42)].pivot(index=["split", "date"], columns="policy",
                                     values=["profit_krw", "demand_mae_kw"])
    extra_error = days["demand_mae_kw"]["profit_only"] - days["demand_mae_kw"]["profit_tracking"]
    extra_profit = days["profit_krw"]["profit_only"] - days["profit_krw"]["profit_tracking"]
    eligible = (extra_error > 0) & (extra_profit > 0)
    first = extra_error[eligible].idxmax() if eligible.any() else extra_error.idxmax()
    first_rows = hourly[(hourly.split == first[0]) & (hourly.date == first[1]) & hourly.seed.eq(42)]

    test_hourly = hourly[hourly.split.str.startswith("test_")]
    subset = test_hourly[(test_hourly.policy.eq("profit_tracking") & test_hourly.seed.eq(42))
                         | test_hourly.policy.eq("battery_rule")]
    pair = subset.pivot(index=["split", "date", "hour"], columns="policy", values="tracking_error_kw")
    # Pick the greatest added tracking error on a different test day if possible.
    gap = pair["profit_tracking"] - pair["battery_rule"]
    other_days = gap[gap.index.get_level_values("date") != first[1]]
    second = (other_days if not other_days.empty else gap).idxmax()
    second_rows = subset[(subset.split == second[0]) & (subset.date == second[1])]
    return first_rows, second_rows, first, second, bool(eligible.any())


def case_figure(rows, path, focus=None):
    fig, (power, soc) = plt.subplots(2, 1, figsize=(10.5, 4.9), layout="constrained",
                                    sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    first = rows.drop_duplicates("hour").sort_values("hour")
    power.plot(first.hour, first.demand_kw, "--", color="#253246", label="需求", linewidth=2)
    power.plot(first.hour, first.pv_kw, ":", color="#728295", label="光伏", linewidth=1.6)
    for name, block in rows.groupby("policy", sort=False):
        power.plot(block.hour, block.actual_kw, color=COLORS[name], label=NAMES[name], linewidth=2)
        soc.plot(np.arange(25), np.r_[block.soc_before.iloc[0], block.soc], color=COLORS[name], linewidth=2)
    power.set_ylabel("功率（kW）")
    power.legend(loc="upper left", ncol=2, frameon=True, fontsize=10)
    soc.set(xlabel="当地小时（功率按小时区间，SOC按区间端点）", ylabel="SOC", ylim=(.12, .88))
    soc.axhline(.2, color="#738193", alpha=.5, linewidth=1)
    soc.axhline(.8, color="#738193", alpha=.5, linewidth=1)
    soc.set_xticks(np.arange(0, 25, 3))
    if focus is not None:
        for ax in (power, soc):
            ax.axvspan(focus-.1, focus+.1, color="#AE4D2E", alpha=.2)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="r2_main")
    args = parser.parse_args()
    run = ROOT / "results" / args.name
    summary = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    config = summary["config"]
    dest = run / "analysis"
    dest.mkdir(exist_ok=True)
    apply_style()
    learning_figure(run, dest, config)
    hourly, daily = pd.read_csv(run / "hourly.csv"), pd.read_csv(run / "daily_metrics.csv")
    cases = choose_cases(hourly, daily)
    for index, rows in enumerate(cases[:2], start=1):
        rows.to_csv(dest / f"case_{index}.csv", index=False)
        case_figure(rows, dest / f"案例{index}.png", cases[3][2] if index == 2 else None)
    first, second = cases[2:4]
    metrics1 = daily[(daily.date == first[1]) & daily.seed.eq(42)]
    metrics2 = cases[1][cases[1].hour == second[2]]
    record = {"case1": {"date": first[1], "higher_profit_and_error": cases[4],
                        "daily_metrics": metrics1.to_dict(orient="records")},
              "case2": {"date": second[1], "hour": int(second[2]),
                        "hourly_metrics": metrics2.to_dict(orient="records")}}
    (dest / "cases.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"case1_date": first[1], "case2_date": second[1], "case2_hour": int(second[2])}))


if __name__ == "__main__":
    main()
