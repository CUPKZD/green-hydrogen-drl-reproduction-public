"""Uniform rollout, accounting and dispatch metrics."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from baselines import Baseline
from plant import DispatchEnv


def summarize(frame, cfg, design):
    actual, demand = frame.P_total, frame.P_h2
    error = actual-demand
    active = demand > 0
    h2 = frame.H_prod.sum()
    pv = frame.P_pv.sum()
    cap = cfg["ess_capacity_kwh"]
    cycle = (frame.P_ess.clip(lower=0).sum()/cfg["eta_discharge"]
             - frame.P_ess.clip(upper=0).sum()*cfg["eta_charge"])
    flows = frame[["hydrogen_revenue","grid_buy_cost","grid_sale_revenue","comparable_profit_krw",
                   "inventory_value_change","battery_adjusted_cash"]].sum()
    ending = frame.SOC.iloc[-1]
    adjustment = (ending-cfg["soc_initial"])*cap*design["terminal_value_krw_per_stored_kwh"]
    np.testing.assert_allclose(adjustment, flows.inventory_value_change, atol=1e-6, rtol=0)
    return {**flows.to_dict(), "profit_adjusted_krw": flows.comparable_profit_krw+adjustment, "hours": len(frame),
            "active_mae_kwh": error[active].abs().mean(), "active_rmse_kwh": np.sqrt((error[active]**2).mean()),
            "all_rmse_kwh": np.sqrt((error**2).mean()), "tracking_rate": frame.inside_band[active].mean(),
            "coverage": np.minimum(actual,demand).sum()/demand.sum(), "shortfall_kg": (-error.clip(upper=0)).sum()/design["specific_energy_kwh_kg"],
            "excess_kg": error.clip(lower=0).sum()/design["specific_energy_kwh_kg"],
            "off_demand_kwh": actual[~active].sum(), "hard_feasible": bool(error.abs().max() <= 1e-7),
            "hydrogen_kg": h2, "pv_to_load_kwh": frame.pv_to_load_kwh.sum(),
            "pv_direct_fraction": frame.pv_to_load_kwh.sum()/pv if pv else 0.0,
            "grid_sell_kwh": frame.P_surplus.sum(), "grid_buy_kwh": frame.P_deficit.sum(),
            "grid_purchase_cost_per_kg": flows.grid_buy_cost/h2 if h2 else np.nan,
            "grid_net_cost_per_kg": (flows.grid_buy_cost-flows.grid_sale_revenue)/h2 if h2 else np.nan,
            "charge_kwh": (-frame.P_ess.clip(upper=0)).sum(), "discharge_kwh": frame.P_ess.clip(lower=0).sum(),
            "soc_end": ending, "soc_min": frame.SOC.min(), "soc_max": frame.SOC.max(),
            "soc_error_max": frame.soc_flow_residual.abs().max(), "balance_error_max": frame.balance_kwh.abs().max(),
            "equivalent_usable_cycles": cycle/(2*cap*(cfg["soc_max"]-cfg["soc_min"])),
            "common_reward": frame.common_reward.sum(), "training_reward": frame.reward.sum(),
            "decision_us_mean": frame.decision_us.mean(), "decision_us_p95": frame.decision_us.quantile(.95)}


def rollout(data, cfg, design, variant, train, block, *, baseline=None, model=None, fixed=None):
    effective = {**design, "declared_schedule": np.roll(cfg["demand_profile_kwh"],3)} if block == "stress_demand" else design
    env = DispatchEnv(data,cfg,effective,variant,train)
    obs, _ = env.reset()
    started = time.perf_counter()
    policy = Baseline(baseline,train,env) if baseline else None
    plan_seconds = time.perf_counter()-started if baseline == "lp_oracle" else 0.0
    rows = []
    for hour in range(env.horizon):
        start = time.perf_counter_ns()
        if policy is not None:
            action = policy.predict(env)
        elif model is not None:
            action, _ = model.predict(obs,deterministic=True)
        else:
            action = fixed(env)
        elapsed = (time.perf_counter_ns()-start)/1000
        obs, reward, _, done, row = env.step(action)
        if done != (hour == env.horizon-1):
            raise RuntimeError("Unexpected evaluation horizon")
        rows.append({**row,"decision_us":elapsed})
    frame = pd.DataFrame(rows).assign(block=block,timestamp=data.timestamp.to_numpy())
    env.close()
    summary = summarize(frame,cfg,design)
    if variant.get("hard") and not summary["hard_feasible"]:
        raise RuntimeError("Infeasible hard-demand rollout")
    if baseline == "lp_oracle":
        np.testing.assert_allclose(frame.P_ess,policy.plan,atol=1e-7,rtol=0)
        np.testing.assert_allclose(frame.SOC,policy.soc,atol=1e-9,rtol=0)
    summary["planning_seconds"] = plan_seconds
    return frame, summary
