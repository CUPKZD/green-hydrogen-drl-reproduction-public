"""Standalone hourly dispatch dynamics and Gymnasium interface."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd

from data import INPUTS


def battery_limits(pv, load, energy, cfg):
    charge = min(max(pv-load, 0.0), max(cfg["soc_max"]*cfg["ess_capacity_kwh"]-energy, 0.0)/cfg["eta_charge"])
    discharge = min(max(load-pv, 0.0), max(energy-cfg["soc_min"]*cfg["ess_capacity_kwh"], 0.0)*cfg["eta_discharge"])
    return charge, discharge


def dispatch(pv, demand, buy, sell, hprice, load, battery_fraction, soc, cfg, design):
    """One-hour conservation. Positive ESS is bus discharge; exports have negative grid sign."""
    cap = cfg["ess_capacity_kwh"]
    before = soc
    potential = min(soc*cap, load-pv)
    charge_headroom = (cfg["soc_max"]-soc)*cap/cfg["eta_charge"]
    discharge_headroom = (soc-cfg["soc_min"])*cap*cfg["eta_discharge"]
    ess = min(max(battery_fraction*potential, -charge_headroom), discharge_headroom)
    residual = pv + ess - load
    surplus, deficit = max(residual, 0.0), max(-residual, 0.0)
    grid = deficit-surplus
    delta = (max(-ess, 0.0)*cfg["eta_charge"] - max(ess, 0.0)/cfg["eta_discharge"]) / cap
    soc = min(max(before+delta, cfg["soc_min"]), cfg["soc_max"])
    h2 = load/design["specific_energy_kwh_kg"]
    hrev, erev, cost = h2*hprice, surplus*sell, deficit*buy
    cash = hrev+erev-cost
    pv_load = min(pv, load)
    gate = hprice/design["specific_energy_kwh_kg"] > sell
    error = abs(load-demand)
    inv_change = (soc-before)*cap*design["terminal_value_krw_per_stored_kwh"]
    battery_cash = erev-cost-max(pv-load, 0.0)*sell+max(load-pv, 0.0)*buy
    return dict(P_pv=pv, P_h2=demand, P_total=load, P_ess=ess, P_grid=grid, SOC=soc, SOC_before=before,
                H_prod=h2, Phi_Ebuy=buy, Phi_Esell=sell, Phi_Hsell=hprice, P_surplus=surplus, P_deficit=deficit,
                balance_kwh=pv+ess+grid-load, soc_flow_residual=soc-before-delta, load_fraction=load/cfg["plant_max_kwh"],
                ess_fraction=battery_fraction, comparable_profit_krw=cash, price_gate=gate, pv_to_load_kwh=pv_load,
                inside_band=error <= .1*demand, hydrogen_revenue=hrev, grid_sale_revenue=erev, grid_buy_cost=cost,
                inventory_value_change=inv_change, battery_cash=battery_cash, battery_adjusted_cash=battery_cash+inv_change)


def terms(row, cfg):
    profit = row["comparable_profit_krw"]/cfg["reward_scales"][0]
    hydrogen = (row["H_prod"] if row["price_gate"] else 0.0)/cfg["reward_scales"][1]
    renewable = row["pv_to_load_kwh"]/cfg["plant_max_kwh"]
    error = abs(row["P_total"]-row["P_h2"])/cfg["plant_max_kwh"]
    return profit, hydrogen, renewable, error


class Forecasts:
    """Current measured inputs plus previous-day persistence and a known daily demand schedule."""

    def __init__(self, train, schedule, horizon):
        self.daily = train.groupby(pd.to_datetime(train.timestamp).dt.hour)[list(INPUTS)].mean().reindex(range(24)).to_numpy()
        self.schedule = np.asarray(schedule, dtype=float)
        self.horizon = horizon

    def window(self, data, hour, local_hour):
        offsets = np.arange(min(self.horizon, len(data)-hour))
        back = hour+offsets-24
        clock = (local_hour+offsets) % 24
        window = self.daily[clock].copy()
        previous = (back >= 0) & (back < hour)
        window[previous] = data[back[previous]]
        window[:, 1] = self.schedule[clock]
        window[0] = data[hour]
        return window


class DispatchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data, cfg, design, variant, train):
        super().__init__()
        self.data = data.loc[:, INPUTS].to_numpy(dtype=float)
        self.clock = pd.to_datetime(data.timestamp).dt.hour.to_numpy()
        self.cfg, self.design, self.variant = cfg, design, variant
        self.features = variant.get("features", "base")
        self.horizon = len(self.data)
        # Demand is a published, repeating schedule; reject an undisclosed actual-demand lookahead.
        schedule = np.asarray(design.get("declared_schedule", cfg["demand_profile_kwh"]))
        if not np.array_equal(self.data[:, 1], schedule[self.clock]):
            raise ValueError("Demand differs from the declared daily schedule")
        if not np.isfinite(self.data).all() or (self.data < 0).any() or (self.data[:,1] > cfg["plant_max_kwh"]).any():
            raise ValueError("Invalid nonnegative inputs or demand beyond the modeled rating")
        self.forecasts = Forecasts(train, schedule, design["forecast_hours"])
        self.scales = np.asarray(cfg["obs_scales"], dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1 if variant.get("hard") else 2,), dtype=np.float32)
        count = {"base": 0, "time": 0, "schedule": 1, "pv": 2, "forecast": 4}[self.features]
        dim = 10 + (0 if self.features == "base" else 3) + count*(design["forecast_hours"]-1)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.hour, self.soc = 0, self.cfg["soc_initial"]
        self.last = (0.0, 0.0, 0.0, 0.0)
        return self.observe(), {}

    def forecast(self):
        return self.forecasts.window(self.data, self.hour, self.clock[self.hour])

    def observe(self):
        i = min(self.hour, self.horizon-1)
        pv, demand, buy, sell, hp = self.data[i]
        if self.variant.get("mask_prices"):
            buy = sell = hp = 0.0
        ess, grid, load, h2 = self.last
        base = np.array([pv,ess,grid,load,demand,self.soc,h2,buy,sell,hp], dtype=np.float32)/self.scales
        if self.features != "base":
            angle = 2*np.pi*self.clock[i]/24
            time = np.asarray([np.sin(angle), np.cos(angle), (self.horizon-self.hour)/self.horizon])
            width = self.design["forecast_hours"]-1
            columns, scales = {"time": ([], []), "schedule": ([1], [self.scales[4]]),
                               "pv": ([1,0], list(self.scales[[4,0]])),
                               "forecast": ([1,0,2,3], list(self.scales[[4,0,7,8]]))}[self.features]
            padded = np.zeros((width, len(columns)))
            if columns and self.hour < self.horizon:
                future = self.forecast()[1:, columns]/scales
                padded[:len(future)] = future
            base = np.concatenate((base, time, padded.T.ravel())).astype(np.float32)
        return base

    def step(self, action):
        if self.hour >= self.horizon:
            raise RuntimeError("Reset after the episode ends")
        if np.shape(action) != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Invalid action")
        pv,demand,buy,sell,hp = self.data[self.hour]
        fractions = (np.clip(action, -1, 1)+1)/2
        load = demand if self.variant.get("hard") else float(fractions[0])*self.cfg["plant_max_kwh"]
        row = dispatch(pv,demand,buy,sell,hp,load,float(fractions[-1]),self.soc,self.cfg,self.design)
        self.soc = row["SOC"]
        self.last = (row["P_ess"], row["P_grid"], load, row["H_prod"])
        profit, hydrogen, pv_bonus, error = terms(row, self.cfg)
        common = profit+hydrogen+pv_bonus-error
        if self.variant.get("pv_service_only"):
            pv_bonus = min(row["pv_to_load_kwh"], demand)/self.cfg["plant_max_kwh"]
        penalty = -self.variant.get("tracking_weight", 1)*error
        shaping = row["battery_adjusted_cash"]/self.design["profit_scale_krw"]
        reward = shaping if self.variant.get("economic") else profit+hydrogen+pv_bonus+penalty
        row.update(hour=self.hour, reward=reward, common_reward=common, training_profit=profit,
                   training_hydrogen=hydrogen, training_renewable=pv_bonus, training_tracking=penalty,
                   training_battery_economics=shaping)
        self.hour += 1
        return self.observe(), float(reward), False, self.hour==self.horizon, row
