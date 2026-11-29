"""One-day PV, battery, grid and electrolyzer dispatch (kW, kWh, KRW)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

COLUMNS = ["pv_kw", "h2_demand_kw", "buy_price_krw_kwh", "sell_price_krw_kwh", "h2_price_krw_kg"]


class DispatchEnv(gym.Env):
    def __init__(self, days, config, tracking_weight=1.0):
        super().__init__()
        self.days = days
        self.device = config["device"]
        self.horizon = config["horizon"]
        self.profit_scale = config["profit_scale"]
        self.tracking_weight = tracking_weight
        self.action_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)

    def _observation(self):
        pv, demand, buy, sell, hydrogen = self.day[min(self.hour, self.horizon - 1)]
        return np.array([
            pv / 1000, demand / 1000, buy / 200, sell / 200, hydrogen / 10000,
            self.soc, (self.horizon - self.hour) / self.horizon,
        ], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        index = options["day"] if options and "day" in options else self.np_random.integers(len(self.days))
        self.day = self.days[index]
        self.hour = 0
        self.soc = self.device["soc_initial"]
        return self._observation(), {}

    def rule_action(self, use_battery=True):
        pv, demand, *_ = self.day[self.hour]
        d = self.device
        return np.array([
            2 * np.clip(demand / d["electrolyzer_kw"], 0, 1) - 1,
            np.clip((demand - pv) / d["battery_kw"], -1, 1) if use_battery else 0,
        ], dtype=np.float32)

    def step(self, action):
        if self.hour >= self.horizon:
            raise RuntimeError("Reset the environment before the next day.")
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("Expected two finite action components.")
        d = self.device
        pv, demand, buy, sell, hydrogen_price = self.day[self.hour]
        dt = d["dt_hours"]
        soc_before = self.soc
        load_action, battery_action = np.clip(action, -1, 1)
        target = (load_action + 1) * d["electrolyzer_kw"] / 2
        battery_request = battery_action * d["battery_kw"]

        # Positive battery power supplies the load. Charging uses surplus PV only.
        charge_limit = (d["soc_max"] - soc_before) * d["battery_kwh"] / (d["eta_charge"] * dt)
        discharge_limit = (soc_before - d["soc_min"]) * d["battery_kwh"] * d["eta_discharge"] / dt
        charge = min(max(-battery_request, 0), max(pv - target, 0), max(charge_limit, 0))
        discharge = min(max(battery_request, 0), max(target - pv, 0), max(discharge_limit, 0))
        residual = target - pv + charge - discharge
        grid_import = min(max(residual, 0), d["grid_import_kw"])
        grid_export = min(max(-residual, 0), d["grid_export_kw"])
        actual = target - max(residual - grid_import, 0)
        curtail = max(-residual - grid_export, 0)
        self.soc = soc_before + (charge * d["eta_charge"] - discharge / d["eta_discharge"]) * dt / d["battery_kwh"]

        hydrogen = actual * dt / d["kwh_per_kg"]
        profit = hydrogen * hydrogen_price + (grid_export * sell - grid_import * buy) * dt
        error = abs(actual - demand)
        reward_profit = profit / self.profit_scale
        reward_tracking = -self.tracking_weight * error / d["electrolyzer_kw"]
        reward = float(reward_profit + reward_tracking)
        info = dict(
            hour=self.hour, pv_kw=pv, demand_kw=demand, buy_price=buy, sell_price=sell, h2_price=hydrogen_price,
            target_kw=target, actual_kw=actual, battery_request_kw=battery_request,
            charge_kw=charge, discharge_kw=discharge, grid_import_kw=grid_import, grid_export_kw=grid_export,
            curtail_kw=curtail, soc_before=soc_before, soc=self.soc, hydrogen_kg=hydrogen, profit_krw=profit,
            tracking_error_kw=error, reward_profit=reward_profit, reward_tracking=reward_tracking, reward=reward,
        )
        self.hour += 1
        # The 24-hour horizon belongs to the task and the observation contains time remaining.
        return self._observation(), reward, self.hour == self.horizon, False, info
