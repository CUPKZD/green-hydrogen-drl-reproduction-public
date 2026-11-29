"""Hourly dispatch with Yang et al.'s printed equations and explicit gap fillings."""
from __future__ import annotations

import gymnasium as gym
import numpy as np


OBSERVATIONS = (
    "P_pv", "P_ess", "P_grid", "P_total", "P_h2", "SOC", "H_prod",
    "Phi_Ebuy", "Phi_Esell", "Phi_Hsell",
)
INPUTS = ("pv_kw", "h2_demand_kw", "buy_price_krw_kwh", "sell_price_krw_kwh", "h2_price_krw_kg")


def hydrogen(energy_kwh):
    """Equation (13), in the printed units and with its original sign."""
    return 0.046 * energy_kwh - 0.0003 * energy_kwh**2 - 1e-9 * energy_kwh**4 + 0.101


def reward_terms(pv, ess, grid, surplus, total, demand, buy, sell, hprice, hprod):
    profit = surplus * sell + hprod * hprice - grid * buy
    favorable_hydrogen = hprice > sell
    renewable_majority = pv > ess + grid
    error = abs(total - demand)
    inside_band = error <= 0.1 * demand
    return (profit, hprod if favorable_hydrogen else 0.0, float(renewable_majority),
            error if inside_band else 0.0), favorable_hydrogen, inside_band


class DispatchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data, config, case):
        super().__init__()
        self.data = data.loc[:, INPUTS].to_numpy(dtype=float)
        if len(self.data) != config["episode_hours"] or not np.isfinite(self.data).all() or (self.data[:, :2] < 0).any():
            raise ValueError("Expected one finite hourly trajectory with nonnegative PV and demand")
        self.config = config
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(OBSERVATIONS),), dtype=np.float32)
        self.scales = np.asarray(config["obs_scales"], dtype=np.float32)
        self.reward_weights = tuple(a / b for a, b in zip(config["cases"][case], config["reward_scales"]))
        self.common_weights = tuple(1 / scale for scale in config["reward_scales"])

    def _observation(self):
        pv, demand, buy, sell, hprice = self.data[min(self.hour, len(self.data) - 1)]
        ess, grid, total, hprod = self.last_dispatch
        return np.array((pv, ess, grid, total, demand, self.soc, hprod, buy, sell, hprice),
                        dtype=np.float32) / self.scales

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.hour = 0
        self.soc = self.config["soc_initial"]
        self.last_dispatch = (0.0, 0.0, 0.0, hydrogen(0.0))
        return self._observation(), {}

    def step(self, action):
        if self.hour >= len(self.data):
            raise RuntimeError("Reset the environment after the episode ends")
        if np.shape(action) != (2,) or not np.isfinite(action).all():
            raise ValueError("Dispatch requires two finite action values")
        load_fraction, ess_fraction = (np.clip(action, -1, 1) + 1) / 2
        cfg = self.config
        total = float(load_fraction) * cfg["plant_max_kwh"]
        pv, demand, buy, sell, hprice = map(float, self.data[self.hour])
        soc_before = self.soc
        capacity = cfg["ess_capacity_kwh"]
        eta_charge, eta_discharge = cfg["eta_charge"], cfg["eta_discharge"]

        # Eqs. (2)-(3) use the controllable electrical setpoint at dispatch.
        # The exogenous demand remains the reference for Eq. (19).
        potential_ess = min(soc_before * capacity, total - pv)
        charge_headroom = (cfg["soc_max"] - soc_before) * capacity / eta_charge
        discharge_headroom = (soc_before - cfg["soc_min"]) * capacity * eta_discharge
        ess = min(max(float(ess_fraction) * potential_ess, -charge_headroom), discharge_headroom)
        residual = pv + ess - total
        surplus, deficit = max(residual, 0.0), max(-residual, 0.0)

        # Eqs. (5)-(9) use residuals after ESS. Keep that source for SOC.
        soc_unbounded = soc_before + (surplus * eta_charge - deficit / eta_discharge) / capacity
        self.soc = min(max(soc_unbounded, cfg["soc_min"]), cfg["soc_max"])
        throughput_soc_delta = (max(-ess, 0.0) * eta_charge - max(ess, 0.0) / eta_discharge) / capacity
        grid = deficit - surplus  # Eq. (10) signed residual.
        hprod = hydrogen(total)
        raw, price_gate, inside_band = reward_terms(pv, ess, grid, surplus, total, demand, buy, sell, hprice, hprod)
        reward = sum(x * weight for x, weight in zip(raw, self.reward_weights))
        common_reward = sum(x * weight for x, weight in zip(raw, self.common_weights))
        info = dict(zip(OBSERVATIONS, (pv, ess, grid, total, demand, self.soc, hprod, buy, sell, hprice)))
        info.update(hour=self.hour, P_surplus=surplus, P_deficit=deficit, P_ess_eq3=potential_ess,
                    SOC_before=soc_before, SOC_unbounded=soc_unbounded,
                    balance_kwh=pv + ess + grid - total,
                    soc_flow_residual=self.soc - soc_before - throughput_soc_delta,
                    price_gate=price_gate, inside_band=inside_band,
                    R1=raw[0], R2=raw[1], R3=raw[2], R4=raw[3], reward=reward, common_reward=common_reward,
                    export_buy_price_credit=surplus * buy,
                    load_fraction=float(load_fraction), ess_fraction=float(ess_fraction))
        self.last_dispatch = (ess, grid, total, hprod)
        self.hour += 1
        return self._observation(), float(reward), False, self.hour == len(self.data), info
