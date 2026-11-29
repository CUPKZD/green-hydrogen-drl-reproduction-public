"""Online rules, a causal rolling-horizon LP, and a hindsight economic bound."""
from __future__ import annotations

import sys

import numpy as np

from data import ROOT


def solve_lp(inputs, initial_soc, cfg, design):
    """Solve the continuous hard-demand problem in exactly the RL feasible region."""
    sys.path.insert(0, str(ROOT / ".deps")) if str(ROOT / ".deps") not in sys.path else None
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    pv, load, buy, sell, _ = inputs.T
    n = len(inputs)
    k = np.arange(n)
    cap = cfg["ess_capacity_kwh"]
    # x = (AC charge, AC discharge, post-step stored energy).
    rows = np.r_[k, k, k, k[1:]]
    cols = np.r_[k, n+k, 2*n+k, 2*n+k[:-1]]
    vals = np.r_[np.full(n, -cfg["eta_charge"]), np.full(n, 1/cfg["eta_discharge"]),
                 np.ones(n), -np.ones(n-1)]
    equality = coo_matrix((vals, (rows, cols)), shape=(n, 3*n)).tocsc()
    rhs = np.zeros(n)
    rhs[0] = cap*initial_soc
    objective = np.r_[sell, -buy, np.zeros(n)]
    objective[-1] = -design["terminal_value_krw_per_stored_kwh"]
    bounds = list(zip(np.zeros(2*n), np.r_[np.maximum(pv-load, 0), np.maximum(load-pv, 0)]))
    bounds.extend([(cap*cfg["soc_min"], cap*cfg["soc_max"])]*n)
    result = linprog(objective, A_eq=equality, b_eq=rhs, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"LP solve failed: {result.message}")
    return result.x[n:2*n]-result.x[:n], result.x[2*n:]/cap, -result.fun


def action_from_ess(request, pv, demand, soc, cfg):
    """Invert the one-sided action mapping, including the pre-headroom candidate."""
    potential = min(soc*cfg["ess_capacity_kwh"], demand-pv)
    fraction = np.clip(request/potential, 0, 1) if abs(potential) > 1e-10 else 0.0
    return np.array([2*fraction-1], dtype=np.float64)


class Baseline:
    def __init__(self, name, train, env):
        self.name = name
        self.buy_high = float(train.buy_price_krw_kwh.quantile(.75))
        self.charge_cost_limit = float(train.buy_price_krw_kwh.quantile(.90))*env.cfg["eta_charge"]*env.cfg["eta_discharge"]
        if name == "lp_oracle":
            self.plan, self.soc, self.value = solve_lp(env.data, env.soc, env.cfg, env.design)

    def predict(self, env):
        pv, demand, buy, sell, _ = env.data[env.hour]
        if self.name == "no_storage":
            return np.array([-1.0])
        if self.name == "demand_rule":
            return np.array([1.0])
        if self.name == "price_rule":
            use = (pv>demand and sell < self.charge_cost_limit) or (pv<demand and buy >= self.buy_high)
            return np.array([1.0 if use else -1.0])
        if self.name == "mpc":
            plan, _, _ = solve_lp(env.forecast(), env.soc, env.cfg, env.design)
            request = plan[0]
        elif self.name == "lp_oracle":
            request = self.plan[env.hour]
        else:
            raise ValueError(f"Unknown baseline {self.name}")
        return action_from_ess(request, pv, demand, env.soc, env.cfg)
