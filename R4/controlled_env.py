"""Apply matched interventions to the R3 plant and keep the observation contract."""
from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
R3 = ROOT.parent / "R3"
sys.path.insert(0, str(R3))

from env import DispatchEnv


def operating_values(row, rating, specific_energy):
    """Compute operating metrics with an identical accounting rule for every arm."""
    pv_used = min(row["P_pv"], row["P_total"])
    hydrogen = row["P_total"] / specific_energy
    profit = (row["P_surplus"] * row["Phi_Esell"] + hydrogen * row["Phi_Hsell"]
              - row["P_deficit"] * row["Phi_Ebuy"])
    # PV already used by the load has the sale price as opportunity cost.
    # Imported power uses the buy price. ESS has no independently published cost.
    gate = row["Phi_Hsell"] / specific_energy > row["Phi_Esell"]
    tracking = -abs(row["P_total"] - row["P_h2"]) / rating
    return pv_used, hydrogen, profit, gate, tracking


class ControlledEnv(DispatchEnv):
    def __init__(self, data, cfg, changes, specific_energy, tracking_weight=1):
        super().__init__(data, cfg, "III")
        self.changes = frozenset(changes)
        self.specific_energy = specific_energy
        self.tracking_weight = tracking_weight

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if "hydrogen" in self.changes:
            self.last_dispatch = (0.0, 0.0, 0.0, 0.0)
            obs = self._observation()
        return obs, info

    def step(self, action):
        _, _, terminated, truncated, row = super().step(action)
        cfg = self.config
        rating = cfg["plant_max_kwh"]
        pv_used, linear_h2, common_profit, adjusted_gate, tracking = operating_values(row, rating, self.specific_energy)
        hprod = linear_h2 if "hydrogen" in self.changes else row["H_prod"]
        buy, sell, hprice = row["Phi_Ebuy"], row["Phi_Esell"], row["Phi_Hsell"]
        grid_bill = row["P_deficit"] if "cash" in self.changes else row["P_grid"]
        cash = row["P_surplus"] * sell + hprod * hprice - grid_bill * buy
        gate = adjusted_gate if "gate" in self.changes else row["price_gate"]
        renewable = pv_used / rating if "renewable" in self.changes else row["R3"]
        track_score = self.tracking_weight * tracking if "tracking" in self.changes else row["R4"] / cfg["reward_scales"][3]
        r1 = cash / cfg["reward_scales"][0]
        r2 = (hprod if gate else 0.0) / cfg["reward_scales"][1]
        reward = r1 + r2 + renewable + track_score

        if "soc" in self.changes:
            ess = row["P_ess"]
            flow_delta = (max(-ess, 0.0) * cfg["eta_charge"] - max(ess, 0.0) / cfg["eta_discharge"]) / cfg["ess_capacity_kwh"]
            unbounded = row["SOC_before"] + flow_delta
            self.soc = min(max(unbounded, cfg["soc_min"]), cfg["soc_max"])
            row.update(SOC=self.soc, SOC_unbounded=unbounded, soc_flow_residual=self.soc - unbounded)

        self.last_dispatch = (*self.last_dispatch[:3], hprod)
        common_reward = (common_profit / cfg["reward_scales"][0] +
                         (linear_h2 if adjusted_gate else 0.0) / cfg["reward_scales"][1] +
                         pv_used / rating + tracking)
        row.update(H_prod=hprod, R1=cash, R2=hprod if gate else 0.0, price_gate=gate,
                   training_profit=r1, training_hydrogen=r2, training_renewable=renewable, training_tracking=track_score,
                   reward=reward, common_reward=common_reward, comparable_profit_krw=common_profit,
                   comparable_h2_kg=linear_h2, pv_to_load_kwh=pv_used, comparable_gate=adjusted_gate)
        return self._observation(), float(reward), terminated, truncated, row
