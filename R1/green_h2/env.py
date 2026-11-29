"""可人工审计的 PV/电池/电网/电解槽环境；论文缺失细节见 reports/methodology.md。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .data import OperationalData, generate_proxy_data


@dataclass(frozen=True)
class GreenHydrogenEnvConfig:
    """Physical and experiment settings.

    Values marked as assumptions in the accompanying report are deliberately
    kept here rather than hidden in the environment implementation.
    """

    # 论文明确给出的参数与本项目自行假设都集中在这里，便于逐项审计。
    electrolyzer_max_kw: float = 1000.0
    ess_capacity_kwh: float = 1000.0  # paper setting
    ess_power_max_kw: float = 500.0
    grid_import_max_kw: float = 1000.0
    grid_export_max_kw: float = 1000.0
    soc_initial: float = 0.50  # paper setting
    soc_min: float = 0.20  # paper setting
    soc_max: float = 0.80  # paper setting
    eta_charge: float = 0.95  # paper setting
    eta_discharge: float = 0.95  # paper setting
    dt_hours: float = 1.0  # explicit MVP assumption
    profit_scale_krw: float = 1_000_000.0
    h2_scale_kg: float = 50.0
    electrolyzer_specific_energy_kwh_kg: float = 52.0
    constraint_penalty_scale: float = 0.10
    reward_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

    def __post_init__(self):
        positive = (self.electrolyzer_max_kw, self.ess_capacity_kwh,
                    self.ess_power_max_kw, self.grid_import_max_kw,
                    self.grid_export_max_kw, self.dt_hours, self.profit_scale_krw,
                    self.h2_scale_kg, self.electrolyzer_specific_energy_kwh_kg)
        if any(not np.isfinite(x) or x <= 0 for x in positive):
            raise ValueError("Capacities, scales and time step must be finite and positive")
        if not 0 <= self.soc_min <= self.soc_initial <= self.soc_max <= 1:
            raise ValueError("Invalid SOC bounds or initial SOC")
        if not (0 < self.eta_charge <= 1 and 0 < self.eta_discharge <= 1):
            raise ValueError("Efficiencies must lie in (0, 1]")
        if len(self.reward_weights) != 4 or any(x < 0 or not np.isfinite(x) for x in self.reward_weights):
            raise ValueError("Four finite nonnegative reward weights required")


class GreenHydrogenEnv(gym.Env[np.ndarray, np.ndarray]):
    """PV + ESS + grid to electrolyzer dispatch environment.

    The 2-D action is an explicit approximation to the paper's underspecified
    proportional action: one component selects electrolyzer power, and one
    component requests signed ESS power. Grid exchange is the energy-balance
    residual after physical projection.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: OperationalData | None = None,
        config: GreenHydrogenEnvConfig | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.config = config or GreenHydrogenEnvConfig()
        self.data = data or generate_proxy_data(seed=seed)
        self._seed = seed
        self._step = 0
        self._soc = self.config.soc_initial
        self._prev_ess = 0.0
        self._prev_grid = 0.0
        self._prev_total = 0.0
        self._prev_h2 = 0.0
        self._last_info: dict[str, Any] = {}

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        # 固定物理尺度线性变换，不裁剪价格/PV；独立测试集可以超过训练范围。
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32)

    @staticmethod
    def paper_polynomial_raw(power_kwh: float) -> float:
        """The printed equation (13), retained to make its inconsistency testable."""

        power = max(float(power_kwh), 0.0)
        return float(0.046 * power - 0.0003 * power**2 - 1e-9 * power**4 + 0.101)

    def hydrogen_production(self, power_kw: float) -> float:
        """Engineering proxy used for training, in kg per environment step.

        Figure 2 implies approximately 9 kg from 480--500 kWh, while the
        printed equation becomes negative in that range and has a non-zero
        intercept. A transparent 52 kWh/kg ALK proxy is therefore used until
        the authors' data or a corrected equation is available.
        """

        energy_kwh = max(float(power_kw), 0.0) * self.config.dt_hours
        return energy_kwh / self.config.electrolyzer_specific_energy_kwh_kg

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._step = 0
        self._soc = self.config.soc_initial
        self._prev_ess = 0.0
        self._prev_grid = 0.0
        self._prev_total = 0.0
        self._prev_h2 = 0.0
        self._last_info = {}
        return self._observation(), {"seed": seed if seed is not None else self._seed}

    def step(self, action: np.ndarray):
        cfg = self.config
        if self._step >= self.data.horizon:
            raise RuntimeError("Episode ended: call reset() before step()")
        # SB3 输出的动作应在 [-1, 1]；这里再次裁剪，防止手写策略或边界测试
        # 破坏物理计算，并把裁剪幅度记入 projection_error。
        action_array = np.asarray(action, dtype=np.float64).reshape(2)
        if not np.all(np.isfinite(action_array)):
            raise ValueError("Action must contain finite values")
        clipped_action = np.clip(action_array, -1.0, 1.0)
        action_clip_error = float(np.linalg.norm(action_array - clipped_action, ord=1))

        idx = self._step
        pv_available = float(self.data.pv_kw[idx])
        demand_kw = float(self.data.h2_demand_kw[idx])
        buy_price = float(self.data.buy_price_krw_kwh[idx])
        sell_price = float(self.data.sell_price_krw_kwh[idx])
        h2_price = float(self.data.h2_price_krw_kg[idx])

        # 第一个动作是电解槽目标功率，第二个动作是有符号 ESS 请求：
        # 正值放电，负值充电。电网功率不由智能体直接输出，而是能量平衡残差。
        target_total = (clipped_action[0] + 1.0) * 0.5 * cfg.electrolyzer_max_kw
        requested_ess = clipped_action[1] * cfg.ess_power_max_kw

        # 调度优先级：PV 直接供电 -> ESS 调节 -> 电网补足缺口。
        pv_to_electrolyzer = min(pv_available, target_total)
        deficit = max(target_total - pv_to_electrolyzer, 0.0)
        surplus = max(pv_available - target_total, 0.0)

        # Positive ESS power discharges into the deficit; negative power charges
        # only from surplus PV. SOC limits are enforced before the update.
        # 将 SOC 上下限换算成当前时刻允许的最大充/放电功率，形成硬约束。
        available_discharge = max(
            (self._soc - cfg.soc_min) * cfg.ess_capacity_kwh * cfg.eta_discharge / cfg.dt_hours,
            0.0,
        )
        available_charge = max(
            (cfg.soc_max - self._soc) * cfg.ess_capacity_kwh / (cfg.eta_charge * cfg.dt_hours),
            0.0,
        )
        if requested_ess >= 0.0:
            ess_discharge = min(requested_ess, cfg.ess_power_max_kw, deficit, available_discharge)
            ess_charge = 0.0
        else:
            ess_discharge = 0.0
            ess_charge = min(-requested_ess, cfg.ess_power_max_kw, surplus, available_charge)
        actual_ess = ess_discharge - ess_charge

        # ESS 无法满足的部分由电网承担；超过电网上限才记为未供能。
        residual_deficit = max(deficit - ess_discharge, 0.0)
        grid_import = min(residual_deficit, cfg.grid_import_max_kw)
        unserved_energy = max(residual_deficit - grid_import, 0.0)
        actual_total = target_total - unserved_energy

        # PV 剩余优先上网，电网出口也达到上限时才产生弃电。
        residual_surplus = max(surplus - ess_charge, 0.0)
        grid_export = min(residual_surplus, cfg.grid_export_max_kw)
        curtailment = max(residual_surplus - grid_export, 0.0)
        actual_grid = grid_import - grid_export

        soc_before = self._soc
        # 放电除以效率、充电乘以效率，分别体现两种能量损耗。
        if ess_discharge > 0:
            self._soc -= (ess_discharge * cfg.dt_hours) / (cfg.ess_capacity_kwh * cfg.eta_discharge)
        if ess_charge > 0:
            self._soc += (ess_charge * cfg.dt_hours * cfg.eta_charge) / cfg.ess_capacity_kwh
        self._soc = float(np.clip(self._soc, cfg.soc_min, cfg.soc_max))

        h2_produced = self.hydrogen_production(actual_total)
        profit = (
            grid_export * sell_price * cfg.dt_hours
            + h2_produced * h2_price
            - grid_import * buy_price * cfg.dt_hours
        )

        # 四项奖励先缩放到相近量级，再等权平均；R3/R4 的具体形式是本项目假设。
        r1 = profit / cfg.profit_scale_krw
        h2_value_per_kwh = h2_price / cfg.electrolyzer_specific_energy_kwh_kg
        r2 = h2_produced / cfg.h2_scale_kg if h2_value_per_kwh > sell_price else 0.0
        r3 = pv_to_electrolyzer / max(actual_total, 1e-6) if actual_total > 0 else 0.0
        demand_error = abs(actual_total - demand_kw)
        r4 = float(np.clip(1.0 - demand_error / max(0.1 * demand_kw, 1.0), -1.0, 1.0))
        # 消融固定除以 4，避免因启用项数变化而重新缩放保留项。
        component_reward = float(np.dot(cfg.reward_weights, [r1, r2, r3, r4]) / 4.0)
        projection_error = (
            abs(requested_ess - actual_ess) / cfg.ess_power_max_kw
            + abs(target_total - actual_total) / cfg.electrolyzer_max_kw
            + action_clip_error
        )
        reward = component_reward - cfg.constraint_penalty_scale * projection_error

        self._last_info = {
            "step": idx,
            "pv_available_kw": pv_available,
            "pv_to_electrolyzer_kw": pv_to_electrolyzer,
            "target_total_kw": target_total,
            "P_total": actual_total,
            "P_ess": actual_ess,
            "P_grid": actual_grid,
            "grid_import_kw": grid_import,
            "grid_export_kw": grid_export,
            "curtailment_kw": curtailment,
            "unserved_energy_kw": unserved_energy,
            "soc_before": soc_before,
            "soc": self._soc,
            "h2_demand_kw": demand_kw,
            "H_prod": h2_produced,
            "price_buy": buy_price,
            "price_sell": sell_price,
            "price_h2": h2_price,
            "h2_value_per_kwh": h2_value_per_kwh,
            "profit_krw": profit,
            "r1_profit": r1,
            "r2_hydrogen": r2,
            "r3_pv_utilization": r3,
            "r4_demand_tracking": r4,
            "component_reward": component_reward,
            "projection_error": projection_error,
            "reward": reward,
            "balance_residual_kw": pv_available + actual_ess + actual_grid - actual_total - curtailment,
            "soc_residual": self._soc - soc_before - (
                ess_charge * cfg.eta_charge - ess_discharge / cfg.eta_discharge
            ) * cfg.dt_hours / cfg.ess_capacity_kwh,
            "ess_charge_kw": ess_charge,
            "ess_discharge_kw": ess_discharge,
        }

        self._prev_ess = actual_ess
        self._prev_grid = actual_grid
        self._prev_total = actual_total
        self._prev_h2 = h2_produced
        self._step += 1
        # 数据窗口用尽属于时间截断；无物理吸收终态，SB3 应 bootstrap 末状态。
        truncated = self._step >= self.data.horizon
        return self._observation(), reward, False, truncated, dict(self._last_info)

    def _observation(self) -> np.ndarray:
        idx = min(self._step, self.data.horizon - 1)
        values = np.array(
            [
                self.data.pv_kw[idx] / 1000.0,
                (self._prev_ess / self.config.ess_power_max_kw + 1.0) / 2.0,
                (self._prev_grid / self.config.grid_import_max_kw + 1.0) / 2.0,
                self._prev_total / self.config.electrolyzer_max_kw,
                self.data.h2_demand_kw[idx] / 1000.0,
                self._soc,
                self._prev_h2 / (self.config.electrolyzer_max_kw * self.config.dt_hours
                                 / self.config.electrolyzer_specific_energy_kwh_kg),
                self.data.buy_price_krw_kwh[idx] / 200.0,
                self.data.sell_price_krw_kwh[idx] / 120.0,
                self.data.h2_price_krw_kg[idx] / 10000.0,
            ],
            dtype=np.float32,
        )
        return values

    @property
    def last_info(self) -> dict[str, Any]:
        return dict(self._last_info)
