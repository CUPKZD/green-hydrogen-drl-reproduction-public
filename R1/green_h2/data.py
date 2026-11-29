"""Deterministic proxy data and a small CSV adapter.

The paper's plant data are not public. The proxy generator is therefore an
explicit experiment assumption, rather than a claim about the source paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OperationalData:
    """One fixed exogenous trajectory for an environment episode."""

    pv_kw: np.ndarray
    h2_demand_kw: np.ndarray
    buy_price_krw_kwh: np.ndarray
    sell_price_krw_kwh: np.ndarray
    h2_price_krw_kg: np.ndarray

    def __post_init__(self) -> None:
        arrays = (
            self.pv_kw,
            self.h2_demand_kw,
            self.buy_price_krw_kwh,
            self.sell_price_krw_kwh,
            self.h2_price_krw_kg,
        )
        length = len(self.pv_kw)
        if length == 0 or any(len(a) != length for a in arrays):
            raise ValueError("All operational series must have the same non-zero length")
        if any(np.asarray(a).ndim != 1 for a in arrays):
            raise ValueError("Operational series must be one-dimensional")
        if any(not np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("Operational series must contain finite values")
        if np.any(self.pv_kw < 0) or np.any(self.h2_demand_kw < 0):
            raise ValueError("PV and hydrogen demand must be non-negative")

    @property
    def horizon(self) -> int:
        return len(self.pv_kw)


def generate_proxy_data(horizon: int = 720, seed: int = 42) -> OperationalData:
    """Generate repeatable hourly PV, demand and price trajectories.

    The shapes intentionally contain daily variation and bounded noise so that
    an agent must react to changing supply, demand and prices. Units are kW,
    KRW/kWh and KRW/kg respectively.
    """

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    # 固定数据种子，保证不同算法看到完全相同的外生轨迹。
    rng = np.random.default_rng(seed)
    t = np.arange(horizon, dtype=float)
    hour = t % 24.0
    day = t / 24.0

    # 代理数据只用于方法级复现：日照曲线模拟 PV，噪声模拟天气波动。
    daylight = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, None)
    weather = np.clip(1.0 + 0.12 * rng.normal(size=horizon), 0.55, 1.25)
    slow_weather = 1.0 + 0.08 * np.sin(2 * np.pi * day / 7.0)
    pv_kw = np.clip(900.0 * daylight**1.35 * weather * slow_weather, 0.0, None)

    demand_kw = np.clip(
        420.0
        + 75.0 * np.sin(2 * np.pi * (hour - 3.0) / 24.0)
        + 35.0 * np.sin(4 * np.pi * hour / 24.0)
        + rng.normal(0.0, 12.0, horizon),
        260.0,
        620.0,
    )

    buy_price = np.clip(
        105.0 + 25.0 * np.sin(2 * np.pi * (hour - 8.0) / 24.0) + rng.normal(0, 4, horizon),
        55.0,
        165.0,
    )
    # 论文 2.1.3: 售电价 = SMP + REC；REC 固定 35 为本次代理假设。
    sell_price = buy_price + 35.0

    # A bounded positive random walk is a transparent proxy for the paper's
    # price process while avoiding unphysical negative hydrogen prices.
    h2_price = np.empty(horizon, dtype=float)
    h2_price[0] = 8_000.0
    shocks = rng.normal(0.0, 90.0, horizon - 1)
    for i, shock in enumerate(shocks, start=1):
        h2_price[i] = np.clip(
            h2_price[i - 1] + 0.35 * (8_000.0 - h2_price[i - 1]) / 24.0 + shock,
            5_500.0,
            11_000.0,
        )

    return OperationalData(
        pv_kw=pv_kw.astype(np.float64),
        h2_demand_kw=demand_kw.astype(np.float64),
        buy_price_krw_kwh=buy_price.astype(np.float64),
        sell_price_krw_kwh=sell_price.astype(np.float64),
        h2_price_krw_kg=h2_price.astype(np.float64),
    )


def load_csv_data(path: str | Path) -> OperationalData:
    """Load an operational trajectory using the stable public column contract."""

    frame = pd.read_csv(path)
    required = {
        "pv_kw",
        "h2_demand_kw",
        "buy_price_krw_kwh",
        "sell_price_krw_kwh",
        "h2_price_krw_kg",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    return OperationalData(
        pv_kw=frame["pv_kw"].to_numpy(dtype=float),
        h2_demand_kw=frame["h2_demand_kw"].to_numpy(dtype=float),
        buy_price_krw_kwh=frame["buy_price_krw_kwh"].to_numpy(dtype=float),
        sell_price_krw_kwh=frame["sell_price_krw_kwh"].to_numpy(dtype=float),
        h2_price_krw_kg=frame["h2_price_krw_kg"].to_numpy(dtype=float),
    )
