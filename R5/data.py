"""Build frozen historical, new chronological, and one-factor stress inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
R3 = ROOT.parent / "R3"
R1 = ROOT.parent / "R1"
HISTORY = R3 / "results" / "main"
DATA = ROOT / "data"
DATA_BLOCKS = ("train", "july", "august", "september", "october", "november", "stress_price", "stress_h2",
               "stress_pv", "stress_demand")
EVAL_BLOCKS = DATA_BLOCKS[1:]
INPUTS = ("pv_kw", "h2_demand_kw", "buy_price_krw_kwh", "sell_price_krw_kwh", "h2_price_krw_kg")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def settings():
    return read_json(HISTORY / "config.json"), read_json(ROOT / "design.json")


def profiles(path):
    page = path.read_text(encoding="utf-8").split("\f")[50]
    regex = r"^\s*(\d+)시\s+(.+?)\s+\d+\s+Hour\s+(\d+)시\s+(.+?)\s+\d+\s+Hour"
    parsed = {}
    for left, _, right, values in re.findall(regex, page, re.M):
        numbers = [float(x) for x in re.findall(r"\d+\.\d+", values)]
        if left != right or len(numbers) != 13:
            raise ValueError("KPX mainland SMP table format changed")
        parsed[int(right)-1] = numbers[:12]
    if set(parsed) != set(range(24)):
        raise ValueError("Expected 24 KPX hourly profiles")
    return np.asarray([parsed[i] for i in range(24)])


def prepare():
    cfg, design = settings()
    DATA.mkdir(exist_ok=True)
    r3manifest = read_json(HISTORY / "data" / "manifest.json")
    pv_path = R1 / "data" / "pv_full_year.csv"
    smp_path = R1 / "sources" / "kpx_smp_statistics.txt"
    inputs = {}
    for block in DATA_BLOCKS[:4]:
        source = HISTORY / "data" / f"{block}.csv"
        digest = sha(source)
        if digest != r3manifest[block]["sha256"]:
            raise ValueError(f"Historical input hash changed for {block}")
        (DATA / f"{block}.csv").write_bytes(source.read_bytes())
        inputs[block] = {"source": str(source.relative_to(ROOT.parent)), "source_sha256": digest}

    pv = pd.read_csv(pv_path)
    stamp = pd.to_datetime(pv.timestamp)
    kpx = profiles(smp_path)
    known = pd.read_csv(R1 / "data" / "kpx_2023_mainland_hourly_profiles.csv")
    np.testing.assert_allclose(kpx[known.trading_hour - 1, known.month - 1], known.smp_krw_kwh)
    hp = cfg["hydrogen_price"]
    for block, (month, seed) in design["fresh_month_seeds"].items():
        frame = pv[stamp.dt.month.eq(month)].iloc[:cfg["episode_hours"]].copy()
        hours = pd.to_datetime(frame.timestamp).dt.hour.to_numpy()
        frame["h2_demand_kw"] = np.asarray(cfg["demand_profile_kwh"])[hours]
        frame["buy_price_krw_kwh"] = kpx[hours, month-1] + np.random.default_rng(seed+10000).normal(0, 4, len(frame))
        frame["sell_price_krw_kwh"] = frame.buy_price_krw_kwh + 35
        dt = 1/hp["hours_per_year"]
        changes = ((hp["annual_drift"]-0.5*hp["annual_volatility"]**2)*dt
                   + hp["annual_volatility"]*np.sqrt(dt)*np.random.default_rng(seed).standard_normal(len(frame)-1))
        frame["h2_price_krw_kg"] = hp["initial"] * np.exp(np.r_[0, np.cumsum(changes)])
        frame.to_csv(DATA / f"{block}.csv", index=False)
        inputs[block] = {"seed": seed, "PV_sha256": sha(pv_path), "SMP_text_sha256": sha(smp_path),
                         "source": "2023 PVGIS PV; KPX mainland monthly hourly SMP, perturbed; repeated demand/GBM"}

    october = pd.read_csv(DATA / "october.csv")
    buy = october.buy_price_krw_kwh
    price = buy.mean() + 2*(buy-buy.mean())
    hours = pd.to_datetime(october.timestamp).dt.hour.to_numpy()
    shifted = np.take(cfg["demand_profile_kwh"], (hours-3) % 24)
    shocks = {"stress_price": (dict(buy_price_krw_kwh=price, sell_price_krw_kwh=price+35), "SMP deviations 2×"),
              "stress_h2": (dict(h2_price_krw_kg=october.h2_price_krw_kg*.6), "hydrogen price 0.60×"),
              "stress_pv": (dict(pv_kw=october.pv_kw*.65), "PV 0.65×"),
              "stress_demand": (dict(h2_demand_kw=shifted), "known daily demand delayed 3 hours")}
    for name, (changes, label) in shocks.items():
        october.assign(**changes).to_csv(DATA / f"{name}.csv", index=False)
        inputs[name] = {"parent": "october", "stress": label}
    for name, entry in inputs.items():
        filename = DATA / f"{name}.csv"
        frame = pd.read_csv(filename)
        dates = pd.to_datetime(frame.timestamp, utc=True)
        if len(frame) != cfg["episode_hours"] or not dates.diff().dropna().eq(pd.Timedelta(hours=1)).all():
            raise ValueError(f"Unexpected time grid for {name}")
        if (frame.loc[:, INPUTS] < 0).any().any() or frame.h2_demand_kw.gt(cfg["plant_max_kwh"]).any():
            raise ValueError(f"Invalid operating input in {name}")
        entry.update(sha256=sha(filename), hours=len(frame), first=frame.timestamp.iloc[0], last=frame.timestamp.iloc[-1])
    train = pd.read_csv(DATA / "train.csv")
    buy_median = float(train.buy_price_krw_kwh.median())
    design["terminal_value_krw_per_stored_kwh"] = buy_median * cfg["eta_discharge"]
    design["profit_scale_krw"] = buy_median * cfg["plant_max_kwh"]
    write_json(DATA / "manifest.json", {"blocks": inputs, "design": design, "plant": cfg})


def load_blocks():
    manifest = read_json(DATA / "manifest.json")
    paths = {name: DATA / f"{name}.csv" for name in DATA_BLOCKS}
    if any(sha(path) != manifest["blocks"][name]["sha256"] for name, path in paths.items()):
        raise ValueError("Frozen R5 inputs changed")
    return manifest["plant"], manifest["design"], {name: pd.read_csv(path) for name, path in paths.items()}


if __name__ == "__main__":
    prepare()
