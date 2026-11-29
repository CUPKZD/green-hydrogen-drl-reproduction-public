"""保留公开原始 JSON，生成按时间分离的 720h 数据；绝不静默退回人造 PV。"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from green_h2 import generate_proxy_data

URL = ("https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?lat=35.02&lon=126.72"
       "&startyear=2023&endyear=2023&pvcalculation=1&peakpower=1000&loss=14"
       "&angle=30&aspect=0&raddatabase=PVGIS-ERA5&outputformat=json")
KPX_URL = "https://www.kpx.or.kr/boardDownload.es?bid=0045&list_no=72149&seq=2"


def smp_profiles():
    # 官方2023电力市场统计，PDF第51页，右表4-2-2：Mainland SMP by Hour。
    # PDF为对开排版，正则必须取右表，不能混成左侧全国综合SMP。
    text = (ROOT / "sources/kpx_smp_statistics.txt").read_text(encoding="utf-8")
    page = text.split("\f")[50]
    rows = re.findall(r"^\s*(\d+)시\s+(.+?)\s+\d+\s+Hour\s+(\d+)시\s+(.+?)\s+\d+\s+Hour", page, re.M)
    if len(rows) != 24:
        raise ValueError("KPX source layout changed: expected 24 mainland hour rows")
    result = []
    for left_hour, _, right_hour, values in rows:
        if left_hour != right_hour:
            raise ValueError("Mismatched KPX hour rows")
        numbers = [float(x) for x in re.findall(r"\d+\.\d+", values)]
        if len(numbers) != 13:
            raise ValueError("Expected 12 months plus weighted annual average")
        for month in (6,7,8,9):
            result.append({"month":month,"trading_hour":int(right_hour),"smp_krw_kwh":numbers[month-1]})
    frame = pd.DataFrame(result)
    frame.to_csv(ROOT / "data/kpx_2023_mainland_hourly_profiles.csv",index=False)
    return frame


def prepare():
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    raw = folder / "pvgis_naju_2023.json"
    if not raw.exists():
        with urlopen(URL, timeout=90) as response:
            payload = response.read()
        json.loads(payload)  # 下载失败或返回错误时不写伪造文件。
        raw.write_bytes(payload)
    payload = json.loads(raw.read_text(encoding="utf-8"))
    hourly = pd.DataFrame(payload["outputs"]["hourly"])
    utc = pd.to_datetime(hourly["time"], format="%Y%m%d:%H%M", utc=True)
    local = utc.dt.tz_convert("Asia/Seoul")
    full = pd.DataFrame({"timestamp": local, "pv_kw": hourly["P"] / 1000.0})
    assert len(full) == 8760 and full["timestamp"].is_unique
    assert (full["timestamp"].diff().dropna() == pd.Timedelta(hours=1)).all()
    full.to_csv(folder / "pv_full_year.csv", index=False)
    profiles = smp_profiles()
    blocks = {"train": ("2023-06-01", 42), "test_2026": ("2023-07-01", 2026),
              "test_2027": ("2023-08-01", 2027), "test_2028": ("2023-09-01", 2028)}
    manifest = {"source_url": URL, "source": "European Commission JRC PVGIS 5.3 / ERA5",
                "raw_saved_utc": datetime.fromtimestamp(raw.stat().st_mtime, timezone.utc).isoformat(),
                "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                "location": {"latitude": 35.02, "longitude": 126.72,
                             "meaning": "assumed Naju-area location, not verified paper site"},
                "pv_system_assumptions": {"peakpower_kwp": 1000, "loss_percent": 14,
                                          "tilt_degrees": 30, "aspect_south_degrees": 0},
                "timezone": "Asia/Seoul (UTC+09:00), source time is UTC",
                "conversion": "P in W / 1000 -> kW; retain source minutes, no interpolation",
                "synthetic_columns": ["h2_demand_kw", "buy_price_krw_kwh", "sell_price_krw_kwh", "h2_price_krw_kg"],
                "rec_proxy_krw_kwh": 35, "blocks": {}}
    manifest["electricity_price"] = {
        "institution":"Korea Power Exchange (KPX)","source_url":KPX_URL,
        "document":"2023 Power Market Statistics, published March 2024",
        "pdf_page":51,"printed_page":97,"table":"4-2-2 Mainland System Marginal Price by Hour",
        "source_pdf_sha256":hashlib.sha256((ROOT/"sources/kpx_smp_statistics.pdf").read_bytes()).hexdigest(),
        "profiles_sha256":hashlib.sha256((folder/"kpx_2023_mainland_hourly_profiles.csv").read_bytes()).hexdigest(),
        "method":"Repeat published month/hour mean; add independent N(0,4^2) daily hourly noise with seed+10000. Sell = buy + assumed REC 35.",
        "time_mapping_assumption":"KPX trading hour 1 covers 00:00-01:00; local PV :30 maps to hour+1.",
        "limitation":"Statistically grounded proxy, not original daily/hourly historical SMP or plant tariff."}
    for name, (date, seed) in blocks.items():
        start = pd.Timestamp(date, tz="Asia/Seoul")
        block = full[(full.timestamp >= start) & (full.timestamp < start + pd.Timedelta(hours=720))].copy()
        if len(block) != 720:
            raise ValueError(f"Expected 720 hourly values for {name}, got {len(block)}")
        proxy = asdict(generate_proxy_data(horizon=720, seed=seed))
        for column, values in proxy.items():
            if column != "pv_kw":
                block[column] = values
        month = start.month
        profile = profiles[profiles.month == month].set_index("trading_hour").smp_krw_kwh
        local_hour = block.timestamp.dt.hour.to_numpy()
        noise = np.random.default_rng(seed+10000).normal(0,4,len(block))
        block["buy_price_krw_kwh"] = profile.reindex(local_hour+1).to_numpy()+noise
        block["sell_price_krw_kwh"] = block["buy_price_krw_kwh"]+35.0
        path = folder / f"{name}.csv"
        block.to_csv(path, index=False)
        manifest["blocks"][name] = {"first": str(block.timestamp.iloc[0]), "last": str(block.timestamp.iloc[-1]),
                                   "rows": len(block), "proxy_seed": seed,
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    # 不同月份的 PV 及所有代理数据均分离；无需随机拆分时序。
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Prepared public PV + labeled proxy demand/prices", flush=True)
    return manifest


if __name__ == "__main__":
    prepare()
