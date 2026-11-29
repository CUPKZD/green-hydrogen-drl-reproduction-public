"""数据来源/时间隔离和预测窗口契约。"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from forecast import windows
from green_h2 import OperationalData, load_csv_data


class DataProtocolTests(unittest.TestCase):
    def test_kpx_table_uses_mainland_and_correct_month(self):
        profile = pd.read_csv(ROOT/"data/kpx_2023_mainland_hourly_profiles.csv")
        self.assertEqual(len(profile),96)
        june = profile[(profile.month==6)&(profile.trading_hour==1)]
        july = profile[(profile.month==7)&(profile.trading_hour==15)]
        self.assertAlmostEqual(june.smp_krw_kwh.iloc[0],140.03)
        self.assertAlmostEqual(july.smp_krw_kwh.iloc[0],172.29)

    def test_public_pv_splits_disjoint_and_hourly(self):
        seen = set()
        for name in ("train", "test_2026", "test_2027", "test_2028"):
            frame = pd.read_csv(ROOT / f"data/{name}.csv")
            stamp = pd.to_datetime(frame.timestamp, utc=True)
            self.assertEqual(len(frame), 720)
            self.assertTrue((stamp.diff().dropna() == pd.Timedelta(hours=1)).all())
            self.assertFalse(seen.intersection(set(stamp)))
            seen.update(stamp)
            self.assertTrue((frame.sell_price_krw_kwh > frame.buy_price_krw_kwh).all())
            self.assertEqual(load_csv_data(ROOT/f"data/{name}.csv").horizon, 720)

    def test_forecast_inputs_precede_targets(self):
        # 单调索引作为时间标签，任何输入包含目标/未来即可检出。
        x, y = windows(np.arange(48, dtype=float), 24)
        self.assertEqual(x.shape, (24,24,1))
        for history, target in zip(x,y):
            self.assertTrue(np.all(history < target))

    def test_reject_invalid_operational_data(self):
        good = np.ones(4)
        for bad in (np.array([1,2]), np.array([1,2,3,np.nan]), np.ones((4,2))):
            with self.assertRaises(ValueError):
                OperationalData(bad,good,good,good,good)

    def test_public_data_is_not_synthetic_solar(self):
        meta = json.loads((ROOT/"data/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["source"], "European Commission JRC PVGIS 5.3 / ERA5")
        year = pd.read_csv(ROOT/"data/pv_full_year.csv")
        train = pd.read_csv(ROOT/"data/train.csv")
        match = year[year.timestamp.isin(train.timestamp)]
        np.testing.assert_allclose(match.pv_kw.to_numpy(),train.pv_kw.to_numpy(),atol=1e-9)


if __name__ == "__main__":
    unittest.main()
