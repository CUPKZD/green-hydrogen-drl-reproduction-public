"""独立校验预测明细和训练窗口隔离；支持对两次相同种子训练作权重指纹比对。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]


def weight_hashes():
    hashes = {}
    for path in sorted((ROOT/"results/forecast").glob("lstm*.pt")):
        checkpoint = torch.load(path,map_location="cpu",weights_only=True)
        digest = hashlib.sha256()
        for name,value in sorted(checkpoint["state_dict"].items()):
            digest.update(name.encode())
            digest.update(value.numpy().tobytes())
        hashes[path.name] = digest.hexdigest()
    return hashes


def audit():
    folder = ROOT/"results/forecast"
    protocol = json.loads((folder/"protocol.json").read_text(encoding="utf-8"))
    source = pd.read_csv(ROOT/"data/pv_full_year.csv")
    pred = pd.read_csv(folder/"predictions.csv")
    summary = pd.read_csv(folder/"summary.csv")
    split = protocol["split_row"]
    assert pd.to_datetime(source.timestamp.iloc[split],utc=True) >= pd.Timestamp("2023-07-01",tz="Asia/Seoul")
    assert pred.origin.nunique() == 15
    assert len(summary) == 12
    assert len(pred) == 12*15*48
    locations = {x:i for i,x in enumerate(source.timestamp)}
    for (history,seed,origin), group in pred.groupby(["history","seed","origin"]):
        group = group.sort_values("lead_hour")
        idx = locations[origin]
        assert idx >= split
        assert (group.lead_hour.to_numpy() == np.arange(1,49)).all()
        np.testing.assert_allclose(group.actual_kw,source.pv_kw.iloc[idx:idx+48],rtol=1e-12,atol=1e-10)
        # 日重复基线只取当时之前24小时，验证并未偷读测试目标值。
        np.testing.assert_allclose(group.seasonal_kw,np.tile(source.pv_kw.iloc[idx-24:idx],2),rtol=1e-12,atol=1e-10)
    for row in summary.itertuples():
        subset = pred[(pred.history==row.history_hours)&(pred.seed==row.seed)]
        error = abs(subset.actual_kw-subset.lstm_kw).mean()
        assert abs(error-row.lstm_mae_kw)<1e-10
        assert row.training_windows == row.history_hours-24
    reference = ROOT/"logs/forecast_reference_hashes.json"
    same = None
    if reference.exists():
        same = json.loads(reference.read_text()) == weight_hashes()
        assert same, "Repeated fixed-seed training changed weights"
    result = {"passed":True,"models":len(summary),"forecast_values":len(pred),"test_origins":15,
              "all_truth_and_daily_baseline_values_match_source":True,
              "repeated_training_identical_weight_hashes":same}
    (folder/"audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-reference",action="store_true")
    args = parser.parse_args()
    if args.save_reference:
        (ROOT/"logs/forecast_reference_hashes.json").write_text(json.dumps(weight_hashes(),indent=2),encoding="utf-8")
    else:
        audit()
