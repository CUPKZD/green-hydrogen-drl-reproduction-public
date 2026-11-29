"""PyTorch LSTM 预测模块：时间隔离、只用过去 24h，递归预测未来 48h。"""
from __future__ import annotations

import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiment import ROOT, write_json


class PVLSTM(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1])


def windows(values, lookback):
    # 第 i 个标签严格在其输入窗口之后；仅在训练切片内建窗口。
    return (np.array([values[i-lookback:i] for i in range(lookback, len(values))], dtype=np.float32)[..., None],
            np.array(values[lookback:], dtype=np.float32)[:, None])


def rollout(model, past, horizon):
    window = list(past)
    pred = []
    with torch.inference_mode():
        for _ in range(horizon):
            x = torch.tensor(window[-len(past):], dtype=torch.float32)[None, :, None]
            value = max(0.0, float(model(x).item()))
            pred.append(value)
            window.append(value)
    return np.array(pred)


def run_forecast(cfg, output, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    settings = cfg["lstm"]
    torch.set_num_threads(1)
    year = pd.read_csv(ROOT / "data/pv_full_year.csv")
    stamp = pd.to_datetime(year.timestamp, utc=True)
    # 训练截止6月末；测试预测原点为7月1/3/.../29日，每个原点只读过去实测值。
    split = int(np.flatnonzero(stamp >= pd.Timestamp("2023-07-01", tz="Asia/Seoul"))[0])
    values = year.pv_kw.to_numpy()/1000.0
    horizon, lookback = settings["forecast_horizon"], settings["lookback"]
    origins = list(range(split, split+720-horizon+1, horizon))
    seeds = [settings["seed"]] if smoke else cfg["seeds"]
    rows = []
    examples = []
    epochs = 2 if smoke else settings["epochs"]
    for history in settings["histories"]:
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            train = values[split-history:split]
            x, y = windows(train, lookback)
            generator = torch.Generator().manual_seed(seed)
            loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                                batch_size=settings["batch_size"], shuffle=True, generator=generator)
            model = PVLSTM(settings["hidden_size"])
            optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
            losses = []
            started = time.perf_counter()
            for epoch in range(epochs):
                model.train()
                total = 0.0
                for xb, yb in loader:
                    optimizer.zero_grad()
                    loss = nn.functional.mse_loss(model(xb), yb)
                    loss.backward()
                    optimizer.step()
                    total += loss.item()*len(xb)
                losses.append({"epoch": epoch+1, "train_mse_normalized": total/len(x)})
            model.eval()
            errors = []
            for origin in origins:
                truth = values[origin:origin+horizon]*1000
                pred = rollout(model, values[origin-lookback:origin], horizon)*1000
                seasonal = np.tile(values[origin-24:origin], 2)*1000
                persistence = np.full(horizon, values[origin-1]*1000)
                errors.append({"lstm_mae_kw": float(np.mean(abs(truth-pred))),
                               "seasonal_mae_kw": float(np.mean(abs(truth-seasonal))),
                               "persistence_mae_kw": float(np.mean(abs(truth-persistence)))})
                for k in range(horizon):
                    examples.append({"history": history, "seed": seed, "origin": str(year.timestamp.iloc[origin]),
                                     "lead_hour": k+1, "actual_kw": truth[k], "lstm_kw": pred[k],
                                     "seasonal_kw": seasonal[k], "persistence_kw": persistence[k]})
            row = {"history_hours": history, "seed": seed, "epochs": epochs,
                   "training_windows": len(x), "test_origins": len(origins),
                   "training_seconds": time.perf_counter()-started,
                   **{key: float(np.mean([e[key] for e in errors])) for key in errors[0]}}
            rows.append(row)
            torch.save({"state_dict": model.state_dict(), "settings": settings, "history": history, "seed": seed},
                       output / f"lstm_history{history}_seed{seed}.pt")
            pd.DataFrame(losses).to_csv(output / f"loss_history{history}_seed{seed}.csv", index=False)
            print(f"LSTM history={history}, seed={seed}, MAE={row['lstm_mae_kw']:.2f} kW", flush=True)
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    frame = pd.DataFrame(examples)
    frame.to_csv(output / "predictions.csv", index=False)
    fig, axes = plt.subplots(2,2,figsize=(12,7),sharex=True,sharey=True)
    for ax, history in zip(axes.flat, settings["histories"]):
        f = frame[(frame.history == history)&(frame.seed == seeds[0])&(frame.origin == frame.origin.iloc[0])]
        for col in ("actual_kw", "lstm_kw", "seasonal_kw"):
            ax.plot(f.lead_hour, f[col], label=col.replace("_kw", ""))
        ax.set(title=f"History {history} h", xlabel="Forecast lead (h)", ylabel="PV power (kW)")
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.tight_layout()
    fig.savefig(output / "forecast_48h.png", dpi=150)
    plt.close(fig)
    write_json(output / "protocol.json", {"settings": settings, "seeds": seeds, "epochs": epochs,
                                          "training_end_exclusive": "2023-07-01 Asia/Seoul", "split_row": split,
                                          "origins": origins, "note": "Standalone validation. Forecast not fed into 10-D DRL state; paper does not specify forecast-state mapping."})
