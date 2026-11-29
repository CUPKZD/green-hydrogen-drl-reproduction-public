"""Run the paper's LSTM protocol as a separate PV forecast validation."""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "R1" / "scripts"))

from experiment import config
from forecast import run_forecast


if __name__ == "__main__":
    run_forecast(config(), ROOT / "results" / "forecast")
