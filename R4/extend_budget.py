"""Compare two fixed PPO rewards at a larger, equally matched sample budget."""
from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json

from run import OUTPUT, protocol, train, validate_protocol, write_json


LEVELS = {"budget_x4": 1, "budget_tracking_x4": 2}


def main():
    cfg, design = protocol()
    steps = cfg["timesteps"] * 4
    if len(sys.argv) > 1:
        variant, seed = sys.argv[1:]
        train(cfg, design, variant, "PPO", int(seed), steps, design["variants"]["R4.5"], LEVELS[variant])
        return
    validate_protocol(cfg, design)
    stamp = OUTPUT / "budget_probe.json"
    record = {"steps": steps, "reference_steps": cfg["timesteps"], "weights": LEVELS,
              "seed_block_for_motivation": design["validation_block"], "initialization": "from_scratch"}
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != record:
        raise ValueError("Budget comparison differs from the registered protocol")
    write_json(stamp, record)

    def run_job(variant, seed):
        tag = f"{variant}_PPO_{seed}"
        if (OUTPUT / tag / "training.json").exists():
            return tag
        env = {**os.environ, "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1",
               "PYTHONDONTWRITEBYTECODE":"1"}
        with (OUTPUT / f"{tag}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), variant, str(seed)],
                           stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        return tag

    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(run_job, variant, seed) for variant in LEVELS for seed in cfg["seeds"]]
        for job in as_completed(jobs):
            print(f"Complete {job.result()}", flush=True)


if __name__ == "__main__":
    main()
