"""Controlled RL jobs and traditional-method evaluations."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import importlib.metadata as metadata
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from data import DATA, EVAL_BLOCKS, ROOT, load_blocks, read_json, sha, write_json
from evaluate import rollout
from plant import DispatchEnv


RESULTS = ROOT/"results"
BASELINES = ("no_storage","demand_rule","price_rule","mpc","lp_oracle")


def record_protocol(cfg, design):
    RESULTS.mkdir(exist_ok=True)
    names = ("plant.py","data.py","baselines.py","experiment.py","evaluate.py","design.json")
    file = RESULTS/"protocol.json"
    contents = {"config":cfg,"design":design,"source_sha256":{n:sha(ROOT/n) for n in names},
                "data_manifest_sha256":sha(DATA/"manifest.json"),"python":sys.version,
                "packages":{n:metadata.version(n) for n in ("stable-baselines3","gymnasium","torch","numpy","pandas")},
                "lp_solver":"SciPy 1.17.1 HiGHS","cpu_training_threads":1}
    if file.exists() and read_json(file) != contents:
        raise ValueError("R5 recorded protocol differs. Use the original protocol for matched runs.")
    write_json(file,contents)


def jobs(cfg, design, phase):
    if phase == "pilot":
        return [("PPO",v,42,design["pilot_steps"]) for v in ("soft1","soft2","soft_pv_service","hard_legacy","econ_base","econ_forecast")]
    if phase == "main":
        runs = [(a,"econ_forecast",s,cfg["timesteps"]) for a in ("SAC","A2C") for s in cfg["seeds"]]
        return runs+ [("PPO",v,s,cfg["timesteps"]) for v in design["variants"] for s in cfg["seeds"]]
    if phase == "extended":
        selected = read_json(RESULTS/"expansion.json")["variants"]
        return [("PPO",v,s,design["extended_steps"]) for v in selected for s in cfg["seeds"]]
    raise ValueError(f"Unknown phase {phase}")


def tag(algo, variant, seed, steps):
    return f"{algo}_{variant}_{seed}_{steps}"


def learn(cfg, design, blocks, algo, variant, seed, steps):
    import torch
    from stable_baselines3 import PPO, SAC, A2C
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    class Progress(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 2048 == 0:
                print(f"{self.num_timesteps}/{steps} steps in {time.perf_counter()-start:.1f}s",flush=True)
            return True

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    options = design["variants"][variant]
    folder = RESULTS/tag(algo,variant,seed,steps)
    folder.mkdir(exist_ok=True)
    train = blocks["train"]
    raw_env = DispatchEnv(train,cfg,design,options,train)
    env = Monitor(raw_env,str(folder/"episodes.monitor.csv"))
    hparams = copy.deepcopy(cfg["algorithms"][algo])
    model = {"PPO":PPO,"SAC":SAC,"A2C":A2C}[algo]("MlpPolicy",env,seed=seed,device="cpu",**hparams)
    start = time.perf_counter()
    model.learn(total_timesteps=steps,callback=Progress())
    seconds = time.perf_counter()-start
    assert model.num_timesteps == steps
    model.save(folder/"model.zip")
    updates = model._n_updates
    batches = updates*(hparams["n_steps"]//hparams["batch_size"]) if algo == "PPO" else updates
    env.close()
    values = {"algorithm":algo,"variant":variant,"seed":seed,"steps":steps}
    summary, traces = [], []
    for block in (("july",) if steps == design["pilot_steps"] else EVAL_BLOCKS):
        frame, row = rollout(blocks[block],cfg,design,options,train,block,model=model)
        summary.append({**values,"block":block,**row})
        traces.append(frame)
    pd.concat(traces,ignore_index=True).to_csv(folder/"dispatch.csv.gz",index=False)
    pd.DataFrame(summary).to_csv(folder/"metrics.csv",index=False)
    write_json(folder/"training.json",{**values,"elapsed_seconds":seconds,
               "sb3_updates":updates,"gradient_batches":batches,
               "policy_parameters":sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
               "observation_dim":raw_env.observation_space.shape[0],"action_dim":raw_env.action_space.shape[0],
               "hyperparameters":cfg["algorithms"][algo],"options":options,
               "protocol_sha256":sha(RESULTS/"protocol.json")})


def run_batch(entries, workers):
    def call(entry):
        label = tag(*entry)
        stamp = RESULTS/label/"training.json"
        if not stamp.exists():
            with (RESULTS/f"{label}.log").open("w",encoding="utf-8") as log:
                command = [sys.executable,str(ROOT/"experiment.py"),"--job",*map(str,entry)]
                env = {**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                       "PYTHONDONTWRITEBYTECODE":"1"}
                subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,env=env)
        elif read_json(stamp)["protocol_sha256"] != sha(RESULTS/"protocol.json"):
            raise ValueError(f"Mismatched prior run {label}")
        return label
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(call,entry) for entry in entries]):
            print(f"Complete {future.result()}",flush=True)


def traditional(cfg, design, blocks):
    folder = RESULTS/"traditional"
    folder.mkdir(exist_ok=True)
    for block in EVAL_BLOCKS:
        rows = []
        for name in BASELINES:
            frame, row = rollout(blocks[block],cfg,design,{"hard":True,"economic":True},blocks["train"],block,baseline=name)
            frame.to_csv(folder/f"{name}_{block}.csv.gz",index=False)
            rows.append({"algorithm":name,"variant":"hard","seed":-1,"steps":0,"block":block,**row})
        data = pd.DataFrame(rows)
        if data.profit_adjusted_krw.max() > data.loc[data.algorithm.eq("lp_oracle"),"profit_adjusted_krw"].iloc[0]+1e-5:
            raise RuntimeError("An online controller exceeded the exact hard-demand bound")
        data.to_csv(folder/f"metrics_{block}.csv",index=False)
        print(f"Traditional baselines complete for {block}",flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase",choices=("traditional","pilot","main","extended"),default="main")
    parser.add_argument("--workers",type=int,default=9)
    parser.add_argument("--job",nargs=4)
    args = parser.parse_args()
    cfg, design, blocks = load_blocks()
    if args.job:
        algo, variant, seed, steps = args.job
        learn(cfg,design,blocks,algo,variant,int(seed),int(steps))
    else:
        record_protocol(cfg,design)
        if args.phase == "traditional":
            traditional(cfg,design,blocks)
        else:
            run_batch(jobs(cfg,design,args.phase),args.workers)


if __name__=="__main__":
    main()
