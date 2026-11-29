"""单入口：版本门禁 -> 数据 -> 物理测试 -> DRL -> LSTM -> 报告 -> 文件校验。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from experiment import ROOT, config, enforce_versions, experiments, fingerprint, runtime, write_json
from prepare_data import prepare


def tests():
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                            cwd=ROOT, text=True, capture_output=True)
    log = result.stdout + result.stderr
    (ROOT / "logs/tests.log").write_text(log, encoding="utf-8")
    print(log, flush=True)
    result.check_returncode()


def manifest():
    rows = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if (not path.is_file() or any(x in {".venv", ".uv-cache", "__pycache__"} for x in rel.parts)
            or rel.as_posix() in {"reports/file_manifest.json", "logs/full.log", "logs/tests.log", "logs/finalize.log"}):
            continue
        rows.append({"path": rel.as_posix(), "bytes": path.stat().st_size,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    write_json(ROOT / "reports/file_manifest.json", rows)


def verify():
    rows = json.loads((ROOT / "reports/file_manifest.json").read_text(encoding="utf-8"))
    failures = []
    for row in rows:
        path = ROOT / row["path"]
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            failures.append(row["path"])
    if failures:
        raise RuntimeError(f"Files changed or missing: {failures}")
    print(f"Verified {len(rows)} files", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["test", "smoke", "full", "report", "verify"])
    args = parser.parse_args()
    enforce_versions()
    cfg = config()
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(cfg["torch_threads"])
    if args.task == "verify":
        verify()
        return
    prepare()
    if args.task == "test":
        tests()
        return
    if args.task in ("smoke", "full"):
        tests()
        if args.task == "smoke":
            cfg["timesteps"] = 2048
            cfg["seeds"] = [42]
            cfg["test_data_seeds"] = [2026]
        root = ROOT / ("results/smoke" if args.task == "smoke" else "results/main")
        if (root/"experiment_config.json").exists():
            previous = json.loads((root/"experiment_config.json").read_text(encoding="utf-8"))
            if previous != cfg:
                raise RuntimeError("Existing experiment uses another configuration; preserve it and choose a fresh directory")
            for completed in root.glob("*/completed.json"):
                if json.loads(completed.read_text(encoding="utf-8"))["fingerprint"] != fingerprint(cfg):
                    raise RuntimeError("Existing models use different code/data/lock; preserve the result directory before rerunning")
        write_json(ROOT / "reports/runtime.json", runtime())
        experiments(cfg, root)
        from forecast import run_forecast
        run_forecast(cfg, ROOT / ("results/forecast_smoke" if args.task == "smoke" else "results/forecast"),
                     smoke=args.task == "smoke")
    from reporting import report
    report(ROOT / ("results/smoke" if args.task == "smoke" else "results/main"))
    from audit_saved_runs import audit
    audit(ROOT / ("results/smoke" if args.task == "smoke" else "results/main"))
    if args.task == "full":
        from sensitivity import main as sensitivity
        sensitivity()
        from forecast_audit import audit as audit_forecast
        audit_forecast()
    if args.task != "smoke":
        manifest()


if __name__ == "__main__":
    main()
