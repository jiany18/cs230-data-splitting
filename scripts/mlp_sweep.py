"""Sweeps MLP architectures on the nine yearly tests, 2018-2026, with the inputs and target of scripts/feature_sweep.py.
  .venv/bin/python scripts/mlp_sweep.py --window 2019
Appends to results/v3/mlp_sweep/w<Y>.jsonl.
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import pandas as pd
import torch

from feature_sweep import GROUPS
from splitstudy import data, metrics, mlp, task
from splitstudy.run_study import actual

H, Y = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v3/mlp_sweep")
CONFIGS = {
    "64-32 (current)": dict(hidden=[64, 32], dropout=0.2),
    "32-16-8": dict(hidden=[32, 16, 8], dropout=0.2),
    "128-64": dict(hidden=[128, 64], dropout=0.2),
    "256-128-64": dict(hidden=[256, 128, 64], dropout=0.3),
    "64-32 + batch norm": dict(hidden=[64, 32], dropout=0.2, batchnorm=True),
    "256-128-64 + batch norm": dict(hidden=[256, 128, 64], dropout=0.3, batchnorm=True),
    "512-256-128-64 + batch norm": dict(
        hidden=[512, 256, 128, 64], dropout=0.3, batchnorm=True
    ),
    # Hidden layers of the CS230 Course 1, Week 4 deep network ([12288, 20, 7, 5, 1] on cat images).
    "20-7-5 (Course 1 example)": dict(hidden=[20, 7, 5], dropout=0.2),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--configs", nargs="+", help="names from CONFIGS (default: all)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    task.CLASSIFY, task.LOSS = False, "l1"
    OUT.mkdir(parents=True, exist_ok=True)
    panel = data.load_panel(extra=[Y])
    feats = data.features(panel)
    price = [c for c in feats if not c.startswith(tuple(GROUPS.values()))]
    start = pd.Timestamp(f"{args.window}-03-01")
    end = None if args.window == 2026 else pd.Timestamp(f"{args.window + 1}-03-01")
    pool = data.pool_and_final(data.rows_for(panel, H, daily=False), H, start)[0]
    final = data.pool_and_final(data.rows_for(panel, H, daily=True), H, start, end)[1]
    with open(OUT / f"w{args.window}.jsonl", "a") as log:
        for name, cfg in CONFIGS.items():
            if args.configs and name not in args.configs:
                continue
            t0 = time.time()
            p = actual(
                pool, final, H, "mlp", Y, price, start, params={**cfg, "n_seeds": 3}
            )[0]
            rec = dict(
                window=args.window,
                config=name,
                ic=round(float(metrics.per_date_ics(final, p, Y).mean()), 5),
                ic_beyond=round(
                    float(metrics.per_date_ics_beyond(final, p, Y, data.STYLES).mean()),
                    5,
                ),
                seconds=round(time.time() - t0, 1),
            )
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
