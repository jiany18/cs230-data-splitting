"""Trains on every trading day, not month ends: the MLP draws one day per stock-month each epoch.
LightGBM weights each row 1 / (trading days in its stock-month), since 63-day labels of neighbors overlap.
  .venv/bin/python scripts/daily_rows.py --window 2019  # appends results/v3/daily_rows/w<Y>.jsonl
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

from feature_sweep import GROUPS, spread
from splitstudy import data, metrics, mlp, models, task
from splitstudy.run_study import actual

H, Y = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v3/daily_rows")
PARAMS = {
    "lgbm": {"weight_per_month": True, "min_data_in_leaf": 21000},
    "mlp": {"one_per_month": True},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--models", nargs="+", default=["mlp", "lgbm"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    models.LGB_PARAMS["num_threads"] = args.threads
    models.LGB_SEEDS = 5
    mlp.MLP_PARAMS["n_seeds"] = 3
    task.CLASSIFY, task.LOSS = False, "l1"
    OUT.mkdir(parents=True, exist_ok=True)

    panel = data.load_panel(extra=[Y])
    price = [
        c for c in data.features(panel) if not c.startswith(tuple(GROUPS.values()))
    ]
    start = pd.Timestamp(f"{args.window}-03-01")
    end = None if args.window == 2026 else pd.Timestamp(f"{args.window + 1}-03-01")
    daily = data.rows_for(panel, H, daily=True)
    pool = data.pool_and_final(daily, H, start)[0]
    final = data.pool_and_final(daily, H, start, end)[1]
    with open(OUT / f"w{args.window}.jsonl", "a") as log:
        for m in args.models:
            t0 = time.time()
            p = actual(pool, final, H, m, Y, price, start, params=PARAMS[m])[0]
            rec = dict(
                window=args.window,
                model=m,
                rows="daily, one per stock-month",
                ic=round(float(metrics.per_date_ics(final, p, Y).mean()), 5),
                top_minus_bottom=round(spread(final, p), 5),
                train_rows=len(pool),
                seconds=round(time.time() - t0, 1),
            )
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
