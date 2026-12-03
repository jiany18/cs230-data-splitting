"""Compares a static model with monthly refits during the test year, on the nine yearly tests.
Monthly refits train on month-end rows whose 63-day return is known on the first trading day of the test month.
  .venv/bin/python scripts/walk_forward.py --window 2019 --inputs price k8_sue_mac  # appends w<Y>.jsonl
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd
import torch

from feature_sweep import GROUPS, SETS, spread
from splitstudy import data, metrics, mlp, models, task
from splitstudy.run_study import actual

H, Y = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v3/walk_forward")
OUT_V2 = pathlib.Path("results/v3/walk_forward_v2")  # Output for --target rresid.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--inputs", nargs="+", default=["price", "k8_sue_mac"])
    ap.add_argument("--models", nargs="+", default=["lgbm"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--target", default="return", choices=["return", "resid", "rresid"])
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    models.LGB_PARAMS["num_threads"] = args.threads
    models.LGB_SEEDS = 5
    mlp.MLP_PARAMS["n_seeds"] = 3
    task.CLASSIFY, task.LOSS = False, "l1"
    OUT.mkdir(parents=True, exist_ok=True)

    panel = data.load_panel(extra=[Y], news="k8", more="sue_mac")
    panel["resid"] = data.style_residual(panel, Y)  # Same as feature_sweep.py's per day.
    if args.target == "rresid":
        panel["rresid"] = data.rank_style_residual(panel, Y)
    target = {"resid": "resid", "rresid": "rresid"}.get(args.target, Y)
    feats = data.features(panel)
    price = [c for c in feats if not c.startswith(tuple(GROUPS.values()))]
    start = pd.Timestamp(f"{args.window}-03-01")
    end = None if args.window == 2026 else pd.Timestamp(f"{args.window + 1}-03-01")
    monthly = data.rows_for(panel, H, daily=False)
    final = data.pool_and_final(data.rows_for(panel, H, daily=True), H, start, end)[1]
    months = final.date.dt.to_period("M")
    out = OUT_V2 if args.target == "rresid" else OUT
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"w{args.window}.jsonl", "a") as log:
        for m in args.models:
            for name in args.inputs:
                cols = price + [
                    c for c in feats for g in SETS[name] if c.startswith(GROUPS[g])
                ]
                t0 = time.time()
                p = np.full(len(final), np.nan)
                for month in months.unique():
                    rows = np.asarray(months == month)
                    first = final.date[rows].min()
                    pool = data.pool_and_final(monthly, H, first)[0]
                    p[rows] = actual(pool, final[rows], H, m, target, cols, first)[0]
                rec = dict(
                    window=args.window,
                    model=m,
                    inputs=name,
                    retrain="monthly",
                    target=args.target,
                    ic=round(float(metrics.per_date_ics(final, p, Y).mean()), 5),
                    ic_resid=round(float(metrics.per_date_ics(final, p, "resid").mean()), 5),
                    ic_beyond=round(
                        float(metrics.per_date_ics_beyond(final, p, Y, data.STYLES).mean()), 5
                    ),
                    top_minus_bottom=round(spread(final, p), 5),
                    refits=int(months.nunique()),
                    seconds=round(time.time() - t0, 1),
                )
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()


if __name__ == "__main__":
    main()
