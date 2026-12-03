"""Compares training targets that limit extreme returns for the 63-day return, on yearly final tests.

  .venv/bin/python scripts/target_sweep.py --window 2019
Writes results/v2/target_sweep/w{window}.jsonl (per-date IC, plus MAE for percentage targets).
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from scipy.stats import norm

from splitstudy import data, metrics, models, task
from splitstudy.run_study import actual

H, R = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v2/target_sweep")
# name: (target column, loss, output is a percentage)
TARGETS = {
    "raw": ("t_raw", "mse", True),
    "cap_-50_+100": ("t_cap", "mse", True),
    "winsor_day_1_99": ("t_winsor_day", "mse", True),
    "log_return": ("t_log", "mse", False),
    "minus_day_mean": ("t_demeaned", "mse", True),
    "zscore_day": ("t_z", "mse", False),
    "zscore_day_clip3": ("t_z3", "mse", False),
    "rank_day": ("t_rank", "mse", False),
    "rankgauss_day": ("t_rankgauss", "mse", False),
    "huber_raw": ("t_raw", "huber", True),
    "huber_zscore_day": ("t_z", "huber", False),
    "median_l1_raw": ("t_raw", "l1", True),
    "beat_spy_v1": ("y_63d", "bce", False),
}


def add_targets(df):
    r = df[R]
    g = r.groupby(df.date)
    mean, sd = g.transform("mean"), g.transform("std")
    z = (r - mean) / sd
    rank = g.rank()
    return df.assign(
        t_raw=r,
        t_cap=r.clip(-0.5, 1.0),
        t_winsor_day=r.clip(
            g.transform(lambda s: s.quantile(0.01)),
            g.transform(lambda s: s.quantile(0.99)),
        ),
        t_log=np.log1p(r.clip(lower=-0.99)),
        t_demeaned=r - mean,
        t_z=z,
        t_z3=z.clip(-3, 3),
        t_rank=rank / g.transform("count"),
        t_rankgauss=norm.ppf((rank - 0.5) / g.transform("count")),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--window", type=int, required=True, help="year the final test starts (March)"
    )
    ap.add_argument("--models", nargs="+", default=["logreg", "lgbm", "mlp"])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    models.LGB_PARAMS["num_threads"] = args.threads
    import torch

    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(f"{args.window}-03-01")
    end = pd.Timestamp(f"{args.window + 1}-03-01")
    panel = data.load_panel(extra=[R])
    feats = data.features(panel)
    pool = add_targets(
        data.pool_and_final(data.rows_for(panel, H, daily=False), H, start)[0]
    )
    final = data.pool_and_final(data.rows_for(panel, H, daily=True), H, start, end)[1]
    with open(OUT / f"w{args.window}.jsonl", "a") as log:
        for m in args.models:
            for name, (col, loss, is_pct) in TARGETS.items():
                t0 = time.time()
                task.CLASSIFY, task.LOSS = loss == "bce", loss
                p, _, _ = actual(pool, final, H, m, col, feats, start)
                ic = metrics.per_date_ics(final, p, R)
                rec = dict(
                    window=args.window,
                    model=m,
                    target=name,
                    ic=round(float(ic.mean()), 5),
                    ic_pos_days=round(float((ic > 0).mean()), 3),
                    mae=round(float(np.abs(final[R] - p).mean()), 5)
                    if is_pct
                    else None,
                    n_dates=len(ic),
                    seconds=round(time.time() - t0, 1),
                )
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
        const = float(np.abs(final[R] - pool[R].mean()).mean())  # Predict the pool mean.
        log.write(json.dumps(dict(window=args.window, model="constant", target="pool_mean",
                                  ic=None, mae=round(const, 5), n_dates=final.date.nunique())) + "\n")


if __name__ == "__main__":
    main()
