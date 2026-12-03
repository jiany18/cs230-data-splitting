"""Target sweep, round 3, on the nine yearly windows. Parts: classes (multi-class targets), tuning (other model settings), daily (train on every trading day).
Tuning settings are picked on 2018-2023 only.
  .venv/bin/python scripts/target_sweep3.py --part classes --windows 2019
"""

import argparse
import itertools
import json
import pathlib
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import pandas as pd

from splitstudy import data, mlp, models, task
from splitstudy.run_study import actual

sys.path.insert(0, "scripts")
from target_sweep2 import scores  # noqa: E402  IC, days above 0, decile spreads.

H, R = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v2/target_sweep3")
LGB_GRID = [
    dict(num_leaves=l, min_data_in_leaf=m)
    for l, m in itertools.product([15, 31, 63, 127], [200, 1000, 5000])
] + [
    dict(learning_rate=0.02, num_boost_round=750),
    dict(learning_rate=0.1, num_boost_round=150),
]
MLP_GRID = [
    dict(hidden=h, dropout=d, lr=lr)
    for h, d, lr in itertools.product(
        [[64, 32], [128, 64, 32], [256, 128]], [0.1, 0.3], [1e-3, 3e-4]
    )
]


def run(window, part, log):
    start = pd.Timestamp(f"{window}-03-01")
    end = pd.Timestamp(f"{window + 1}-03-01")
    panel = data.load_panel(extra=[R])
    feats = data.features(panel)
    pool = data.pool_and_final(
        data.rows_for(panel, H, daily=part == "daily"), H, start
    )[0]
    final = data.pool_and_final(data.rows_for(panel, H, daily=True), H, start, end)[1]
    del panel

    def record(model, target, p, t0, **extra):
        rec = dict(
            window=window,
            part=part,
            model=model,
            target=target,
            **{k: round(v, 5) for k, v in scores(final, p).items()},
            seconds=round(time.time() - t0, 1),
            **extra,
        )
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    task.CLASSIFY = False
    if part == "classes":
        task.LOSS = "mse"
        for scheme in ["decile", "fixed"]:
            task.MULTICLASS = scheme
            for m in ["logreg", "lgbm", "mlp"]:
                t0 = time.time()
                record(
                    m,
                    f"multiclass_{scheme}",
                    actual(pool, final, H, m, R, feats, start)[0],
                    t0,
                )
        task.MULTICLASS = None
    elif part == "tuning":
        task.LOSS, task.MULTICLASS = "l1", None
        for k, params in enumerate(LGB_GRID):
            t0 = time.time()
            p = actual(pool, final, H, "lgbm", R, feats, start, params=params)[0]
            record("lgbm", f"l1_setting_{k}", p, t0, params=json.dumps(params))
        for k, params in enumerate(MLP_GRID):
            t0 = time.time()
            p = actual(pool, final, H, "mlp", R, feats, start, params=params)[0]
            record("mlp", f"l1_setting_{k}", p, t0, params=json.dumps(params))
    else:  # daily
        task.LOSS, task.MULTICLASS = "l1", None
        mlp.MLP_PARAMS["max_epochs"] = 8
        for m in ["logreg", "lgbm", "mlp"]:
            t0 = time.time()
            record(
                m,
                "l1_daily_rows",
                actual(pool, final, H, m, R, feats, start)[0],
                t0,
                n_train_rows=len(pool),
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["classes", "tuning", "daily"], required=True)
    ap.add_argument("--windows", type=int, nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    models.LGB_PARAMS["num_threads"] = args.threads
    import torch

    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    for w in args.windows:
        with open(OUT / f"{args.part}_w{w}.jsonl", "a") as log:
            run(w, args.part, log)


if __name__ == "__main__":
    main()
