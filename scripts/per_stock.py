"""Compares one model per stock or per sector with one pooled model, on nine yearly tests.
Scores IC and IC beyond styles, with per-stock models next to the pooled model on the same stocks.
  .venv/bin/python scripts/per_stock.py --window 2019  # appends results/v3/per_stock/w<Y>.jsonl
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

from feature_sweep import GROUPS
from splitstudy import data, metrics, models, task

H, Y = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v3/per_stock")
MIN_DAYS = 500


def score(final, p, name, window, extra=None):
    ok = ~np.isnan(p)
    f, q = final[ok], p[ok]
    return dict(
        window=window,
        model=name,
        ic=round(float(metrics.per_date_ics(f, q, Y).mean()), 5),
        ic_beyond=round(
            float(metrics.per_date_ics_beyond(f, q, Y, data.STYLES).mean()), 5
        ),
        coverage=round(float(ok.mean()), 3),
        **(extra or {}),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    models.LGB_PARAMS["num_threads"] = args.threads
    task.CLASSIFY, task.LOSS = False, "l1"
    OUT.mkdir(parents=True, exist_ok=True)
    panel = data.load_panel(extra=[Y, "sicsector"])
    feats = data.features(panel)
    price = [c for c in feats if not c.startswith(tuple(GROUPS.values()))]
    start = pd.Timestamp(f"{args.window}-03-01")
    end = None if args.window == 2026 else pd.Timestamp(f"{args.window + 1}-03-01")
    monthly = data.pool_and_final(data.rows_for(panel, H, daily=False), H, start)[0]
    daily = data.pool_and_final(data.rows_for(panel, H, daily=True), H, start)[0]
    final = data.pool_and_final(data.rows_for(panel, H, daily=True), H, start, end)[
        1
    ].reset_index(drop=True)
    recs = []

    t0 = time.time()
    p_pool = models.fit_predict("logreg", monthly, final, price, Y)
    recs.append(
        score(
            final,
            p_pool,
            "pooled linear",
            args.window,
            {"seconds": round(time.time() - t0, 1)},
        )
    )

    t0 = time.time()
    p_stock = np.full(len(final), np.nan)
    p_mean = np.full(len(final), np.nan)
    rows = final.groupby("ticker").indices
    n_models = 0
    for tic, g in daily.groupby("ticker"):
        if tic not in rows or len(g) < MIN_DAYS:
            continue
        idx = rows[tic]
        p_stock[idx] = models.fit_predict("logreg", g, final.iloc[idx], price, Y)
        p_mean[idx] = g[Y].mean()
        n_models += 1
    covered = ~np.isnan(p_stock)
    recs.append(
        score(
            final,
            p_stock,
            "per-stock linear",
            args.window,
            {"stocks": n_models, "seconds": round(time.time() - t0, 1)},
        )
    )
    recs.append(score(final, p_mean, "per-stock mean", args.window))
    recs.append(
        score(
            final,
            np.where(covered, p_pool, np.nan),
            "pooled linear, same stocks",
            args.window,
        )
    )

    t0 = time.time()
    p_lgbm = models.fit_predict("lgbm", monthly, final, price, Y)
    recs.append(
        score(
            final,
            p_lgbm,
            "pooled LightGBM",
            args.window,
            {"seconds": round(time.time() - t0, 1)},
        )
    )
    t0 = time.time()
    p_sector = np.full(len(final), np.nan)
    for sec, g in monthly.groupby("sicsector"):
        idx = np.flatnonzero((final.sicsector == sec).to_numpy())
        if len(idx) and len(g) >= 2000:
            p_sector[idx] = models.fit_predict("lgbm", g, final.iloc[idx], price, Y)
    recs.append(
        score(
            final,
            p_sector,
            "per-sector LightGBM",
            args.window,
            {"seconds": round(time.time() - t0, 1)},
        )
    )
    recs.append(
        score(
            final,
            np.where(~np.isnan(p_sector), p_lgbm, np.nan),
            "pooled LightGBM, same stocks",
            args.window,
        )
    )

    with open(OUT / f"w{args.window}.jsonl", "a") as log:
        for r in recs:
            print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
