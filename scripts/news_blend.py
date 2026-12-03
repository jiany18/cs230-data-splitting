"""Scores models and rank-average blends of up to three of them, with and without news, for the 63-day return.

  .venv/bin/python scripts/news_blend.py --window 2026 --news all
Writes results/v3/news_blend_<window>_<news>.csv (IC of each blend).
"""

import argparse
import itertools
import pathlib
import sys

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import torch

from splitstudy import data, metrics, mlp, models, task
from splitstudy.run_study import WINDOWS, actual

START = pd.Timestamp("2021-04-01")
H = "63d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="2026")
    ap.add_argument("--news", default="all", choices=["k8", "compact", "all"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    models.LGB_PARAMS["num_threads"] = args.threads
    task.CLASSIFY, task.LOSS = False, "l1"
    y = f"fwd_ret_{H}"
    panel = data.load_panel(extra=[y], news=args.news)
    news = [c for c in data.features(panel) if c.startswith(("r_k8_", "r_news_"))]
    price = [c for c in data.features(panel) if c not in news]
    s, e = WINDOWS[args.window]
    s = pd.Timestamp(s)
    pool = data.pool_and_final(data.rows_for(panel, H, daily=False), H, s)[0]
    pool = pool[pool.date >= START].reset_index(drop=True)
    final = data.pool_and_final(
        data.rows_for(panel, H, daily=True), H, s, pd.Timestamp(e) if e else None
    )[1]

    models.LGB_SEEDS = 5
    mlp.MLP_PARAMS["n_seeds"] = 5
    preds = {
        "lgbm_news": actual(pool, final, H, "lgbm", y, price + news, s)[0],
        "lgbm_price": actual(pool, final, H, "lgbm", y, price, s)[0],
        "mlp_price": actual(pool, final, H, "mlp", y, price, s)[0],
        "mlp_news": actual(pool, final, H, "mlp", y, price + news, s)[0],
        "linear_price": actual(pool, final, H, "logreg", y, price, s)[0],
    }
    ranks = {
        k: pd.Series(v, index=final.index).groupby(final.date).rank(pct=True)
        for k, v in preds.items()
    }
    rows = []
    for k in range(1, 4):
        for combo in itertools.combinations(ranks, k):
            p = np.mean([ranks[c].to_numpy() for c in combo], axis=0)
            ic = metrics.per_date_ics(final, p, y)
            rows.append(
                dict(
                    window=args.window,
                    news=args.news,
                    blend=" + ".join(combo),
                    ic=round(float(ic.mean()), 5),
                )
            )
    r = pd.DataFrame(rows).sort_values("ic", ascending=False)
    out = pathlib.Path(f"results/v3/news_blend_{args.window}_{args.news}.csv")
    r.to_csv(out, index=False)
    print(r.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
