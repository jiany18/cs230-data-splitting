"""Report the average real 63-day return of each predicted tenth, and top minus bottom, on the final test.

.venv/bin/python scripts/v3_deciles.py  -> deciles_w<window>.csv and preds_w<window>.parquet in the results directory
"""

import pathlib
import sys

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import torch

from splitstudy import data, metrics, mlp, models, peers, task
from splitstudy.run_study import WINDOWS, actual
from splitstudy.sequences import MonthlyHistory
from splitstudy.transformer import TF_PARAMS

START = pd.Timestamp("2021-04-01")
H = "63d"
Y = f"fwd_ret_{H}"


def tenths(final, p, y=Y):
    d = final[["date", y]].assign(p=p)
    d["tenth"] = d.groupby("date").p.transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)
    )
    by_day = d.groupby(["date", "tenth"])[y].mean().unstack()
    return by_day


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="2026")
    ap.add_argument(
        "--target",
        default="return",
        choices=["return", "resid", "rresid"],
        help="rresid: v4, train on the rank style-neutral return; MLP with 8-K; writes results/v4/"
        " (resid: the withdrawn OLS version, writes results/v4_withdrawn/)",
    )
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    v4 = args.target in ("resid", "rresid")
    out_dir = pathlib.Path({"resid": "results/v4_withdrawn", "rresid": "results/v4"}.get(args.target, "results/v3"))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    models.LGB_PARAMS["num_threads"] = args.threads
    task.CLASSIFY, task.LOSS = False, "l1"
    panel = data.load_panel(extra=[Y], news="all")
    panel["resid"] = data.style_residual(panel, Y)
    if args.target == "rresid":
        panel["rresid"] = data.rank_style_residual(panel, Y)
    train_y = {"resid": "resid", "rresid": "rresid"}.get(args.target, Y)
    feats = data.features(panel)
    news = [c for c in feats if c.startswith(("r_k8_", "r_news_"))]
    price = [c for c in feats if c not in news]
    panel, extra = peers.with_peer_averages(panel, feats)  # As run_study --peer-avg.
    s, e = WINDOWS[args.window]
    s = pd.Timestamp(s)
    pool = data.pool_and_final(data.rows_for(panel, H, daily=False), H, s)[0]
    pool = pool[pool.date >= START].reset_index(drop=True)
    final = data.pool_and_final(
        data.rows_for(panel, H, daily=True), H, s, pd.Timestamp(e) if e else None
    )[1]

    preds = {}
    models.LGB_SEEDS = 5
    preds["LightGBM, 8-K + all news"] = actual(
        pool, final, H, "lgbm", train_y, price + news, s
    )[0]
    models.LGB_SEEDS = 1
    mlp.MLP_PARAMS["n_seeds"] = 5
    if args.target == "rresid":  # The MLP with 8-K inputs.
        k8 = [c for c in news if c.startswith("r_k8_")]
        preds["MLP, 8-K"] = actual(pool, final, H, "mlp", train_y, price + k8, s)[0]
    elif v4:
        preds["MLP, 8-K + all news"] = actual(pool, final, H, "mlp", train_y, price + news, s)[0]
    else:
        preds["MLP, price only"] = actual(pool, final, H, "mlp", Y, price, s)[0]
    tf_feats = feats + extra
    store = MonthlyHistory(panel, tf_feats)
    seq = {"store": store, "pool": store.history(pool), "final": store.history(final)}
    TF_PARAMS["n_seeds"] = 3
    preds["Transformer, 8-K + all news"] = actual(
        pool, final, H, "transformer", train_y, tf_feats, s, seq
    )[0]

    ranks = [pd.Series(p, index=final.index).groupby(final.date).rank(pct=True) for p in preds.values()]
    preds["Average of the three (ranks)"] = np.mean([r.to_numpy() for r in ranks], axis=0)
    pd.DataFrame({"date": final.date.values, "ticker": final.ticker.values, **preds}).to_parquet(
        out_dir / f"preds_w{args.window}.parquet", index=False
    )
    rows = []
    for name, p in preds.items():
        t = tenths(final, p)
        tr = tenths(final, p, "resid")  # The style-neutral part of each tenth's return.
        rows.append(
            dict(
                model=name,
                ic=round(float(metrics.per_date_ics(final, p, Y).mean()), 4),
                ic_resid=round(float(metrics.per_date_ics(final, p, "resid").mean()), 4),
                ic_beyond=round(float(metrics.per_date_ics_beyond(final, p, Y, data.STYLES).mean()), 4),
                top_minus_bottom_resid=round(float((tr[9] - tr[0]).mean()), 4),
                top_tenth=round(float(t[9].mean()), 4),
                bottom_tenth=round(float(t[0].mean()), 4),
                all_stocks=round(float(final.groupby("date")[Y].mean().mean()), 4),
                top_minus_bottom=round(float((t[9] - t[0]).mean()), 4),
                days_top_beat_bottom=round(float((t[9] > t[0]).mean()), 3),
                **{f"tenth_{k + 1}": round(float(t[k].mean()), 4) for k in range(10)},
            )
        )
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"deciles_w{args.window}.csv", index=False)
    print(
        out[
            [
                "model",
                "ic",
                "ic_resid",
                "top_minus_bottom_resid",
                "top_tenth",
                "bottom_tenth",
                "all_stocks",
                "top_minus_bottom",
                "days_top_beat_bottom",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
