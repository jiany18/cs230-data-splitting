"""Test whether extra input sets (8-K, earnings surprise, market, industry) help, one test year per run.

.venv/bin/python scripts/feature_sweep.py --window 2019
Appends to results/v3/feature_sweep_v2/w<Y>.jsonl.
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import torch

from splitstudy import data, metrics, mlp, models, task
from splitstudy.run_study import actual

H, Y = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v3/feature_sweep_v2")
GROUPS = {
    "k8": "r_k8_",
    "sue": "r_sue_",
    "mac": "r_mac_",
    "indrank": "q_",
    "onehot": "ind_",
    "insider": "r_insider_",
    "smom": "r_smom_",
}
# Known styles: each day, the 63-day return's part explained by these is "style".
STYLES = [
    "r_vol_63d",
    "r_beta_252d",
    "r_log_mcap",
    "r_earnings_yield",
    "r_book_to_price",
    "r_mom_12_1",
    "r_roa",
]


def style_residual(df):
    """Each day: the 63-day return minus its fit on the style ranks (least squares)."""
    out = np.full(len(df), np.nan)
    for _, idx in df.groupby("date").indices.items():
        X = df[STYLES].iloc[idx].fillna(0.5).to_numpy()
        X = np.column_stack([np.ones(len(X)), X])
        y = df[Y].iloc[idx].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[idx] = y - X @ beta
    return out
SETS = {
    "price": [],
    "k8": ["k8"],
    "sue": ["sue"],
    "mac": ["mac"],
    "sue_mac": ["sue", "mac"],
    "k8_sue_mac": ["k8", "sue", "mac"],
    "indrank": ["indrank"],  # Price inputs also ranked within the stock's industry.
    "onehot": ["onehot"],  # Industry as 49 yes/no inputs.
    "indrank_onehot": ["indrank", "onehot"],
    "insider": ["insider"],  # Insider trades (scripts/build_insider_features.py).
    "k8_insider": ["k8", "insider"],
    "smom": ["smom"],  # Style momentum (scripts/build_style_momentum.py).
    "k8_smom": ["k8", "smom"],
}


def add_industry_inputs(panel, price):
    """Add q_<input> ranks within (day, industry), or sector when under 10 stocks, and ind_<k> one-hot columns."""
    size = panel.groupby(["date", "famaindustry"]).ticker.transform("size")
    grp = panel.famaindustry.where(size >= 10, "sector " + panel.sicsector.astype(str))
    ranks = panel.groupby([panel.date, grp])[price].rank(pct=True).astype("float32")
    ranks.columns = ["q_" + c.removeprefix("r_") for c in price]
    onehot = pd.get_dummies(panel.famaindustry, prefix="ind", dtype="float32")
    return pd.concat([panel, ranks, onehot], axis=1)


def spread(final, p):
    d = final[["date", Y]].assign(p=p)
    d["tenth"] = d.groupby("date").p.transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)
    )
    t = d.groupby(["date", "tenth"])[Y].mean().unstack()
    return float((t[9] - t[0]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--models", nargs="+", default=["lgbm", "mlp"])
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--halflife", type=float, help="LightGBM and logistic regression: recency weighting, weight halves every N years"
    )
    ap.add_argument(
        "--halflives", nargs="+", type=float, default=[],
        help="also fit the price inputs once per recency half-life (years), in the same process",
    )
    ap.add_argument(
        "--target",
        default="return",
        choices=["return", "industry", "vol", "resid", "rresid", "beat_spy"],
        help="industry: train on the return minus its industry's median that day"
        " (sector's when the industry has under 10 stocks); vol: minus the median of"
        " stocks in the same 63-day volatility tenth that day; beat_spy: yes/no for logistic"
        " regression (did the 63-day return beat SPY's); all scored on the real return",
    )
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    models.LGB_PARAMS["num_threads"] = args.threads
    models.LGB_SEEDS = 5
    mlp.MLP_PARAMS["n_seeds"] = 3
    task.CLASSIFY, task.LOSS = args.target == "beat_spy", "l1"
    OUT.mkdir(parents=True, exist_ok=True)

    panel = data.load_panel(extra=[Y, "famaindustry", "sicsector"], news="k8", more="sue_mac")
    for more in ("insider", "smom"):
        if any(more in SETS[s] for s in args.sets):
            extra = data.load_panel(more=more)
            cols = [c for c in extra.columns if c.startswith(data.MORE_SETS[more])]
            panel = panel.merge(extra[["ticker", "date"] + cols], on=["ticker", "date"], how="left")
    feats = data.features(panel)
    price = [c for c in feats if not c.startswith(tuple(GROUPS.values()))]
    if any(g in ("indrank", "onehot") for s in args.sets for g in SETS[s]):
        panel = add_industry_inputs(panel, price)
    start = pd.Timestamp(f"{args.window}-03-01")
    end = None if args.window == 2026 else pd.Timestamp(f"{args.window + 1}-03-01")
    pool = data.pool_and_final(data.rows_for(panel, H, daily=False), H, start)[0]
    final = data.pool_and_final(data.rows_for(panel, H, daily=True), H, start, end)[1]
    target = "y_63d" if args.target == "beat_spy" else Y
    if args.target == "industry":
        sector = pool.groupby(["date", "sicsector"])[Y].transform("median")
        ind = pool.groupby(["date", "famaindustry"])[Y]
        mid = ind.transform("median").where(ind.transform("size") >= 10, sector)
        pool = pool.assign(t_rel=pool[Y] - mid)
        target = "t_rel"
    elif args.target == "resid":
        pool = pool.assign(t_rel=style_residual(pool))
        target = "t_rel"
    elif args.target == "rresid":  # Normal scores of the return ranks, minus their style fit.
        pool = pool.assign(t_rel=data.rank_style_residual(pool, Y))
        target = "t_rel"
    elif args.target == "vol":
        tenth = (pool.r_vol_63d.fillna(0.5) * 10).clip(upper=9.999).astype(int)
        mid = pool.groupby([pool.date, tenth])[Y].transform("median")
        pool = pool.assign(t_rel=pool[Y] - mid)
        target = "t_rel"
    final = final.assign(resid=style_residual(final))  # For the stock-specific IC.
    runs = [(name, args.halflife) for name in args.sets] + [("price", hl) for hl in args.halflives]
    with open(OUT / f"w{args.window}.jsonl", "a") as log:
        for m in args.models:
            for name, halflife in runs:
                cols = price + [
                    c for c in panel.columns for g in SETS[name] if c.startswith(GROUPS[g])
                ]
                t0 = time.time()
                params = {"recency_halflife": halflife} if halflife else None
                p = actual(pool, final, H, m, target, cols, start, params=params)[0]
                rec = dict(
                    window=args.window,
                    model=m,
                    inputs=name,
                    target=args.target,
                    n_inputs=len(cols),
                    halflife=halflife,
                    ic=round(float(metrics.per_date_ics(final, p, Y).mean()), 5),
                    ic_resid=round(float(metrics.per_date_ics(final, p, "resid").mean()), 5),
                    # Skill beyond the styles: neutralized prediction vs the plain return.
                    ic_beyond=round(
                        float(metrics.per_date_ics_beyond(final, p, Y, STYLES).mean()), 5
                    ),
                    top_minus_bottom=round(spread(final, p), 5),
                    n_dates=int(final.date.nunique()),
                    train_rows=len(pool),
                    seconds=round(time.time() - t0, 1),
                )
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()


if __name__ == "__main__":
    main()
