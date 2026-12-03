"""Compares input sets with and without news: base, k8, all, compact, residual, weekly, interactions.

  .venv/bin/python scripts/news_followup.py --variants compact residual weekly
Writes results/v3/news_followup.csv (one row per variant, model and target).
"""

import argparse
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore", message="An input array is constant")

sys.path.insert(0, ".")
import numpy as np
import pandas as pd

from splitstudy import data, metrics, mlp, models, task
from splitstudy.run_study import WINDOWS, actual

START = pd.Timestamp("2021-04-01")
PICK_END = pd.Timestamp("2025-03-01")  # Compact inputs are picked on earlier rows only.
OUT = pathlib.Path(__import__("os").environ.get("FOLLOWUP_OUT", "results/v3/news_followup.csv"))
H = "63d"


def pick_compact(rows, news, k=8):
    """News inputs with the largest mean |within-day IC| before PICK_END."""
    d = rows[rows.date < PICK_END]
    scores = {}
    for c in news:
        x = d[["date", c, f"fwd_ret_{H}"]].dropna()
        if x.date.nunique() < 12:
            continue
        ic = x.groupby("date").apply(
            lambda t: t[c].corr(t[f"fwd_ret_{H}"], method="spearman"),
            include_groups=False,
        )
        if ic.notna().sum() >= 12:
            scores[c] = ic.mean() / (ic.std() + 1e-9)  # IC t-like ratio: stable signs.
    s = pd.Series(scores).dropna()
    return list(s.abs().sort_values(ascending=False).head(k).index), s


def residualize(df, cols, price):
    """Per date, the residual of each news rank after regressing on the price ranks."""
    out = {c: np.full(len(df), np.nan) for c in cols}
    for _, idx in df.groupby("date").indices.items():
        X = df[price].iloc[idx].fillna(0.5).to_numpy()
        X = np.column_stack([np.ones(len(X)), X])
        for c in cols:
            y = df[c].iloc[idx].to_numpy()
            ok = ~np.isnan(y)
            if ok.sum() > X.shape[1] + 5:
                beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
                r = np.full(len(y), np.nan)
                r[ok] = y[ok] - X[ok] @ beta
                out[c][idx] = r
    res = pd.DataFrame({f"{c}_res": v for c, v in out.items()}, index=df.index)
    # Back to within-day ranks, like every other input.
    return res.groupby(df.date).rank(pct=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["base", "k8", "all", "compact", "residual", "weekly", "interactions"],
    )
    ap.add_argument("--models", nargs="+", default=["logreg", "lgbm", "mlp"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--window", default="2026")
    ap.add_argument("--seed", type=int, help="LightGBM and MLP seed (default: their defaults)")
    ap.add_argument(
        "--targets", nargs="+", default=["return_abs_error"], help="add beat_spy for the yes/no target"
    )
    args = ap.parse_args()
    models.LGB_PARAMS["num_threads"] = args.threads
    if args.seed is not None:
        models.LGB_PARAMS["seed"] = args.seed
        mlp.MLP_PARAMS["seed"] = args.seed
    OUT.parent.mkdir(parents=True, exist_ok=True)

    panel = data.load_panel(extra=[f"fwd_ret_{H}"], news="every")
    panel = panel[panel.date >= START].reset_index(drop=True)
    news = [c for c in panel.columns if c.startswith(("r_k8_", "r_news_all_"))]
    price = [c for c in data.features(panel) if not c.startswith(("r_k8_", "r_news_"))]
    s, e = WINDOWS[args.window]
    s = pd.Timestamp(s)
    labelled = data.rows_for(panel, H, daily=True)
    pool_me = data.pool_and_final(data.rows_for(panel, H, daily=False), H, s)[0]
    final = data.pool_and_final(labelled, H, s, pd.Timestamp(e) if e else None)[1]
    compact, scores = pick_compact(pool_me, news)
    print(
        "compact inputs:", {c: round(float(scores[c]), 2) for c in compact}, flush=True
    )

    sets, pools, finals = {}, {}, {}
    if "base" in args.variants:
        sets["base"] = price
    if "k8" in args.variants:
        sets["k8"] = price + [c for c in news if c.startswith("r_k8_")]
    if "all" in args.variants:
        sets["all"] = price + news
    if "compact" in args.variants:
        sets["compact"] = price + compact
    if "residual" in args.variants:
        both = pd.concat([pool_me, final], keys=["pool", "final"])
        res = residualize(both.reset_index(drop=True), compact, price)
        res.index = both.index
        pools["residual"] = pd.concat(
            [pool_me, res.loc["pool"].set_axis(pool_me.index)], axis=1
        )
        finals["residual"] = pd.concat(
            [final, res.loc["final"].set_axis(final.index)], axis=1
        )
        sets["residual"] = price + list(res.columns)
    if "weekly" in args.variants:
        fri = labelled[labelled.date.dt.dayofweek == 4]
        pools["weekly"] = data.pool_and_final(fri, H, s)[0]
        sets["weekly"] = price + compact
    if "interactions" in args.variants:
        extra = {}
        for name, df in (("pool", pool_me), ("final", final)):
            calm = 1 - df["r_vol_63d"].fillna(0.5)
            recent = 1 - df["r_k8_days_since_earnings"].fillna(0.5)
            extra[name] = pd.DataFrame(
                {
                    **{f"{c}_x_calm": df[c] * calm for c in compact},
                    **{f"{c}_x_earn": df[c] * recent for c in compact},
                },
                index=df.index,
            )
        pools["interactions"] = pd.concat([pool_me, extra["pool"]], axis=1)
        finals["interactions"] = pd.concat([final, extra["final"]], axis=1)
        sets["interactions"] = price + compact + list(extra["pool"].columns)

    rows = []
    for target in args.targets:
        task.CLASSIFY = target == "beat_spy"
        task.LOSS = "mse" if task.CLASSIFY else "l1"
        y = f"y_{H}" if task.CLASSIFY else f"fwd_ret_{H}"
        for m in args.models:
            for name, feats in sets.items():
                pool = pools.get(name, pool_me)
                fin = finals.get(name, final)
                p = actual(pool, fin, H, m, y, feats, s)[0]
                rec = dict(
                    seed=args.seed,
                    window=args.window,
                    target=target,
                    model=m,
                    variant=name,
                    n_inputs=len(feats),
                    train_rows=len(pool),
                    ic=round(
                        float(metrics.per_date_ics(fin, p, f"fwd_ret_{H}").mean()), 5
                    ),
                    auc=round(float(metrics.per_date_aucs(fin, p, f"y_{H}").mean()), 5),
                )
                rows.append(rec)
                print(json.dumps(rec), flush=True)
                old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
                keys = ["seed", "window", "target", "model", "variant"]
                new = pd.concat([old, pd.DataFrame([rec])]).drop_duplicates(
                    keys, keep="last"
                )
                new.to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
