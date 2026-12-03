"""Compares stock-model inputs (ranks, raw values, market numbers, a market-return forecast) per test year.
Models: linear and 64-32 MLP, 63-day return target, absolute-error loss. Scores: IC, MAE, direction accuracy.
  .venv/bin/python scripts/market_inputs.py --window 2019 [--models mlp --out DIR]  # appends w<Y>.jsonl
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
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import Ridge

from feature_sweep import GROUPS
from splitstudy import data, metrics, models, task
from splitstudy.run_study import actual

H, Y = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v3/market_inputs")
MARKET = pathlib.Path("data/processed/market_daily.parquet")
FRED = {"vix": "VIXCLS", "term": "T10Y2Y", "credit": "BAA10Y"}
SPY_COLS = [
    "spy_ret21",
    "spy_ret63",
    "spy_ret252",
    "spy_vol63",
    "vix",
    "term",
    "credit",
]
UNIV_COLS = ["univ_ret63", "univ_disp21", "univ_breadth63"]
VARIANTS = [
    "ranks",
    "raw",
    "ranks_raw",
    "ranks_mkt",
    "ranks_mkt_x",
    "ranks_raw_mkt",
    "ranks_mktpred",
    "two_stage",
]


def market_daily(panel):
    """One row per SPY trading day: market numbers known that day and 63-day forward returns with end dates."""
    if MARKET.exists():
        return pd.read_parquet(MARKET)
    spy = pd.read_parquet(
        "data/parquet/funds.parquet",
        columns=["ticker", "date", "closeadj"],
        filters=[("ticker", "==", "SPY")],
    )
    spy["date"] = pd.to_datetime(spy.date)
    px = spy.drop_duplicates("date").set_index("date").closeadj.sort_index()
    m = pd.DataFrame(index=px.index)
    for k in (21, 63, 252):
        m[f"spy_ret{k}"] = px / px.shift(k) - 1
    m["spy_vol63"] = px.pct_change().rolling(63).std() * np.sqrt(252)
    for name, series in FRED.items():
        f = pd.read_csv(f"data/raw/fred/{series}.csv")
        f.columns = ["date", "value"]
        f["date"] = pd.to_datetime(f.date)
        f["value"] = pd.to_numeric(f.value, errors="coerce")
        s = f.dropna().set_index("date").value.sort_index()
        m[name] = s.reindex(m.index, method="ffill").shift(1)  # Previous day's value.
    m["spy_fwd63"] = px.shift(-63) / px - 1
    m["spy_end63"] = pd.Series(px.index, index=px.index).shift(-63)
    g = panel.groupby("date")
    m = m.join(
        pd.DataFrame(
            {
                "univ_ret63": g.ret_63d.mean(),
                "univ_disp21": g.ret_21d.std(),
                "univ_breadth63": panel.ret_63d.gt(0)
                .where(panel.ret_63d.notna())
                .groupby(panel.date)
                .mean(),
                "univ_fwd63": g[Y].mean(),
                "univ_end63": g.end_63d.max(),
            }
        )
    )
    m = m.rename_axis("date").reset_index()
    m.to_parquet(MARKET, index=False)
    return m


def standardize(pool, final, cols, prefix):
    """Add clipped (pool 1st/99th percentile), standardized copies of cols with missing set to 0. Returns the new names."""
    names = []
    for c in cols:
        lo, hi = pool[c].quantile([0.01, 0.99])
        x = pool[c].clip(lo, hi)
        mu, sd = x.mean(), x.std() or 1.0
        for df in (pool, final):
            df[prefix + c] = (
                ((df[c].clip(lo, hi) - mu) / sd).fillna(0.0).astype("float32")
            )
        names.append(prefix + c)
    return names


def spy_model(rows, cut):
    """Ridge on the standardized SPY and FRED numbers, rows whose 63 days end before cut."""
    tr = rows[rows.spy_end63 < cut]
    mu, sd = tr[SPY_COLS].mean(), tr[SPY_COLS].std()
    m = Ridge(alpha=1.0).fit((tr[SPY_COLS] - mu) / sd, tr.spy_fwd63)
    return lambda d: m.predict(((d[SPY_COLS] - mu) / sd).fillna(0.0))


def market_forecasts(mk, start, pool_dates, final_dates):
    """Forecasts of the 2,000 stocks' next-63-day average return, and their scores."""
    rows = mk.dropna(subset=SPY_COLS + ["spy_fwd63"])
    by_date = mk.set_index("date")
    spy_fc = pd.Series(
        spy_model(rows, start)(by_date.loc[final_dates]), index=final_dates
    )
    known = mk[mk.univ_end63 < start].dropna(subset=["univ_fwd63", "spy_fwd63"])
    b, a = np.polyfit(known.spy_fwd63, known.univ_fwd63, 1)
    long_fc = a + b * spy_fc
    # Short-history model: 2014+ days, all 10 numbers, the stock average as the target.
    cols = SPY_COLS + UNIV_COLS
    k = known.dropna(subset=cols)
    mu, sd = k[cols].mean(), k[cols].std()
    short = Ridge(alpha=1.0).fit((k[cols] - mu) / sd, k.univ_fwd63)
    short_fc = pd.Series(
        short.predict(((by_date.loc[final_dates, cols] - mu) / sd).fillna(0.0)),
        index=final_dates,
    )
    # Each training month end gets a forecast from data known then (ranks_mktpred input).
    wf = pd.Series(
        [spy_model(rows, d)(by_date.loc[[d]])[0] for d in pool_dates], index=pool_dates
    )
    real = by_date.loc[final_dates, "univ_fwd63"]
    bench = known.univ_fwd63.mean()
    spy_bench = rows[rows.spy_end63 < start].spy_fwd63.mean()
    recs = []
    for name, f, t, base in (
        ("market model (SPY since 1999, mapped)", long_fc, real, bench),
        ("market model (2014+, 10 numbers)", short_fc, real, bench),
        (
            "SPY forecast vs SPY",
            spy_fc,
            by_date.loc[final_dates, "spy_fwd63"],
            spy_bench,
        ),
    ):
        ok = t.notna().to_numpy()
        f, t = f[ok], t[ok]
        recs.append(
            dict(
                kind="market",
                name=name,
                oos_r2=round(
                    float(1 - ((t - f) ** 2).sum() / ((t - base) ** 2).sum()), 4
                ),
                corr=round(float(np.corrcoef(f, t)[0, 1]), 4),
                sign_acc=round(float((np.sign(f) == np.sign(t)).mean()), 4),
                share_up=round(float((t > 0).mean()), 4),
                fc_lo=round(float(f.min()), 4),
                fc_hi=round(float(f.max()), 4),
                n_days=int(ok.sum()),
            )
        )
    return dict(long=long_fc, short=short_fc, spy=spy_fc, wf=wf, bench=bench), recs


def scores(final, p):
    y = final[Y].to_numpy(np.float64)
    p = np.asarray(p, np.float64)
    d = pd.DataFrame({"date": final.date.to_numpy(), "p": p, "y": y})
    g = d.groupby("date")
    pm, ym = g.p.mean(), g.y.mean()
    nz = y != 0
    out = dict(
        mae=round(float(np.abs(p - y).mean()), 5),
        dir_acc=round(float((np.sign(p[nz]) == np.sign(y[nz])).mean()), 4),
        day_corr=round(float(pm.corr(ym)), 4) if pm.std() > 0 else None,
        day_mae=round(float((pm - ym).abs().mean()), 5),
        day_lo=round(float(pm.min()), 4),
        day_hi=round(float(pm.max()), 4),
    )
    if np.std(p) > 0:
        out["ic"] = round(float(metrics.per_date_ics(final, p, Y).mean()), 5)
    return out, pm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--models", nargs="+", default=["logreg", "mlp"])
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--linear-seeds", type=int, default=3)
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out)
    torch.set_num_threads(args.threads)
    task.CLASSIFY, task.LOSS = False, "l1"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    first = data.load_panel(extra=[Y])
    ranks = [
        c for c in data.features(first) if not c.startswith(tuple(GROUPS.values()))
    ]
    raw = [c[2:] for c in ranks]
    panel = data.load_panel(extra=[Y] + raw)
    del first
    mk = market_daily(panel)
    start = pd.Timestamp(f"{args.window}-03-01")
    end = None if args.window == 2026 else pd.Timestamp(f"{args.window + 1}-03-01")
    pool = data.pool_and_final(data.rows_for(panel, H, daily=False), H, start)[0]
    final = data.pool_and_final(data.rows_for(panel, H, daily=True), H, start, end)[1]
    del panel
    day_cols = ["date", "univ_fwd63"] + SPY_COLS + UNIV_COLS
    pool = pool.merge(mk[day_cols], on="date", how="left")
    final = final.merge(mk[day_cols], on="date", how="left")
    pool["rel_63d"] = pool[Y] - pool.univ_fwd63
    final["rel_63d"] = final[Y] - final.univ_fwd63

    fc, market_recs = market_forecasts(
        mk, start, np.sort(pool.date.unique()), np.sort(final.date.unique())
    )
    pool["mktpred"] = pool.date.map(fc["wf"])
    final["mktpred"] = final.date.map(fc["spy"])
    z_raw = standardize(pool, final, raw, "z_")
    z_mkt = standardize(pool, final, SPY_COLS + UNIV_COLS, "z_")
    z_pred = standardize(pool, final, ["mktpred"], "z_")
    x_cols = (
        [f"x_{r}_{m}" for r in ranks for m in z_mkt]
        if "ranks_mkt_x" in args.variants
        else []
    )

    def interactions(df):
        cols = {
            f"x_{r}_{m}": ((df[r].fillna(0.5) - 0.5) * df[m]).astype("float32")
            for r in ranks
            for m in z_mkt
        }
        return pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)

    if x_cols:
        pool, final = interactions(pool), interactions(final)
    inputs = {
        "ranks": ranks,
        "raw": z_raw,
        "ranks_raw": ranks + z_raw,
        "ranks_mkt": ranks + z_mkt,
        "ranks_mkt_x": ranks + z_mkt + x_cols,
        "ranks_raw_mkt": ranks + z_raw + z_mkt,
        "ranks_mktpred": ranks + z_pred,
        "two_stage": ranks,
    }
    print(
        f"{args.window}: data ready in {time.time() - t0:.0f}s; pool {len(pool):,}, final {len(final):,}",
        flush=True,
    )

    days = {"real": final.groupby("date")[Y].mean()}
    with open(out_dir / f"w{args.window}.jsonl", "a") as log:

        def write(rec):
            rec = {"window": args.window, **rec}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

        for r in market_recs:
            write(r)
        const = float(pool[Y].median())
        s, _ = scores(final, np.full(len(final), const))
        write(dict(kind="stock", model="none", variant=f"constant {const:+.4f}", **s))
        for model in args.models:
            for v in args.variants:
                t1 = time.time()
                y = "rel_63d" if v == "two_stage" else Y
                if model == "mlp":
                    p = actual(
                        pool,
                        final,
                        H,
                        "mlp",
                        y,
                        inputs[v],
                        start,
                        params={"n_seeds": 3},
                    )[0]
                else:  # liblinear seeds from numpy's global RNG, so average several seeds.
                    p = []
                    for seed in range(args.linear_seeds):
                        np.random.seed(seed)
                        p.append(
                            models.fit_predict("logreg", pool, final, inputs[v], y)
                        )
                    p = np.mean(p, axis=0)
                p = np.asarray(p, np.float64)
                secs = round(time.time() - t1, 1)
                if v != "two_stage":
                    s, pm = scores(final, p)
                    write(
                        dict(
                            kind="stock",
                            model=model,
                            variant=v,
                            n_inputs=len(inputs[v]),
                            seconds=secs,
                            **s,
                        )
                    )
                    days[f"{model}|{v}"] = pm
                    continue
                d = final.date
                for name, add in (
                    ("two_stage", d.map(fc["long"]).to_numpy()),
                    ("two_stage_short", d.map(fc["short"]).to_numpy()),
                    ("two_stage_no_forecast", np.full(len(final), fc["bench"])),
                    ("two_stage_perfect", final.univ_fwd63.to_numpy()),
                ):
                    s, pm = scores(final, p + add)
                    write(
                        dict(
                            kind="stock",
                            model=model,
                            variant=name,
                            n_inputs=len(ranks),
                            seconds=secs,
                            **s,
                        )
                    )
                    days[f"{model}|{name}"] = pm
    out = pd.DataFrame(days).rename_axis("date").reset_index()
    out.to_parquet(out_dir / f"days_w{args.window}.parquet", index=False)
    print(f"{args.window}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
