"""Builds long look-back inputs per stock and day: 2-4 year returns, long volatility, and old financials.
Uses data up to the row's date only. Prices start in 2012, so 4-year inputs start in 2016.
Usage: .venv/bin/python scripts/build_long_features.py -> data/processed/long_features.parquet
"""

import sys

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd

import build_dataset as b

OUT = b.OUT / "long_features.parquet"
LAGGED = [
    "roa",
    "rev_growth",
    "grossmargin",
    "earnings_yield",
    "asset_growth",
    "netmargin",
]


def main():
    u = pd.read_parquet(b.OUT / "panel.parquet", columns=["ticker", "date"] + LAGGED)
    spy = b.spy_prices()
    cal = spy.index
    meta = b.read("tickers", ["table", "ticker", "category", "isdelisted"])
    meta = (
        meta[(meta.table == "SF1") & meta.category.isin(b.CATEGORIES)]
        .drop_duplicates("ticker")
        .set_index("ticker")
    )
    tickers = sorted(u.ticker.unique())
    delisted = meta.reindex(tickers).isdelisted.eq("Y").to_numpy()
    ff, _ = b.price_matrices(tickers, cal, delisted)
    ret = ff / ff.shift(1) - 1
    mats = {
        "long_ret_504d": ff / ff.shift(504) - 1,
        "long_ret_756d": ff / ff.shift(756) - 1,
        "long_ret_1008d": ff / ff.shift(1008) - 1,
        "long_ret_36_12": ff.shift(252) / ff.shift(756) - 1,
        "long_vol_252d": ret.rolling(252, min_periods=200).std(),
        "long_vol_756d": ret.rolling(756, min_periods=600).std(),
        "long_dd_1008d": ff / ff.rolling(1008, min_periods=756).max(),
        "long_up_1008d": ff / ff.rolling(1008, min_periods=756).min(),
    }
    ri = cal.get_indexer(u.date)
    ci = pd.Index(tickers).get_indexer(u.ticker)
    assert (ri >= 0).all() and (ci >= 0).all()
    f = u[["ticker", "date"]].copy()
    for name, m in mats.items():
        f[name] = m.to_numpy(dtype="float32")[ri, ci]
    # Financials as they were 1 and 3 years earlier (the panel row from that trading day).
    key = u.set_index(["ticker", "date"])[LAGGED]
    for lag, tag in ((252, "1y"), (756, "3y")):
        past = np.where(
            ri - lag >= 0, cal.to_numpy()[np.maximum(ri - lag, 0)], np.datetime64("NaT")
        )
        prev = key.reindex(pd.MultiIndex.from_arrays([u.ticker, pd.to_datetime(past)]))
        for c in LAGGED:
            f[f"long_{c}_{tag}"] = prev[c].to_numpy(dtype="float32")
    cols = [c for c in f if c.startswith("long_")]
    f[cols] = f[cols].replace([np.inf, -np.inf], np.nan)
    ranks = f.groupby("date")[cols].rank(pct=True).astype("float32")
    ranks.columns = [f"r_{c}" for c in cols]
    f = pd.concat([f, ranks], axis=1)
    f.to_parquet(OUT, index=False)
    recent = f[f.date >= "2021-04-01"]
    print(f"{len(f):,} rows, {len(cols)} inputs -> {OUT}")
    print("coverage from April 2021:", recent[cols].notna().mean().round(2).to_dict())


if __name__ == "__main__":
    main()
