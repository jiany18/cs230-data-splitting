"""Builds day-by-day inputs per panel stock: price, volume, news and 8-K filings, as one channels x dates x tickers array.

  .venv/bin/python scripts/build_daily_paths.py
Writes data/processed/daily_paths.npz.
"""

import glob
import sys

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import build_dataset as b
from build_news_extra_features import articles, pairs
from build_news_features import trading_day

# return: log(close_t / close_t-1) clipped to +-0.5. volume: log(dollar volume / past 63-day mean) clipped to +-5.
# news_count and filings are log(1 + n). news_tone is the mean FinBERT P(pos) - P(neg), 0 with no articles.
CHANNELS = ["return", "volume", "news_count", "news_tone", "filings"]


def daily_matrix(df, value, cal, tickers, how):
    """Sum or mean of `value` per (day, ticker), as a dates x tickers array (0 where none)."""
    g = df.groupby(["day", "ticker"])[value].agg(how)
    m = g.unstack("ticker").reindex(index=cal, columns=tickers)
    return m.fillna(0.0).to_numpy(np.float32)


def main():
    u = pd.read_parquet(b.OUT / "panel.parquet", columns=["ticker"])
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
    ff, dv = b.price_matrices(tickers, cal, delisted)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.log(ff / ff.shift(1)).clip(-0.5, 0.5).to_numpy(np.float32)
        vol = np.log(dv / dv.shift(1).rolling(63, min_periods=20).mean()).clip(-5, 5)
    vol = vol.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(np.float32)

    d = articles(cal)
    p = pairs(d, set(tickers))
    scores = (
        pd.concat(
            [
                pd.read_parquet(f, columns=["id", "p_pos", "p_neg"])
                for f in sorted(
                    glob.glob("data/processed/news_scores/massive_news/*.parquet")
                )
                if "id" in pq.read_schema(f).names
            ]
        )
        .drop_duplicates("id")
        .set_index("id")
    )
    tone = (scores.p_pos - scores.p_neg).reindex(d.id.to_numpy()).to_numpy(np.float32)
    p["tone"] = tone[p.art.to_numpy()]
    p["one"] = 1.0
    p["day"] = pd.to_datetime(p.day)
    news_n = np.log1p(daily_matrix(p, "one", cal, tickers, "sum"))
    news_tone = daily_matrix(p.dropna(subset=["tone"]), "tone", cal, tickers, "mean")

    k8 = pd.read_parquet("data/raw/edgar/8k_index.parquet")
    tc = pd.read_parquet("data/raw/edgar/ticker_cik.parquet").assign(
        cik=lambda t: t.cik.astype(int)
    )
    k8 = k8.merge(tc, on="cik")
    k8 = k8[k8.ticker.isin(tickers)]
    k8["day"] = pd.to_datetime(
        trading_day(pd.to_datetime(k8.acceptanceDateTime, utc=True), cal)
    )
    k8 = k8.dropna(subset=["day"]).assign(one=1.0)
    filings = np.log1p(daily_matrix(k8, "one", cal, tickers, "sum"))

    paths = np.stack([ret, vol, news_n, news_tone, filings]).astype(np.float32)
    np.savez(
        b.OUT / "daily_paths.npz",
        dates=cal.to_numpy(),
        tickers=np.array(tickers),
        channels=np.array(CHANNELS),
        paths=paths,
    )
    recent = cal >= pd.Timestamp("2021-04-01")
    print(f"{paths.shape} -> {b.OUT / 'daily_paths.npz'}")
    print(
        "stock-days with news since April 2021:",
        round(float((news_n[recent] > 0).mean()), 3),
        "| with an 8-K:",
        round(float((filings[recent] > 0).mean()), 4),
    )


if __name__ == "__main__":
    main()
