"""Builds daily log returns of every panel stock from build_dataset.py's adjusted closes, clipped to +-0.5.

  .venv/bin/python scripts/build_daily_returns.py
Writes data/processed/daily_returns.npz (dates, tickers, returns as dates x tickers).
"""

import sys

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd

import build_dataset as b


def main():
    u = pd.read_parquet(b.OUT / "panel.parquet", columns=["ticker"])
    spy = b.spy_prices()
    meta = b.read("tickers", ["table", "ticker", "category", "isdelisted"])
    meta = (
        meta[(meta.table == "SF1") & meta.category.isin(b.CATEGORIES)]
        .drop_duplicates("ticker")
        .set_index("ticker")
    )
    tickers = sorted(u.ticker.unique())
    delisted = meta.reindex(tickers).isdelisted.eq("Y").to_numpy()
    ff, _ = b.price_matrices(tickers, spy.index, delisted)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(ff / ff.shift(1)).clip(-0.5, 0.5).to_numpy(dtype=np.float32)
    np.savez(
        b.OUT / "daily_returns.npz",
        dates=spy.index.to_numpy(),
        tickers=np.array(tickers),
        returns=r,
    )
    print(
        f"{r.shape[0]} dates x {r.shape[1]} tickers; {np.isfinite(r).mean():.1%} known -> {b.OUT / 'daily_returns.npz'}"
    )


if __name__ == "__main__":
    main()
