"""Builds style-momentum inputs: each style's recent long-short return times a stock's exposure to it.
  .venv/bin/python scripts/build_style_momentum.py
Writes data/processed/style_mom_features.parquet.
"""

import sys

sys.path.insert(0, ".")
import numpy as np
import pandas as pd

from splitstudy import data

OUT = "data/processed/style_mom_features.parquet"
WINDOWS = (126, 252)


def main():
    p = pd.read_parquet(data.PANEL, columns=["ticker", "date", "fwd_ret_1d"] + data.STYLES)
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    ret = p.fwd_ret_1d.clip(-0.5, 1.0)
    feats = {}
    for s in data.STYLES:
        long = ret.where(p[s] >= 0.7).groupby(p.date).mean()
        short = ret.where(p[s] <= 0.3).groupby(p.date).mean()
        # Formed on day d, earned by the close of d + 1: known on d + 1, so shift by a day.
        ls = (long - short).sort_index().shift(1).fillna(0.0)
        name = s.removeprefix("r_")
        for w in WINDOWS:
            trail = ls.rolling(w, min_periods=w).sum()
            z = trail / trail.expanding(min_periods=252).std()
            feats[f"r_smom_{name}_{w}"] = (p[s] - 0.5).to_numpy() * p.date.map(
                z
            ).to_numpy()
            last = z.dropna()
            print(
                f"{name} {w}: latest z {last.iloc[-1]:+.2f}, share of days > 0 {(last > 0).mean():.2f}",
                flush=True,
            )
    f = pd.DataFrame(
        {
            "ticker": p.ticker,
            "date": p.date,
            **{k: v.astype("float32") for k, v in feats.items()},
        }
    )
    f.to_parquet(OUT, index=False)
    print(f"{len(f):,} rows, {len(feats)} inputs -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
