"""Model-free checks of each news and 8-K input: coverage, IC by year, redundancy with price inputs, sentiment spread.

  .venv/bin/python scripts/diagnose_news.py
Writes results/v3/diagnosis/*.csv and prints a summary.
"""

import pathlib
import sys

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from splitstudy import data

OUT = pathlib.Path("results/v3/diagnosis")
START = pd.Timestamp("2021-04-01")


def daily_ic(df, x, y):
    """Per-date Spearman correlation (Pearson on within-day ranks). Dates with under 5 values are dropped."""
    d = df[["date", x, y]].dropna()
    d = d[d.groupby("date")[x].transform("nunique") > 4]
    if d.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date"))
    g = d.groupby("date")
    rx = g[x].rank() - g[x].transform("size").add(1).div(2)
    ry = g[y].rank() - g[y].transform("size").add(1).div(2)
    num = (rx * ry).groupby(d.date).sum()
    den = np.sqrt((rx**2).groupby(d.date).sum() * (ry**2).groupby(d.date).sum())
    return (num / den).dropna()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = data.load_panel(extra=["fwd_ret_63d", "fwd_ret_1d"], news="every")
    panel = panel[panel.date >= START]
    me = panel[panel.is_month_end].copy()
    me["year"] = me.date.dt.year
    news = [c for c in me.columns if c.startswith(("r_news_", "r_k8_"))]
    price = [c for c in data.features(me) if c not in news]
    print(
        f"{len(me):,} month-end rows, {len(news)} news inputs, {len(price)} price inputs"
    )

    rows = []
    for c in news:
        ic63 = daily_ic(me, c, "fwd_ret_63d")
        ic1 = daily_ic(panel.sample(frac=0.15, random_state=0), c, "fwd_ret_1d")
        by_year = ic63.groupby(ic63.index.year).mean()
        rows.append(
            dict(
                input=c.removeprefix("r_"),
                coverage=me[c].notna().mean(),
                ic_63d=ic63.mean(),
                ic_63d_t=ic63.mean() / (ic63.std() / np.sqrt(len(ic63))),
                ic_1d=ic1.mean(),
                share_dates_positive=(ic63 > 0).mean(),
                **{f"ic_63d_{y}": v for y, v in by_year.items()},
            )
        )
    t = pd.DataFrame(rows).sort_values("ic_63d", key=lambda s: s.abs(), ascending=False)
    t.to_csv(OUT / "news_input_ic.csv", index=False)

    base = pd.DataFrame(
        [
            dict(
                input=c.removeprefix("r_"), ic_63d=daily_ic(me, c, "fwd_ret_63d").mean()
            )
            for c in price
        ]
    ).sort_values("ic_63d", key=lambda s: s.abs(), ascending=False)
    base.to_csv(OUT / "price_input_ic.csv", index=False)

    top_price = ["r_" + c for c in base.input.head(8)]
    top_news = ["r_" + c for c in t.input.head(12)]
    red = me[top_news + top_price].corr(method="spearman").loc[top_news, top_price]
    red.to_csv(OUT / "redundancy.csv")

    spread = []
    for c in [x for x in news if "_sent_" in x]:
        d = me[["date", c, "fwd_ret_63d"]].dropna()
        d["q"] = d.groupby("date")[c].transform(
            lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)
        )
        m = d.groupby("q").fwd_ret_63d.mean()
        spread.append(
            dict(
                input=c.removeprefix("r_"),
                top_fifth=m.get(4),
                bottom_fifth=m.get(0),
                spread=m.get(4) - m.get(0),
            )
        )
    pd.DataFrame(spread).to_csv(OUT / "sentiment_spread.csv", index=False)

    cov = (
        me.groupby("year")[[c for c in news if c.endswith(("_n_21", "_sent_63"))]]
        .apply(lambda g: g.notna().mean())
        .round(3)
    )
    cov.to_csv(OUT / "coverage_by_year.csv")

    pd.set_option("display.width", 220)
    print("\nNews inputs by |IC| at 63 days (top 20):")
    print(t.head(20).round(4).to_string(index=False))
    print("\nStrongest price inputs:")
    print(base.head(8).round(4).to_string(index=False))
    print("\nRedundancy (news vs price, rank corr):")
    print(red.round(2).to_string())
    print("\nSentiment top-minus-bottom fifth, mean 63-day return:")
    print(pd.DataFrame(spread).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
