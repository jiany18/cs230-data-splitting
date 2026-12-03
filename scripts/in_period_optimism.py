"""Measures how much of a linear model's in-period IC carries over to other years, per universe.

Compares a fit scored on its own years with a leave-one-year-out fit.
Run: .venv/bin/python scripts/in_period_optimism.py
"""

import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PANELS = {
    "2,000 largest stocks": "data/processed/panel.parquet",
    "Stocks ranked 2,001-3,000": "data/processed/panel_u2.parquet",
}


def per_date_ic(df, beta, feats):
    p = (df[feats].fillna(0.5).to_numpy() - 0.5) @ beta
    return (
        pd.DataFrame({"d": df.date.values, "p": p, "y": df.y.values})
        .groupby("d")
        .apply(lambda g: g.p.corr(g.y, method="spearman"))
    )


def main():
    warnings.simplefilter("ignore")
    for name, path in PANELS.items():
        feats = [c for c in pq.read_schema(path).names if c.startswith("r_")]
        df = pd.read_parquet(
            path, columns=["date", "is_month_end", "fwd_ret_63d"] + feats
        )
        df = (
            df[df.is_month_end & (df.date < "2026-03-01")]
            .dropna(subset=["fwd_ret_63d"])
            .copy()
        )
        df["y"] = df.groupby("date").fwd_ret_63d.rank(pct=True) - 0.5
        x, y = df[feats].fillna(0.5).to_numpy() - 0.5, df.y.to_numpy()
        fit = lambda m: np.linalg.lstsq(x[m], y[m], rcond=None)[0]  # noqa: E731
        ins = per_date_ic(df, fit(np.ones(len(df), bool)), feats)
        years = df.date.dt.year.to_numpy()
        oos = pd.concat(
            [
                per_date_ic(df[years == yr], fit(years != yr), feats)
                for yr in np.unique(years)
            ]
        )
        print(
            f"{name}: fit and scored on the same years IC {ins.mean():.3f}; each year left out "
            f"{oos.mean():.3f}; optimism {ins.mean() - oos.mean():+.3f}; SD of the left-out years' IC "
            f"{oos.groupby(oos.index.year).mean().std():.3f}"
        )


if __name__ == "__main__":
    main()
