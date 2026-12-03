"""AUC two ways, pooled over all rows and per date, plus per-date IC and MAE for return predictions.
IC is the per-date Spearman correlation of predicted and realized return, MAE is in return units.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auc_pooled(df, p, y):
    return roc_auc_score(df[y], p)


def per_date_aucs(df, p, y) -> pd.Series:
    d = df[["date", y]].assign(p=p)
    aucs = {
        date: roc_auc_score(g[y], g.p)
        for date, g in d.groupby("date")
        if g[y].nunique() == 2
    }
    return pd.Series(aucs, name="auc", dtype=float)


def per_date_ics(df, p, r) -> pd.Series:
    d = df[["date", r]].assign(p=p)
    ics = {date: g.p.corr(g[r], method="spearman") for date, g in d.groupby("date")}
    return pd.Series(ics, name="ic", dtype=float)


def per_date_ics_beyond(df, p, r, styles) -> pd.Series:
    """Per-date IC of the prediction ranks after removing their least-squares fit on the style ranks."""
    d = df[["date", r] + styles].assign(p=p)
    out = {}
    for date, g in d.groupby("date"):
        X = np.column_stack([np.ones(len(g)), g[styles].fillna(0.5).to_numpy()])
        v = g.p.rank(pct=True).to_numpy()
        beta, *_ = np.linalg.lstsq(X, v, rcond=None)
        out[date] = pd.Series(v - X @ beta).corr(g[r].reset_index(drop=True), method="spearman")
    return pd.Series(out, name="ic_beyond", dtype=float)


def per_date_maes(df, p, r) -> pd.Series:
    err = (df[r].to_numpy() - p).__abs__()
    return pd.Series(err, index=df.date.to_numpy()).groupby(level=0).mean().rename("mae")
