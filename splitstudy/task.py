"""What the models predict: beat SPY (0/1, the default) or the raw forward return.

run_study sets CLASSIFY = False for --target return. Neural models train on standardized returns.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

CLASSIFY = True
LOSS = "mse"  # Or "l1" or "huber" (delta = 1 training SD).
MULTICLASS = None  # Or "fixed" (13 return ranges) or "decile" (10 within-day tenths).
# Return ranges for MULTICLASS = "fixed": [-100%, -70%), [-70%, -40%), ..., [+100%, inf).
EDGES = np.array(
    [-1.0, -0.7, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.7, 1.0, np.inf]
)


def n_out():
    """Model outputs: 1, or the number of classes."""
    return {None: 1, "fixed": len(EDGES) - 1, "decile": 10}[MULTICLASS]
HUBER_DELTA = 1.0  # In training standard deviations.


def target(df, y):
    """Training targets for column y: 0/1 labels, raw returns, or class indices."""
    if MULTICLASS == "fixed":
        return np.digitize(df[y].to_numpy(), EDGES[1:-1]).astype(np.int64)
    if MULTICLASS == "decile":
        g = df[y].groupby(df.date.to_numpy())
        tenth = 10 * (g.rank(method="first") - 1) / g.transform("count")
        return np.minimum(tenth.to_numpy().astype(np.int64), 9)
    return df[y].to_numpy(np.float32).copy()


def scale(t):
    """(standardized targets, mean, sd). Labels pass through unchanged."""
    if CLASSIFY or MULTICLASS:
        return t, 0.0, 1.0
    mu, sd = float(t.mean()), float(t.std()) or 1.0
    return (t - mu) / sd, mu, sd


def loss_fn():
    if CLASSIFY:
        return nn.BCEWithLogitsLoss()
    if MULTICLASS:
        return nn.CrossEntropyLoss()
    if LOSS == "l1":  # Median regression.
        return nn.L1Loss()
    return nn.HuberLoss(delta=HUBER_DELTA) if LOSS == "huber" else nn.MSELoss()


def dev_score(y, p):
    """Higher is better: AUC for labels, Spearman rank correlation for returns."""
    if CLASSIFY:
        return roc_auc_score(y, p)
    return pd.Series(np.asarray(p)).corr(pd.Series(np.asarray(y)), method="spearman")


def from_probs(probs) -> np.ndarray:
    """One prediction per row: the median of the predicted distribution (fixed) or the expected tenth (decile)."""
    probs = np.asarray(probs, dtype=np.float64)
    if MULTICLASS == "decile":
        return probs @ ((np.arange(10) + 0.5) / 10)
    cdf = np.cumsum(probs, 1)
    k = np.minimum((cdf < 0.5).sum(1), len(EDGES) - 2)
    rows = np.arange(len(k))
    below = np.where(k > 0, cdf[rows, np.maximum(k - 1, 0)], 0.0)
    frac = np.clip((0.5 - below) / np.maximum(probs[rows, k], 1e-12), 0, 1)
    hi = np.minimum(EDGES[k + 1], 2.0)  # The open top range counts as +100% to +200%.
    return EDGES[k] + frac * (hi - EDGES[k])


def output(logits: torch.Tensor, mu=0.0, sd=1.0) -> np.ndarray:
    if MULTICLASS:
        return from_probs(torch.softmax(logits, 1).numpy())
    return (torch.sigmoid(logits) if CLASSIFY else logits * sd + mu).numpy()
