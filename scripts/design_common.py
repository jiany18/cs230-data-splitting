"""Shared style and helpers for the scripts/design_*.py figures.
Method names and colors come from scripts/nine_analysis.py.
Figures and tables go to the directory OUT.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nine_analysis as na  # noqa: E402,F401

OUT = "results/design"
LEAKY = {"random_rows", "random_months", "by_stock"}
COLOR = dict(na.GROUP)
MODEL_COLOR = {
    "Linear": "#4C72B0",
    "MLP": "#55A868",
    "LSTM": "#8172B3",
    "CNN": "#DD8452",
    "Transformer": "#C44E52",
}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8})


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            f"{OUT}/{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def year_ci(values_by_year, stat=np.mean, n=10000, seed=0):
    """95% interval of stat over test years resampled with replacement (dict or Series by year)."""
    v = np.asarray(
        list(values_by_year.values())
        if isinstance(values_by_year, dict)
        else values_by_year
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n, len(v)))
    return np.percentile([stat(v[i]) for i in idx], [2.5, 97.5])
