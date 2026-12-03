"""Shared loading and style for the figures on the nine yearly tests (36 cases).

Uses scripts/nine_analysis.py load(): one row per (method, case, split seed) with estimate, actual IC and gap.
Each method is scored as run once, so random methods' per-draw errors are averaged over 5 draws.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, "scripts")
import nine_analysis as na  # noqa: E402

KEYS = ["window", "news", "base"]
OUT = "results/compare"
# Methods ordered by mean abs gap, ascending.
ORDER = ["multi_period_gap", "random_rows", "by_stock", "random_months", "rolling_no_gap",
         "rolling_gap", "cutoff_no_gap", "purged_kfold", "cutoff_gap", "expanding", "by_half_year"]
NAMES = na.NAMES
COLOR = na.GROUP
RANDOM = na.RANDOM_METHODS
YEARS = list(range(2018, 2027))
YEAR_CMAP = plt.get_cmap("viridis", len(YEARS))

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white"})


def load():
    est, actual = na.load(("logreg", "mlp"))
    est = est[est.method.isin(ORDER)].copy()
    return est, actual


def one_draw_abs(est):
    """Per (method, case): mean over draws of |gap| (expected miss of one run)."""
    return est.assign(a=est.gap.abs()).groupby(["method"] + KEYS).a.mean()


def floors(actual):
    """Per case |actual - mean actual of the other years| and |actual - all years' mean|."""
    loo, allm = {}, {}
    for (w, n, b), v in actual.items():
        same = actual[(actual.index.get_level_values("news") == n)
                      & (actual.index.get_level_values("base") == b)]
        loo[(w, n, b)] = v - same.drop((w, n, b)).mean()
        allm[(w, n, b)] = v - same.mean()
    idx = pd.MultiIndex.from_tuples(list(loo), names=KEYS)
    return pd.Series(list(loo.values()), idx), pd.Series(list(allm.values()), idx)


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
