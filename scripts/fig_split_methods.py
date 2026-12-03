"""Report figure: which months each split method tests on, before one final test.

One row per method, with every test fold drawn in the same row. Training months are light, test months dark, the final test red.
Run: .venv/bin/python scripts/fig_split_methods.py [--final 2025-03-01]
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from splitstudy import data  # noqa: E402
from splitstudy.splits import METHODS_EXTRA, METHODS_V2  # noqa: E402

ORDER = [
    ("random_rows", "Random rows"),
    ("random_months", "Random months"),
    ("by_stock", "By stock"),
    ("by_half_year", "By half-year"),
    ("purged_kfold", "Purged k-fold"),
    ("cutoff_gap", "Cutoff, gap"),
    ("expanding", "Expanding"),
    ("rolling_gap", "Rolling, gap"),
    ("multi_period_gap", "Multi-period, gap"),
]
COL = {
    "train": "#C9D6EA",
    "dev": "#F2C9A5",
    "test": "#2F5F98",
    "final": "#C44E52",
    "unused": "#F4F4F4",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="2025-03-01")
    ap.add_argument("--out", default="results/figures/fig_split_methods")
    args = ap.parse_args()
    start = pd.Timestamp(args.final)
    panel = data.load_panel(extra=["fwd_ret_63d"])
    pool = data.pool_and_final(data.rows_for(panel, "63d", daily=False), "63d", start)[
        0
    ].reset_index(drop=True)
    months = pd.period_range(
        pool.date.min(), (start + pd.DateOffset(months=11)).to_period("M"), freq="M"
    )
    m = pool.date.dt.to_period("M")
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    for i, (name, label) in enumerate(ORDER):
        fn, kw = {**METHODS_V2, **METHODS_EXTRA}[name]
        folds = fn(pool, "63d", start, **kw)
        folds = [folds] if isinstance(folds, tuple) else list(folds)
        share = {
            p: sum(pd.Series(np.asarray(f[k], float)).groupby(m).mean() for f in folds)
            .reindex(months)
            .fillna(0)
            .clip(0, 1)
            for k, p in enumerate(("train", "dev", "test"))
        }
        y = len(ORDER) - i
        for j, mo in enumerate(months):
            if mo >= start.to_period("M"):
                ax.add_patch(
                    plt.Rectangle((j, y - 0.38), 1, 0.76, color=COL["final"], lw=0)
                )
                continue
            bottom = y - 0.38
            for part in (
                "test",
                "dev",
                "train",
            ):  # Test at the bottom so thin test shares stay visible.
                h = 0.76 * min(share[part][mo], 1 - (bottom - (y - 0.38)) / 0.76)
                if h > 0:
                    ax.add_patch(
                        plt.Rectangle((j, bottom), 1, h, color=COL[part], lw=0)
                    )
                    bottom += h
            if y + 0.38 - bottom > 1e-9:
                ax.add_patch(
                    plt.Rectangle(
                        (j, bottom), 1, y + 0.38 - bottom, color=COL["unused"], lw=0
                    )
                )
        ax.text(
            -1.5,
            y,
            label,
            ha="right",
            va="center",
            fontsize=7.5,
            weight="bold" if name == "multi_period_gap" else "normal",
        )
    years = [j for j, mo in enumerate(months) if mo.month == 1]
    ax.set_xticks([j for j in years], [str(months[j].year) for j in years], fontsize=7)
    ax.set_xlim(0, len(months))
    ax.set_ylim(0.4, len(ORDER) + 0.6)
    ax.set_yticks([])
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    handles = [
        Patch(color=COL[k], label=v)
        for k, v in [
            ("train", "train"),
            ("dev", "dev"),
            ("test", "test (the estimate)"),
            ("unused", "gap / purge (unused)"),
            ("final", "final test (the real future)"),
        ]
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.42, -0.1),
        ncol=5,
        frameon=False,
        fontsize=6.5,
        handlelength=1.2,
        columnspacing=1.0,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
