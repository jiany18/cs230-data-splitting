"""Plots IC on training rows, held-out rows from the same period (train-dev) and the real future, per year and model.
Variance = train - train-dev. Data mismatch = train-dev - real. Reads results/nine/error_decomposition.csv.
Usage: .venv/bin/python scripts/design_mismatch.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design_common as c  # noqa: E402
from design_common import plt  # noqa: E402

SERIES = [
    ("train", "training rows", "#9a9a9a", "s"),
    ("train_dev", "held-out rows, same period (train-dev)", "#4C72B0", "o"),
    ("real", "actual (final test)", "k", "D"),
]


def main():
    d = pd.read_csv("results/nine/error_decomposition.csv").sort_values(
        ["base", "window"]
    )
    m = d.groupby("base")[["train", "train_dev", "real", "variance", "mismatch"]].agg(
        ["mean", "std"]
    )
    print(m.round(3).to_markdown())
    corr = d.groupby("base").apply(lambda g: np.corrcoef(g.train_dev, g.real)[0, 1])
    print("\nCorrelation train-dev vs real across years:", corr.round(2).to_dict())
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (base, title) in zip(
        axes, (("logreg", "Linear regression"), ("mlp", "MLP"))
    ):
        g = d[d.base == base]
        ax.fill_between(
            g.window,
            g.train_dev,
            g.real,
            color="#C44E52",
            alpha=0.15,
            lw=0,
            label="data mismatch (train-dev \u2212 actual)",
        )
        for col, lab, color, marker in SERIES:
            ax.plot(
                g.window, g[col], color=color, marker=marker, ms=3.5, lw=1.1, label=lab
            )
        mm = m.loc[base]
        ax.set_title(
            f"{title}: means {mm[('train', 'mean')]:.3f} / {mm[('train_dev', 'mean')]:.3f} / "
            f"{mm[('real', 'mean')]:.3f}",
            fontsize=7.5,
        )
        ax.axhline(0, color="#7f7f7f", lw=0.5)
        ax.set_xticks(g.window)
        ax.set_xticklabels([f"'{str(w)[2:]}" for w in g.window])
        ax.set_xlabel("test year")
        c.style(ax)
    axes[0].set_ylabel("IC")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        lab,
        loc="lower center",
        ncol=4,
        fontsize=6.5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.06),
    )
    c.save(fig, "fig_data_mismatch")


if __name__ == "__main__":
    os.makedirs(c.OUT, exist_ok=True)
    main()
