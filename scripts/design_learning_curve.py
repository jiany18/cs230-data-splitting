"""Plots learning curves: training and real IC against years of training data, from results/runs_lc.
Linear and MLP (5 seeds) on price inputs, means over the 2022-2026 tests that have every history length.
  .venv/bin/python scripts/design_learning_curve.py
"""

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design_common as c  # noqa: E402
from design_common import plt  # noqa: E402

FILE = re.compile(r"w(\d{4})_63d_lc_(\d+y|ally)_(logreg|mlp)\.jsonl$")


def load():
    rows = []
    for p in glob.glob("results/runs_lc/*.jsonl"):
        m = FILE.search(os.path.basename(p))
        if not m:
            continue
        lines = [json.loads(x) for x in open(p)]
        r = [x for x in lines if x["method"] == "actual"][-1]
        rows.append(
            dict(
                window=int(m.group(1)),
                history=m.group(2),
                base=m.group(3),
                train=r["ic_train"],
                real=r["ic_per_date"],
                n_train=r["n_train"],
            )
        )
    return pd.DataFrame(rows)


def main():
    d = load()
    lc = d[d.history != "ally"].assign(years=lambda x: x.history.str[:-1].astype(int))
    full = lc[lc.window.between(2022, 2026)]
    t = full.groupby(["base", "years"])[["train", "real"]].mean().unstack("years")
    print("Mean over 2022-2026 tests:\n", t.round(3).to_markdown())
    print("\nTests per history length:", lc.groupby("years").window.nunique().to_dict())
    sd = full.groupby(["base", "years"]).real.std().unstack()
    print("SD of real IC across the 5 tests:\n", sd.round(3).to_markdown())
    t.to_csv(f"{c.OUT}/learning_curve.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (base, title, color) in zip(
        axes, (("logreg", "Linear regression", "#4C72B0"), ("mlp", "MLP", "#55A868"))
    ):
        for w, g in full[full.base == base].groupby("window"):
            g = g.sort_values("years")
            ax.plot(g.years, g.real, color=color, alpha=0.25, lw=0.8)
            ax.text(
                8.15,
                g.real.iloc[-1],
                f"'{str(w)[2:]}",
                fontsize=5.8,
                color=color,
                alpha=0.7,
                va="center",
            )
        m = t.loc[base]
        yrs = np.array(sorted(full.years.unique()))
        ax.plot(
            yrs,
            m["train"].reindex(yrs),
            color="#7f7f7f",
            ls="--",
            marker="s",
            ms=3.5,
            lw=1.2,
            label="training IC",
        )
        ax.plot(
            yrs,
            m["real"].reindex(yrs),
            color=color,
            marker="o",
            ms=4,
            lw=1.8,
            label="real IC (mean)",
        )
        ax.plot([], [], color=color, alpha=0.25, lw=0.8, label="real IC, single tests")
        ax.axhline(0, color="#7f7f7f", lw=0.5)
        ax.set_xticks(yrs)
        ax.set_xlabel("years of training data")
        ax.set_title(title, fontsize=7.5)
        ax.legend(fontsize=6.3, frameon=False, loc="upper right")
        c.style(ax)
    axes[0].set_ylabel("IC (2022-2026 tests)")
    c.save(fig, "fig_learning_curve")


if __name__ == "__main__":
    os.makedirs(c.OUT, exist_ok=True)
    main()
