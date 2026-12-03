"""Plots the deployed model's real IC per yearly test against estimates from three split methods.
Averages the 4 cases per year, and the 5 draws of random rows.
Usage: .venv/bin/python scripts/fig_nine_years.py -> results/figures/fig_nine_years.{png,pdf}
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, "scripts")
import nine_analysis as na  # noqa: E402

SHOW = [
    ("random_rows", "Random rows", "#C44E52", "s"),
    ("cutoff_gap", "Cutoff, gap", "#4C72B0", "^"),
    ("multi_period_gap", "Multi-period, gap", "#55A868", "o"),
]


def main():
    est, _ = na.load()
    c = na.per_case(est)
    by_year = c.groupby(["method", "window"])[["est", "actual"]].mean().reset_index()
    act = by_year[by_year.method == "cutoff_gap"].set_index("window").actual
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(
        act.index,
        act.to_numpy(),
        color="k",
        lw=2,
        marker="o",
        ms=4,
        label="real IC (final test)",
    )
    for m, name, color, marker in SHOW:
        s = by_year[by_year.method == m].set_index("window").est
        ax.plot(
            s.index,
            s.to_numpy(),
            color=color,
            lw=1,
            marker=marker,
            ms=4,
            ls="--",
            label=f"estimate: {name}",
        )
    ax.axhline(0, color="#7f7f7f", lw=0.5)
    ax.set_xticks(act.index)
    ax.set_xticklabels([f"{y}" for y in act.index], fontsize=8)
    ax.set_xlabel("final test year (March to February)")
    ax.set_ylabel("IC")
    # Above the axes, so it never covers the 2020 and 2025 dips.
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            f"results/figures/fig_nine_years.{ext}", dpi=170, bbox_inches="tight"
        )
    print(
        by_year.pivot(index="window", columns="method", values="est")[
            [m for m, *_ in SHOW]
        ]
        .assign(actual=act)
        .round(3)
    )


if __name__ == "__main__":
    main()
