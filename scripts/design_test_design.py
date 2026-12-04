"""Plots mean |gap| and bias of each split design against its total distinct test months.
  .venv/bin/python scripts/design_test_design.py
Reads results/runs_nine and results/purged_variants, writes test_design.csv and fig_test_design.
"""

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import design_common as c  # noqa: E402
from design_common import na, plt  # noqa: E402
from purged_variants_analysis import averaged, metrics  # noqa: E402
from splitstudy.splits import purged_kfold_quarters  # noqa: E402

KEYS = ["window", "news", "base"]
MPS = re.compile(r"w(\d{4})_63d_nine_return_(none|k8)_(logreg|mlp)_mpsens\.jsonl$")
MP_SETTINGS = {  # method: (months, folds)
    "multi_period_12m_2": (12, 2),
    "multi_period_24m_2": (24, 2),
    "multi_period_gap": (24, 4),
    "multi_period_24m_8": (24, 8),
    "multi_period_36m_6": (36, 6),
    "multi_period_48m_8": (48, 8),
}


def mpsens(actual):
    rows = []
    for p in glob.glob("results/runs_nine/*_mpsens.jsonl"):
        m = MPS.search(os.path.basename(p))
        if not m:
            continue
        w, news, base = m.groups()
        for line in open(p):
            r = json.loads(line)
            rows.append(
                dict(
                    window=int(w),
                    news=news,
                    base=base,
                    seed=0,
                    method=r["method"],
                    ic=r["ic_per_date"],
                )
            )
    d = pd.DataFrame(rows).drop_duplicates(KEYS + ["method"], keep="last")
    d["gap"] = d.ic - d.set_index(KEYS).index.map(actual)
    return d


def quarter_coverage(variant, n_avg):
    """Mean distinct test months and contiguous blocks of an n-draw group, over the 9 pools."""
    k, recent, seeds, _ = {
        "standard": (2, None, range(20), 2),
        "k8": (8, None, range(5), 8),
        "recent": (4, 4, range(5), 4),
    }[variant]
    months, blocks = [], []
    for w in range(2018, 2027):
        d = pd.read_parquet(
            f"results/purged_variants/w{w}_63d_pkv_none_logreg_per_date.parquet"
        )
        quarters = np.sort(
            d[d.method == "purged_kfold_every"].date.dt.to_period("Q").unique()
        )
        seeds = list(seeds)[: len(seeds) // n_avg * n_avg]
        for g in range(len(seeds) // n_avg):
            idx = set()
            for s in seeds[g * n_avg : (g + 1) * n_avg]:
                idx |= set(purged_kfold_quarters(quarters, k, s, recent).tolist())
            idx = np.sort(list(idx))
            months.append(3 * len(idx))
            blocks.append(1 + int((np.diff(idx) > 1).sum()))
    return np.mean(months), np.mean(blocks)


def main():
    est, actual = na.load(("logreg", "mlp"))
    rows = []

    def add(label, gaps, months, folds, kind, distinct_blocks=None):
        m = metrics(gaps)
        rows.append(
            dict(
                design=label,
                months=months,
                folds=folds,
                kind=kind,
                mean_abs_gap=m["mean_abs_gap"],
                bias=m["bias"],
                sd=m["sd"],
                cases=m["cases"],
                draws=m["draws"],
                contiguous_blocks=distinct_blocks,
            )
        )

    for meth, months, folds, kind, blocks in [
        ("cutoff_gap", 6, 1, "time", 1),
        ("cutoff_no_gap", 6, 1, "time", 1),
        ("expanding", 6, 2, "time", 1),
        ("rolling_gap", 6, 2, "time", 1),
        ("by_half_year", 6, 1, "blocked", 1),
        ("random_months", 6, 1, "leaky", np.nan),
        ("random_rows", 6, 1, "leaky", np.nan),
        ("by_stock", 6, 1, "leaky", np.nan),
    ]:
        add(
            na.NAMES[meth],
            est[est.method == meth][KEYS + ["seed", "gap"]],
            months,
            folds,
            kind,
            blocks,
        )
    rm = est[est.method == "random_months"]
    add(
        "Random months, 5-draw average",
        averaged(rm[KEYS + ["seed", "gap"]], 5),
        6,
        1,
        "leaky",
    )
    mp = mpsens(actual)
    for meth, (months, folds) in MP_SETTINGS.items():
        g = (
            est[est.method == meth]
            if meth == "multi_period_gap"
            else mp[mp.method == meth]
        )
        add(
            f"Multi-period {months}m/{folds}",
            g[KEYS + ["seed", "gap"]],
            months,
            folds,
            "multi",
            1,
        )
    comp = pd.read_csv("results/purged_variants/composed_draws.csv")
    for var, n, label, folds in [
        ("standard", 1, "Purged 2q", 2),
        ("standard", 5, "Purged 2q x5", 10),
        ("standard", 10, "Purged 2q x10", 20),
        ("standard", 20, "Purged 2q x20", 40),
        ("k8", 1, "Purged 8q", 8),
        ("k8", 5, "Purged 8q x5", 40),
        ("recent", 1, "Purged recent 4q", 4),
    ]:
        g = comp[comp.variant == var][KEYS + ["seed", "gap"]]
        g = g if n == 1 else averaged(g, n)
        months, blocks = quarter_coverage(var, n)
        add(label, g, months, folds, "purged", blocks)
    t = pd.DataFrame(rows)
    os.makedirs(c.OUT, exist_ok=True)
    t.to_csv(f"{c.OUT}/test_design.csv", index=False)
    print(t.to_markdown(index=False, floatfmt=".3f"))
    figure(t)


KIND = {  # color, marker, filled, legend
    "time": (
        "#4C72B0",
        "s",
        True,
        "time-ordered, one span (cutoff, expanding, rolling)",
    ),
    "multi": ("#55A868", "o", True, "multi-period (consecutive blocks)"),
    "purged": ("#DD8452", "D", True, "purged k-fold (random quarters)"),
    "blocked": ("#DD8452", "^", True, "by half-year"),
    "leaky": ("#C44E52", "X", False, "leaky (random months)"),
}


def figure(t):
    t = t[~t.design.isin(["Random rows", "By stock"])].copy()  # Keep the leaky marker to random months.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    # Spread the 6-month points sideways (multiplicative, log axis) so they stay readable.
    jit = {"Cutoff, gap": 0.80, "Cutoff, no gap": 0.89, "Expanding": 1.0, "Rolling, gap": 1.12,
           "By half-year": 1.25, "Purged 2q": 1.40, "Multi-period 24m/2": 0.94, "Multi-period 24m/8": 1.06,
           "Purged 8q": 1.14}
    for ax, col, ylab in ((axes[0], "mean_abs_gap", "mean |gap| (estimated - actual IC)"),
                          (axes[1], "bias", "bias (mean gap)")):
        for kind, (color, marker, filled, lab) in KIND.items():
            s = t[t.kind == kind]
            if col == "bias":
                s = s[~s.design.str.endswith("5-draw average")]  # Same bias as one draw.
            x = s.months * s.design.map(jit).fillna(1.0)
            ax.scatter(x, s[col], marker=marker, s=30 if filled else 40, label=lab,
                       facecolors=color if filled else "none", edgecolors=color, linewidths=1.2, zorder=3)
            for xi, yi, f, d in zip(x, s[col], s.folds, s.design):
                txt = "5 draws avg" if d.endswith("5-draw average") else str(f)
                ax.annotate(txt, (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=6.3, color=color)
        mp = t[t.kind == "multi"].sort_values("months").groupby("months")[col].mean()
        ax.plot(mp.index, mp.values, color="#55A868", lw=0.8, alpha=0.6, zorder=2)
        if col == "mean_abs_gap":
            for y, name in ((0.055, "floor: other years' mean 0.055"), (0.049, "floor: long-run mean 0.049")):
                ax.axhline(y, color="#7f7f7f", lw=0.8, ls="--" if y == 0.055 else ":")
                ax.text(8.6, y + 0.0004, name, fontsize=6.2, color="#555555", ha="left", va="bottom")
            ax.set_ylim(0.045, 0.084)
        else:
            ax.axhline(0, color="k", lw=0.5)
        ax.set_xscale("log")
        ax.set_xticks([6, 12, 24, 48, 72])
        ax.set_xticklabels(["6", "12", "24", "48", "72"])
        ax.minorticks_off()
        ax.set_xlim(4.3, 85)
        ax.set_xlabel("total distinct test months (log scale)")
        ax.set_ylabel(ylab)
        c.style(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.text(0.5, -0.11, "label = number of test folds (separately fitted test blocks); "
             "6-month points are spread sideways for readability", ha="center", fontsize=6.3, color="#555555")
    c.save(fig, "fig_test_design")


def report_figure(t):
    """Report version at its printed size (half the text width): mean |error| against test months.

    Only multi-period and purged k-fold carry block-count labels; each label has its own offset so none overlap.
    """
    t = t[~t.design.isin(["Random rows", "By stock"])].copy()
    fig, ax = plt.subplots(figsize=(2.67, 1.62))
    jit = {"Cutoff, gap": 0.80, "Cutoff, no gap": 0.89, "Expanding": 1.0, "Rolling, gap": 1.12,
           "By half-year": 1.25, "Purged 2q": 1.40, "Multi-period 24m/2": 0.94, "Multi-period 24m/8": 1.06,
           "Purged 8q": 1.14}
    short = {"time": "cutoff/expanding/rolling", "multi": "multi-period", "purged": "purged k-fold",
             "blocked": "by half-year", "leaky": "random months (leaky)"}
    offset = {"Multi-period 12m/2": (2, 2), "Multi-period 24m/2": (-6, 1), "Multi-period 24m/4": (0, -7.5),
              "Multi-period 24m/8": (3, 0.5), "Multi-period 36m/6": (2, 2.5), "Multi-period 48m/8": (3, -1),
              "Purged 2q": (3, -1), "Purged recent 4q": (-8, -0.5), "Purged 8q": (5, -1), "Purged 2q x5": (3, 0),
              "Purged 2q x10": (-2, 3), "Purged 2q x20": (-4, 3), "Purged 8q x5": (-10, -1.5)}
    for kind, (color, marker, filled, _) in KIND.items():
        s = t[(t.kind == kind) & ~t.design.str.endswith("5-draw average")]
        x = s.months * s.design.map(jit).fillna(1.0)
        ax.scatter(x, s.mean_abs_gap, marker=marker, s=13 if filled else 17, label=short[kind],
                   facecolors=color if filled else "none", edgecolors=color, linewidths=0.8, zorder=3)
        for xi, yi, f, name in zip(x, s.mean_abs_gap, s.folds, s.design):
            if name in offset:
                ax.annotate(str(f), (xi, yi), xytext=offset[name], textcoords="offset points", fontsize=6.5,
                            color=color, va="bottom" if offset[name][1] >= 0 else "top")
    mp = t[(t.kind == "multi")].sort_values("months").groupby("months").mean_abs_gap.mean()
    ax.plot(mp.index, mp.values, color="#55A868", lw=0.7, alpha=0.6, zorder=2)
    ax.axhline(0.055, color="#7f7f7f", lw=0.6, ls="--")
    ax.text(4.5, 0.0546, "constant guess", fontsize=6.5, color="#555555", ha="left", va="top")
    ax.set_ylim(0.047, 0.084)
    ax.set_xscale("log")
    ax.set_xticks([6, 12, 24, 48, 72])
    ax.set_xticklabels(["6", "12", "24", "48", "72"], fontsize=7)
    ax.minorticks_off()
    ax.set_xlim(4.3, 88)
    ax.tick_params(axis="both", labelsize=7, length=2, pad=1.5)
    ax.set_xlabel("test months in the estimate (log scale)", fontsize=7, labelpad=1.5)
    ax.set_ylabel("mean |error|", fontsize=7, labelpad=1.5)
    ax.legend(fontsize=6.3, frameon=False, loc="upper right", bbox_to_anchor=(1.03, 1.0), handletextpad=0.2, borderaxespad=0.1,
              labelspacing=0.25, markerscale=0.9)
    c.style(ax)
    fig.tight_layout(pad=0.2)
    c.save(fig, "fig_test_months")


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        report_figure(pd.read_csv(f"{c.OUT}/test_design.csv"))
    else:
        main()
