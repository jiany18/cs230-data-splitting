"""Prints bias, mean |gap| and model picking per split method for five models on the nine yearly tests.

  .venv/bin/python scripts/seq_nine_tables.py
Also draws results/figures/fig_capacity_bias.{png,pdf}, each method's bias against the model.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, "scripts")
import nine_analysis as na  # noqa: E402

MODELS = [
    ("logreg", "Linear"),
    ("mlp", "MLP"),
    ("lstm3", "LSTM"),
    ("cnn3", "CNN"),
    ("transformer3", "Transformer"),
]
SHOW = [
    "random_rows",
    "by_stock",
    "random_months",
    "by_half_year",
    "purged_kfold",
    "rolling_gap",
    "cutoff_gap",
    "multi_period_gap",
]
STYLE = {
    "random_rows": ("#C44E52", "s", "-"),
    "by_stock": ("#C44E52", "D", "--"),
    "random_months": ("#C44E52", "o", ":"),
    "by_half_year": ("#DD8452", "^", "-"),
    "purged_kfold": ("#DD8452", "v", "--"),
    "rolling_gap": ("#4C72B0", "<", "--"),
    "cutoff_gap": ("#4C72B0", ">", "-"),
    "multi_period_gap": ("#55A868", "o", "-"),
}


def load():
    ests, acts = {}, {}
    for m, label in MODELS:
        e, a = na.load((m,))
        e, a = e[e.news == "k8"], a.xs("k8", level="news")
        n = e.groupby("window").method.nunique()
        ests[label] = e[e.window.isin(n[n == len(na.ORDER)].index)]
        acts[label] = a.droplevel("base")
    return ests, pd.DataFrame(acts)


def picking(ests):
    """Per year and method: estimate of each model (mean over draws) vs its real IC."""
    rows = []
    allm = pd.concat([e.assign(model=label) for label, e in ests.items()])
    for (method, w), g in allm.groupby(["method", "window"]):
        g = g.groupby("model")[["ic", "actual"]].mean()
        if len(g) < len(MODELS):
            continue
        best = g.ic.idxmax()
        rows.append(
            dict(
                method=method,
                window=w,
                rho=spearmanr(g.ic, g.actual).statistic,
                regret=g.actual.max() - g.actual[best],
                picked=best,
            )
        )
    p = pd.DataFrame(rows)
    t = p.groupby("method").agg(
        mean_rho=("rho", "mean"),
        mean_regret=("regret", "mean"),
        years=("window", "nunique"),
        picks=("picked", lambda s: ", ".join(s)),
    )
    return t.rename(index=na.NAMES).sort_values("mean_regret")


def figure(bias):
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    x = np.arange(len(bias.columns))
    for m in SHOW:
        color, marker, ls = STYLE[m]
        ax.plot(
            x,
            bias.loc[m].to_numpy(),
            color=color,
            marker=marker,
            ls=ls,
            ms=4,
            lw=1.2,
            label=na.NAMES[m],
        )
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(bias.columns)
    ax.set_ylabel("bias of the estimate (mean gap)")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            f"results/figures/fig_capacity_bias.{ext}", dpi=170, bbox_inches="tight"
        )


def main():
    ests, act = load()
    print(
        "Complete years:",
        {label: len(e.window.unique()) for label, e in ests.items()},
        "\n",
    )
    bias = pd.DataFrame(
        {label: e.groupby("method").gap.mean() for label, e in ests.items()}
    ).reindex(na.ORDER)
    absg = pd.DataFrame(
        {
            label: e.groupby(["method", "seed"])
            .gap.apply(lambda g: g.abs().mean())
            .groupby("method")
            .mean()
            for label, e in ests.items()
        }
    ).reindex(na.ORDER)
    print("## Bias (mean gap) per method and model\n")
    print(bias.rename(index=na.NAMES).to_markdown(floatfmt=".3f"), "\n")
    print("## Mean |gap| per method and model (one split)\n")
    print(absg.rename(index=na.NAMES).to_markdown(floatfmt=".3f"), "\n")
    print("## Real IC of the deployed model per year\n")
    print(act.to_markdown(floatfmt=".3f"))
    print("\nMean over years:", act.mean().round(3).to_dict(), "\n")
    print("## Picking among the five models each year\n")
    print(picking(ests).to_markdown(floatfmt=".3f"), "\n")
    figure(bias.loc[SHOW])


if __name__ == "__main__":
    main()
