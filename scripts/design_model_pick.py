"""Checks whether each split method picks the best of the five models (linear, MLP, LSTM, CNN, Transformer).

Reports the actual IC lost by following the pick, versus the best model and versus a random model.
Run: .venv/bin/python scripts/design_model_pick.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design_common as c  # noqa: E402
from design_common import na, plt  # noqa: E402
import seq_nine_tables as snt  # noqa: E402

LABELS = [label for _, label in snt.MODELS]


def picks(ests, one_draw):
    allm = pd.concat([e.assign(model=label) for label, e in ests.items()])
    if one_draw:
        allm = allm[allm.seed == 0]
    rows = []
    for (method, w), g in allm.groupby(["method", "window"]):
        g = g.groupby("model")[["ic", "actual"]].mean()
        if len(g) < len(LABELS):
            continue
        pick, best = g.ic.idxmax(), g.actual.idxmax()
        rows.append(
            dict(
                method=method,
                window=w,
                picked=pick,
                best=best,
                correct=pick == best,
                tau=kendalltau(g.ic, g.actual).statistic,
                rho=spearmanr(g.ic, g.actual).statistic,
                pick_actual=g.actual[pick],
                best_actual=g.actual.max(),
                random_actual=g.actual.mean(),
                regret_best=g.actual.max() - g.actual[pick],
                regret_random=g.actual.mean() - g.actual[pick],
            )
        )
    return pd.DataFrame(rows)


def summarize(p):
    t = p.groupby("method").agg(
        years=("window", "nunique"),
        frac_correct=("correct", "mean"),
        mean_tau=("tau", "mean"),
        mean_rho=("rho", "mean"),
        pick_actual=("pick_actual", "mean"),
        regret_best=("regret_best", "mean"),
        regret_random=("regret_random", "mean"),
        picks=("picked", lambda s: ", ".join(s)),
    )
    return t.reindex([m for m in na.ORDER if m in t.index])


def figure(p, t):
    meths = list(t.index)
    years = sorted(p.window.unique())
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    ax = axes[0]
    best = p.drop_duplicates("window").set_index("window").best
    grid = [("Actual best", best)] + [
        (na.NAMES[m], p[p.method == m].set_index("window").picked) for m in meths
    ]
    for i, (name, s) in enumerate(grid):
        for j, y in enumerate(years):
            mdl = s.get(y)
            if mdl is None:
                continue
            ok = i == 0 or mdl == best[y]
            ax.add_patch(
                plt.Rectangle(
                    (j, i),
                    1,
                    1,
                    facecolor=c.MODEL_COLOR[mdl],
                    alpha=1.0 if ok else 0.35,
                    edgecolor="white",
                    lw=1.2,
                )
            )
            ax.text(
                j + 0.5,
                i + 0.5,
                mdl[0] if mdl != "LSTM" else "R",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if ok else "#333333",
                fontweight="bold" if ok else "normal",
            )
    ax.set_xlim(0, len(years))
    ax.set_ylim(len(grid), 0)
    ax.set_xticks(np.arange(len(years)) + 0.5)
    ax.set_xticklabels([str(y)[2:] for y in years])
    ax.set_yticks(np.arange(len(grid)) + 0.5)
    ax.set_yticklabels([g[0] for g in grid], fontsize=7)
    ax.axhline(1, color="k", lw=1)
    ax.set_xlabel("test year ('18-'26)")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c.MODEL_COLOR[m]) for m in LABELS]
    ax.legend(
        handles,
        [f"{m} ({'R' if m == 'LSTM' else m[0]})" for m in LABELS],
        ncol=5,
        fontsize=6,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.13),
        handlelength=1,
        columnspacing=0.8,
    )
    ax.set_title(
        "model each method ranks first (solid = truly best that year)", fontsize=7.5
    )

    ax = axes[1]
    y = np.arange(len(meths))
    ax.barh(y, t.pick_actual, color=[c.COLOR[m] for m in meths], height=0.65)
    oracle, rand = (
        p.groupby("window").best_actual.first().mean(),
        p.groupby("window").random_actual.first().mean(),
    )
    ax.axvline(oracle, color="k", lw=1, ls="--")
    ax.axvline(rand, color="#7f7f7f", lw=1, ls=":")
    ax.text(
        oracle,
        len(meths) - 0.35,
        f" best in hindsight {oracle:.3f}",
        fontsize=6.2,
        va="bottom",
        ha="right",
    )
    ax.text(
        rand,
        -0.75,
        f"random model {rand:.3f} ",
        fontsize=6.2,
        va="top",
        ha="right",
        color="#555555",
    )
    for yi, m in zip(y, meths):
        r = t.loc[m]
        ax.text(
            0.001,
            yi,
            f"{r.frac_correct * 9:.0f}/9  tau {r.mean_tau:+.2f}",
            va="center",
            fontsize=6.2,
            color="white",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([na.NAMES[m] for m in meths], fontsize=7)
    ax.set_ylim(len(meths) - 0.4, -0.9)
    ax.set_xlabel("actual IC of the picked model (mean of 9 tests)")
    ax.set_title("IC delivered by following each method's pick", fontsize=7.5)
    c.style(ax)
    c.save(fig, "fig_model_pick")


def main():
    ests, act = snt.load()
    print("Complete years:", {k: e.window.nunique() for k, e in ests.items()})
    print("Mean actual IC:", act.mean().round(3).to_dict())
    print(
        "\n## Check vs the main study (seq_nine_tables.picking: linear/MLP estimates averaged over 5 draws)\n"
    )
    print(
        snt.picking(ests)[["mean_rho", "mean_regret", "years"]].to_markdown(
            floatfmt=".3f"
        )
    )
    out = {}
    for name, one in (("one_draw", True), ("as_results", False)):
        p = picks(ests, one)
        t = summarize(p)
        p.to_csv(f"{c.OUT}/model_pick_{name}_per_year.csv", index=False)
        t.to_csv(f"{c.OUT}/model_pick_{name}.csv")
        print(f"\n## {name}\n")
        print(t.rename(index=na.NAMES).to_markdown(floatfmt=".3f"))
        out[name] = (p, t)
    best = out["one_draw"][0].drop_duplicates("window").set_index("window")
    print("\nBest model per year:", best.best.to_dict())
    print(
        f"Oracle mean {best.best_actual.mean():.4f}; random-model mean {best.random_actual.mean():.4f}"
    )
    figure(*out["one_draw"])


if __name__ == "__main__":
    os.makedirs(c.OUT, exist_ok=True)
    main()
