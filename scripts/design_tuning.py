"""Reports the actual IC delivered by tuning the MLP with each split method.

Per method and year, picks the setting with the best estimate and compares it with the best and a random setting.
Run: .venv/bin/python scripts/design_tuning.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design_common as c  # noqa: E402
from design_common import na, plt  # noqa: E402
import tune_analysis as ta  # noqa: E402


def main():
    act, e = ta.load()
    a = act.unstack("setting")
    assert a.shape == (9, 8), a.shape
    rows = []
    for (m, w), g in e.groupby(["method", "window"]):
        pick = g.iloc[int(np.argmax(g.ic.to_numpy()))]
        rows.append(
            dict(
                method=m,
                window=w,
                picked=pick.setting,
                pick_actual=pick.actual,
                best=a.loc[w].max(),
                random=a.loc[w].mean(),
                rho=spearmanr(g.ic, g.actual).statistic,
            )
        )
    p = pd.DataFrame(rows)
    p["vs_random"] = p.pick_actual - p.random
    p.to_csv(f"{c.OUT}/tuning_per_year.csv", index=False)
    t = p.groupby("method").agg(
        pick_actual=("pick_actual", "mean"),
        regret=("best", "mean"),
        vs_random=("vs_random", "mean"),
        rho=("rho", "mean"),
        beats_random_years=("vs_random", lambda s: int((s > 0).sum())),
        distinct_picks=("picked", "nunique"),
    )
    t["regret"] = t.regret - t.pick_actual
    cis = {
        m: c.year_ci(p[p.method == m].sort_values("window").vs_random.to_numpy())
        for m in t.index
    }
    t["vs_random_lo"] = [cis[m][0] for m in t.index]
    t["vs_random_hi"] = [cis[m][1] for m in t.index]
    t = t.sort_values("pick_actual", ascending=False)
    t.to_csv(f"{c.OUT}/tuning_summary.csv")
    print(t.rename(index=na.NAMES).to_markdown(floatfmt=".3f"))
    oracle, rand = a.max(axis=1).mean(), a.mean(axis=1).mean()
    print(
        f"\nbest in hindsight {oracle:.3f}; random setting {rand:.3f}; "
        f"mean best-worst spread {(a.max(axis=1) - a.min(axis=1)).mean():.3f}"
    )
    print("Always-one-setting means:", a.mean().round(3).to_dict())

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    y = np.arange(len(t))
    for yi, m in zip(y, t.index):
        r = t.loc[m]
        # Interval: random setting's mean + the year-resampled 95% interval of (pick - random).
        ax.plot([rand + r.vs_random_lo, rand + r.vs_random_hi], [yi, yi], color=c.COLOR[m], lw=1.4, zorder=2)
        ax.plot([r.pick_actual], [yi], marker="o", ms=5.5, color=c.COLOR[m], zorder=3)
        ax.text(0.0665, yi, f"{int(r.beats_random_years)}/9", va="center", fontsize=6.3, color="#555555")
    ax.axvline(oracle, color="k", ls="--", lw=1)
    ax.axvline(rand, color="#7f7f7f", ls=":", lw=1)
    ax.text(oracle, -0.8, f"best setting\n(hindsight) {oracle:.3f}", fontsize=6.2, ha="center", va="bottom")
    ax.text(rand, -0.8, f"random\nsetting {rand:.3f}", fontsize=6.2, ha="center", va="bottom", color="#555555")
    ax.text(0.0665, -0.8, "beats\nrandom", fontsize=6.0, ha="left", va="bottom", color="#555555")
    ax.set_yticks(y)
    ax.set_yticklabels([na.NAMES[m] for m in t.index], fontsize=7)
    ax.set_ylim(len(t) - 0.5, -1.4)
    ax.set_xlim(0.018, 0.072)
    ax.set_xlabel("actual IC of the MLP setting each method picks\n"
                  "(mean of 9 tests; bar: 95% interval from resampling years)")
    c.style(ax)
    c.save(fig, "fig_tuning_picks")


if __name__ == "__main__":
    os.makedirs(c.OUT, exist_ok=True)
    main()
