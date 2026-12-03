"""Plot the deployed models' daily IC over the nine final tests (2018-2026), with market episodes shaded.

Also writes the share of days with IC > 0 and the per-year ICIR (mean / SD of daily IC).
Output: fig_ic_timeline.{png,pdf} and ic_timeline_stats.csv in the output directory set by deployed_common.py.
"""

import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import deployed_common as c  # noqa: E402


def main():
    d = c.nine_per_date()
    all_dates = np.sort(d.date.unique())
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for name, a, b in c.EPISODES:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        # Formation dates whose label (next 63 trading days) overlaps the episode.
        i = np.searchsorted(all_dates, np.datetime64(a))
        lo = all_dates[max(i - 63, 0)]
        ax.axvspan(lo, a, color="#bbbbbb", alpha=0.25, lw=0)
        ax.axvspan(a, b, color="#888888", alpha=0.35, lw=0)
        ax.text(a, 0.29, name, fontsize=7, ha="left", va="top")
    for k, name, color, ls in c.COMBOS:
        s = d[d.combo == k].sort_values("date").set_index("date").ic
        ax.plot(
            s.index,
            s.rolling(63, min_periods=40, center=True).mean(),
            color=color,
            ls=ls,
            lw=1.1,
            label=name,
        )
        yr = (
            d[d.combo == k]
            .groupby("window")
            .agg(ic=("ic", "mean"), a=("date", "min"), b=("date", "max"))
        )
        for _, r in yr.iterrows():
            ax.hlines(r.ic, r.a, r.b, color=color, ls=ls, lw=0.7, alpha=0.6)
    ax.axhline(0, color="#7f7f7f", lw=0.5)
    ax.set_ylim(-0.42, 0.3)
    ax.set_ylabel("IC (centered 63-day mean)")
    ax.set_xlabel("formation date (start of the 63-day return)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(
        fontsize=7,
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    c.style(ax)
    c.save(fig, "fig_ic_timeline")

    g = d.groupby(["combo", "window"]).ic
    t = pd.DataFrame(
        {
            "mean_ic": g.mean(),
            "sd_ic": g.std(),
            "icir": g.mean() / g.std(),
            "share_pos": g.apply(lambda s: (s > 0).mean()),
            "n_days": g.size(),
        }
    )
    allyrs = d.groupby("combo").ic
    tot = pd.DataFrame(
        {
            "mean_ic": allyrs.mean(),
            "sd_ic": allyrs.std(),
            "icir": allyrs.mean() / allyrs.std(),
            "share_pos": allyrs.apply(lambda s: (s > 0).mean()),
            "n_days": allyrs.size(),
        }
    ).assign(window="all")
    t = pd.concat([t.reset_index(), tot.reset_index()]).round(4)
    t.to_csv(c.OUT / "ic_timeline_stats.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.pivot(index="window", columns="combo", values="icir").round(2))
    print(t.pivot(index="window", columns="combo", values="share_pos").round(2))
    print(t.pivot(index="window", columns="combo", values="sd_ic").round(3))
    m = d.pivot_table(index="date", columns="combo", values="ic").mean(axis=1)
    print(
        "lag-1 autocorrelation of the 4-combo mean daily IC:",
        round(m.autocorr(1), 3),
        "lag 21:",
        round(m.autocorr(21), 3),
        "lag 63:",
        round(m.autocorr(63), 3),
    )
    for name, a, b in c.EPISODES:
        sub = d[(d.date >= a) & (d.date <= b)].groupby("combo").ic.mean().round(3)
        print(name, dict(sub))


if __name__ == "__main__":
    main()
