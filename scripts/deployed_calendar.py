"""Daily IC by calendar group (weekday, month in quarter, month end, month of year) with bootstrap intervals and joint Wald tests.
  .venv/bin/python scripts/deployed_calendar.py
Writes fig_calendar.*, calendar_groups.csv and calendar_tests.csv to the directory c.OUT.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "scripts")
import deployed_common as c  # noqa: E402

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
MONTHS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]


def calendar(dates):
    d = pd.Series(pd.DatetimeIndex(dates))
    ym = d.dt.to_period("M")
    from_end = d.groupby(ym).rank(
        ascending=False, method="first"
    )  # 1 = last day of month.
    return pd.DataFrame(
        {
            "weekday": d.dt.day_of_week.map(dict(enumerate(WEEKDAYS))),
            "month_in_quarter": ((d.dt.month - 1) % 3 + 1).map(
                {1: "1st", 2: "2nd", 3: "3rd"}
            ),
            "month_end": np.where(from_end <= 5, "last 5", "other"),
            "month": d.dt.month.map(lambda m: MONTHS[m - 1]),
        }
    )


ORDER = {
    "weekday": WEEKDAYS,
    "month_in_quarter": ["1st", "2nd", "3rd"],
    "month_end": ["last 5", "other"],
    "month": MONTHS,
}
TITLE = {
    "weekday": "weekday",
    "month_in_quarter": "month within the quarter",
    "month_end": "trading days left in the month",
    "month": "month of year",
}


def test_series(ic, reps=4000, seed=0):
    """Group means, bootstrap CIs and joint tests for one time-ordered daily IC series."""
    ic = ic.sort_index()
    x = ic.to_numpy()
    cal = calendar(ic.index)
    idx = c.block_indices(len(x), np.random.default_rng(seed), reps=reps)
    xb = x[idx]
    groups, tests = [], []
    for g, levels in ORDER.items():
        lab = cal[g].to_numpy()
        means = np.array([x[lab == lv].mean() for lv in levels])
        boot = np.stack(
            [np.nanmean(np.where(lab[idx] == lv, xb, np.nan), axis=1) for lv in levels],
            axis=1,
        )
        for j, lv in enumerate(levels):
            rest = x[lab != lv].mean()
            brest = np.nanmean(np.where(lab[idx] != lv, xb, np.nan), axis=1)
            diff_b = boot[:, j] - brest
            groups.append(
                dict(
                    grouping=g,
                    level=lv,
                    n=int((lab == lv).sum()),
                    mean=means[j],
                    lo=np.percentile(boot[:, j], 2.5),
                    hi=np.percentile(boot[:, j], 97.5),
                    diff_vs_rest=means[j] - rest,
                    diff_lo=np.percentile(diff_b, 2.5),
                    diff_hi=np.percentile(diff_b, 97.5),
                )
            )
        dev = (means - x.mean())[:-1]
        bdev = (boot - xb.mean(1, keepdims=True))[:, :-1]
        cov = np.cov(bdev, rowvar=False).reshape(len(dev), len(dev))
        w = float(dev @ np.linalg.solve(cov, dev))
        tests.append(
            dict(
                grouping=g,
                wald=w,
                df=len(dev),
                p=stats.chi2.sf(w, len(dev)),
                spread=means.max() - means.min(),
            )
        )
    return pd.DataFrame(groups), pd.DataFrame(tests)


def main():
    nine = c.nine_per_date()
    dt = c.daily_test_per_date()
    series = {}
    mlp_nine = nine[nine.combo.str.endswith("mlp")].pivot_table(
        index="date", columns="combo", values="ic"
    )
    series["MLP, month-end rows"] = mlp_nine.mean(axis=1)
    for v, name in [
        ("daily", "MLP, daily rows"),
        ("dailycal", "MLP, daily rows + calendar"),
    ]:
        s = dt[(dt.variant == v) & dt.combo.str.endswith("mlp")]
        series[name] = s.pivot_table(index="date", columns="combo", values="ic").mean(
            axis=1
        )
    for k, name, *_ in c.COMBOS:
        series[f"deployed {name}"] = nine[nine.combo == k].set_index("date").ic
    series["deployed, mean of 4 combos"] = nine.pivot_table(
        index="date", columns="combo", values="ic"
    ).mean(axis=1)
    allg, allt = [], []
    for name, s in series.items():
        g, t = test_series(s)
        allg.append(g.assign(series=name))
        allt.append(t.assign(series=name))
    g, t = pd.concat(allg), pd.concat(allt)
    g.round(4).to_csv(c.OUT / "calendar_groups.csv", index=False)
    t.round(4).to_csv(c.OUT / "calendar_tests.csv", index=False)

    show = [
        ("MLP, month-end rows", "#C44E52", "o"),
        ("MLP, daily rows", "#4C72B0", "s"),
        ("MLP, daily rows + calendar", "#55A868", "^"),
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=(7.4, 5.2), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    panels = [
        ("weekday", axes[0, 0]),
        ("month_in_quarter", axes[0, 1]),
        ("month", axes[1, 0]),
        ("month_end", axes[1, 1]),
    ]
    for grp, ax in panels:
        levels = ORDER[grp]
        off = np.linspace(-0.22, 0.22, len(show))
        ptxt = []
        for j, (name, color, mk) in enumerate(show):
            s = (
                g[(g.series == name) & (g.grouping == grp)]
                .set_index("level")
                .loc[levels]
            )
            x = np.arange(len(levels)) + off[j]
            ax.errorbar(
                x,
                s.diff_vs_rest,
                yerr=[s.diff_vs_rest - s.diff_lo, s.diff_hi - s.diff_vs_rest],
                fmt=mk,
                ms=3,
                color=color,
                lw=0.8,
                capsize=1.5,
                label=name,
            )
            p = t[(t.series == name) & (t.grouping == grp)].p.iloc[0]
            ptxt.append(f"{p:.2f}")
        ax.axhline(0, color="#7f7f7f", lw=0.5)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([lv[0] for lv in levels] if grp == "month" else levels, fontsize=7)
        ax.set_title(f"{TITLE[grp]} (joint p = {' / '.join(ptxt)})", fontsize=7.5)
        c.style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("IC minus other days' IC, 95% CI", fontsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, lab, fontsize=7, frameon=False, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 1.0))
    c.save(fig, "fig_calendar")

    pd.set_option("display.width", 220)
    print(t.pivot(index="series", columns="grouping", values="p").round(3))
    print(t.pivot(index="series", columns="grouping", values="spread").round(3))
    print(g[g.series == "deployed, mean of 4 combos"].round(3).to_string(index=False))
    print(g[g.grouping == "month_end"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
