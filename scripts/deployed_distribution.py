"""Plots the distribution of the deployed models' daily ICs and each year's mean with a 95% interval.

The interval uses a circular block bootstrap with 63-day blocks to account for overlapping labels.
Run: .venv/bin/python scripts/deployed_distribution.py
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import deployed_common as c  # noqa: E402


def main():
    d = c.nine_per_date()
    rows = []
    for k, *_ in c.COMBOS:
        for y in c.YEARS + ["all"]:
            s = d[d.combo == k] if y == "all" else d[(d.combo == k) & (d.window == y)]
            s = s.sort_values("date").ic.to_numpy()
            m, lo, hi = c.block_ci(s, seed=y if y != "all" else 99)
            se = c.newey_west_se(s)
            naive = s.std(ddof=1) / np.sqrt(len(s))
            rows.append(
                dict(
                    combo=k,
                    window=y,
                    n=len(s),
                    mean=m,
                    boot_lo=lo,
                    boot_hi=hi,
                    nw_lo=m - 1.96 * se,
                    nw_hi=m + 1.96 * se,
                    nw_t=m / se,
                    naive_se=naive,
                    nw_se=se,
                )
            )
    t = pd.DataFrame(rows).round(4)
    t.to_csv(c.OUT / "ic_year_ci.csv", index=False)

    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1.5]}
    )
    bins = np.linspace(-0.6, 0.6, 49)
    for k, name, color, ls in c.COMBOS:
        a1.hist(
            d[d.combo == k].ic,
            bins=bins,
            histtype="step",
            color=color,
            ls=ls,
            lw=1,
            label=name,
        )
    a1.axvline(0, color="#7f7f7f", lw=0.5)
    a1.set_xlabel("daily IC")
    a1.set_ylabel("trading days (2018-2026)")
    a1.legend(fontsize=6, frameon=False, loc="upper left")
    c.style(a1)
    off = np.linspace(-0.27, 0.27, 4)
    for j, (k, name, color, ls) in enumerate(c.COMBOS):
        s = t[t.combo == k]  # Nine years, then all days pooled.
        x = np.arange(len(s)) + off[j]
        a2.errorbar(
            x,
            s["mean"],
            yerr=[s["mean"] - s.boot_lo, s.boot_hi - s["mean"]],
            fmt="o",
            ms=3,
            color=color,
            mfc="white" if ls == "--" else color,
            lw=0.8,
            capsize=1.5,
            label=name,
        )
    a2.axhline(0, color="#7f7f7f", lw=0.5)
    a2.axvline(len(c.YEARS) - 0.5, color="#cccccc", lw=0.5)
    a2.set_xticks(range(len(c.YEARS) + 1))
    a2.set_xticklabels([str(y)[2:] for y in c.YEARS] + ["all"], fontsize=7)
    a2.set_xlabel("final test year (20xx), and all days pooled")
    a2.set_ylabel("mean daily IC, 95% block-bootstrap CI")
    c.style(a2)
    c.save(fig, "fig_ic_distribution")

    pd.set_option("display.width", 200)
    print(t.to_string(index=False))
    pooled = d.ic
    print(
        "pooled daily IC: mean %.4f sd %.4f skew %.2f p5 %.3f p95 %.3f share>0 %.3f"
        % (
            pooled.mean(),
            pooled.std(),
            pooled.skew(),
            pooled.quantile(0.05),
            pooled.quantile(0.95),
            (pooled > 0).mean(),
        )
    )
    yr = t[t.window != "all"]
    print(
        "years whose 95% bootstrap CI excludes 0:",
        dict(
            yr.assign(ex=(yr.boot_lo > 0) | (yr.boot_hi < 0)).groupby("combo").ex.sum()
        ),
    )
    print(
        "NW se / naive se (all years):",
        dict(t[t.window == "all"].set_index("combo").eval("nw_se / naive_se").round(1)),
    )


if __name__ == "__main__":
    main()
