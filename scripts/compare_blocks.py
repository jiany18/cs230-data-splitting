"""Figure 7: tests whether the spread of multi-period's four half-year blocks is a valid interval for the actual IC.
Compares its coverage and width with cutoff and random-rows intervals over 36 cases.
Run: .venv/bin/python scripts/compare_blocks.py
"""

import glob
import os
import re

import numpy as np
import pandas as pd

import compare_common as c

plt = c.plt
PER_DATE = re.compile(r"w(\d{4})_63d_nine_return_(none|k8)_(logreg|mlp)_per_date\.parquet$")
T3 = 3.182


def per_date():
    out = []
    for p in sorted(glob.glob("results/runs_nine/*_per_date.parquet")):
        m = PER_DATE.search(os.path.basename(p))
        if not m:
            continue  # skip _splitN and _mpsens files
        d = pd.read_parquet(p)
        d = d[d.method.isin(["multi_period_gap", "cutoff_gap", "actual"])]
        out.append(d.assign(window=int(m.group(1)), news=m.group(2), base=m.group(3)))
    return pd.concat(out)


def intervals(est, actual):
    pdf = per_date()
    rows = []
    for (w, n, b), g in pdf.groupby(c.KEYS):
        mp = g[g.method == "multi_period_gap"].sort_values("date")
        # Block edges follow splitstudy.splits._test_blocks: 6-month blocks ending at the pool's last date.
        # A start on a month end gives 25 test dates and one block of 7.
        start = mp.date.max() - pd.DateOffset(months=24) + pd.DateOffset(days=1)
        edges = [start + pd.DateOffset(months=6 * k) for k in range(5)]
        blk = np.searchsorted(np.array(edges[1:-1], dtype="datetime64[ns]"), mp.date.to_numpy(),
                              side="right")
        assert mp.date.min() >= edges[0] and len(mp) in (24, 25), (w, n, b, len(mp))
        sizes = np.bincount(blk, minlength=4)
        assert sizes.min() >= 6, sizes
        blocks = mp.groupby(blk).ic.mean().to_numpy()
        n_dates = len(mp)
        cg = g[g.method == "cutoff_gap"].ic.to_numpy()
        assert len(cg) in (6, 7), len(cg)
        a_pd = g[g.method == "actual"].ic.mean()
        a = actual.loc[(w, n, b)]
        assert abs(a_pd - a) < 1e-4, (a_pd, a)
        e_mp = est[(est.method == "multi_period_gap") & (est.window == w) & (est.news == n)
                   & (est.base == b)].ic.iloc[0]
        # The reported estimate is the mean over all test dates.
        assert abs(mp.ic.mean() - e_mp) < 1e-4
        rr = est[(est.method == "random_rows") & (est.window == w) & (est.news == n)
                 & (est.base == b)].ic.to_numpy()
        assert len(rr) == 5
        m, sd = blocks.mean(), blocks.std(ddof=1)
        se = sd / 2
        rows.append(dict(window=w, news=n, base=b, actual=a, mp=m, mp_sd=sd, mp_reported=e_mp,
                         n_dates=n_dates, block_sizes="-".join(map(str, sizes)),
                         **{f"b{i+1}": v for i, v in enumerate(blocks)},
                         mp_se_lo=m - 2 * se, mp_se_hi=m + 2 * se,
                         mp_mm_lo=blocks.min(), mp_mm_hi=blocks.max(),
                         mp_t_lo=m - T3 * se, mp_t_hi=m + T3 * se,
                         mp_pred_lo=m - 2 * sd * np.sqrt(0.75), mp_pred_hi=m + 2 * sd * np.sqrt(0.75),
                         cg=cg.mean(), cg_lo=cg.mean() - 2 * cg.std(ddof=1) / np.sqrt(len(cg)),
                         cg_hi=cg.mean() + 2 * cg.std(ddof=1) / np.sqrt(len(cg)),
                         rr=rr.mean(), rr_se_lo=rr.mean() - 2 * rr.std(ddof=1) / np.sqrt(5),
                         rr_se_hi=rr.mean() + 2 * rr.std(ddof=1) / np.sqrt(5),
                         rr_mm_lo=rr.min(), rr_mm_hi=rr.max()))
    return pd.DataFrame(rows)


KINDS = [("mp_se", "Multi-period: mean \u00b1 2 SE of 4 blocks", "#55A868"),
         ("mp_mm", "Multi-period: min\u2013max of 4 blocks", "#55A868"),
         ("mp_t", "Multi-period: t(3) 95% (\u00b1 3.18 SE)", "#55A868"),
         ("mp_pred", "Multi-period: predictive (\u00b1 2 SD \u221a0.75)", "#55A868"),
         ("cg", "Cutoff, gap: \u00b1 2 SE of 6 months", "#4C72B0"),
         ("rr_se", "Random rows: \u00b1 2 SE of 5 draws", "#C44E52"),
         ("rr_mm", "Random rows: min\u2013max of 5 draws", "#C44E52")]


def summarize(t):
    rows = []
    for k, name, _ in KINDS:
        lo, hi = t[f"{k}_lo"], t[f"{k}_hi"]
        inside = (t.actual >= lo) & (t.actual <= hi)
        rows.append(dict(interval=name, key=k, coverage=inside.mean(), covered=int(inside.sum()),
                         mean_width=(hi - lo).mean(), median_width=(hi - lo).median(),
                         actual_above=int((t.actual > hi).sum()),
                         actual_below=int((t.actual < lo).sum()),
                         years_all_4_covered=int(inside.groupby(t.window).all().sum())))
    return pd.DataFrame(rows).set_index("key")


def main():
    est, actual = c.load()
    t = intervals(est, actual)
    t.to_csv(f"{c.OUT}/fig7_block_intervals.csv", index=False)
    s = summarize(t)
    s.to_csv(f"{c.OUT}/fig7_coverage_summary.csv")
    print(s.round(3).to_string())
    for k in ("mp_se", "mp_mm", "cg", "rr_se"):
        inside = (t.actual >= t[f"{k}_lo"]) & (t.actual <= t[f"{k}_hi"])
        print(k, "covered per year:", inside.groupby(t.window).sum().to_dict())
    print("cases with 25 test dates:", int((t.n_dates == 25).sum()), t[t.n_dates == 25][c.KEYS + ["block_sizes"]].values.tolist())
    print("max |mean of blocks - reported estimate|:", (t.mp - t.mp_reported).abs().max().round(5))
    print("block SD across cases: mean", t.mp_sd.mean().round(4), "median", t.mp_sd.median().round(4))
    print("RMS of (actual - mp):", np.sqrt(((t.actual - t.mp) ** 2).mean()).round(4),
          " mean SE:", (t.mp_sd / 2).mean().round(4), " mean block SD:", t.mp_sd.mean().round(4))
    z = (t.actual - t.mp) / (t.mp_sd / 2)
    print("z = (actual - mp)/SE: median |z|", z.abs().median().round(2), " share |z|<2", (z.abs() < 2).mean().round(3))

    t = t.sort_values(["window", "base", "news"]).reset_index(drop=True)
    y = np.arange(len(t))[::-1] + np.repeat(np.arange(9)[::-1] * 0.8, 4)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 6.0), sharey=True)
    specs = [("Multi-period, gap (4 blocks)", "mp", [("mp_mm", 0.35, 3), ("mp_se", 1, 1.6)], "#55A868"),
             ("Cutoff, gap (6 months)", "cg", [("cg", 1, 1.6)], "#4C72B0"),
             ("Random rows (5 draws)", "rr", [("rr_mm", 0.35, 3), ("rr_se", 1, 1.6)], "#C44E52")]
    for ax, (title, point, kinds, col) in zip(axes, specs):
        for k, alpha, lw in kinds:
            lo, hi = t[f"{k}_lo"], t[f"{k}_hi"]
            inside = (t.actual >= lo) & (t.actual <= hi)
            ax.hlines(y, lo, hi, color=col, alpha=alpha, lw=lw)
        ax.scatter(t[point], y, color=col, s=8, zorder=3)
        k0 = kinds[-1][0]
        inside = (t.actual >= t[f"{k0}_lo"]) & (t.actual <= t[f"{k0}_hi"])
        ax.scatter(t.actual[inside], y[inside], marker="x", color="k", s=14, lw=0.9, zorder=4)
        ax.scatter(t.actual[~inside], y[~inside], marker="x", color="#d62728", s=18, lw=1.2, zorder=4)
        cov = s.loc[k0, "covered"]
        sub = f"\u00b12 SE covers {cov}/36"
        if len(kinds) > 1:
            sub += f"; min\u2013max {s.loc[kinds[0][0], 'covered']}/36"
        ax.set_title(f"{title}\n{sub}", fontsize=7, color=col)
        ax.axvline(0, color="#d9d9d9", lw=0.5, zorder=0)
        ax.set_xlim(-0.33, 0.27)
        ax.set_xlabel("IC")
        c.clean(ax)
    ticks = [y[4 * i: 4 * i + 4].mean() for i in range(9)]
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels([str(w) for w in t.window.unique()])
    axes[0].tick_params(axis="y", length=0)
    fig.text(0.5, -0.01, "dot: estimate; dark bar: \u00b12 SE; light bar: min\u2013max; "
             "\u00d7: actual IC (red if outside \u00b12 SE). Within a year, top to bottom: linear (8-K, price), MLP (8-K, price)",
             ha="center", fontsize=6.5)
    fig.tight_layout()
    c.save(fig, "fig7_block_intervals_cases")

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    marker = {"mp_se": "o", "mp_mm": "s", "mp_t": "D", "mp_pred": "^", "cg": "o", "rr_se": "o", "rr_mm": "s"}
    off = {"mp_se": (5, -9), "mp_mm": (5, 3), "mp_t": (-40, 7), "mp_pred": (4, -12), "cg": (5, -3),
           "rr_se": (5, 2), "rr_mm": (5, 2)}
    short = {"mp_se": "MP \u00b12 SE", "mp_mm": "MP min\u2013max", "mp_t": "MP t(3) 95%",
             "mp_pred": "MP predictive", "cg": "Cutoff \u00b12 SE", "rr_se": "Random rows \u00b12 SE",
             "rr_mm": "Random rows min\u2013max"}
    for k, name, col in KINDS:
        r = s.loc[k]
        ax.scatter(r.mean_width, r.coverage, color=col, marker=marker[k], s=30, zorder=3)
        ax.annotate(f"{short[k]} ({r.covered}/36)", (r.mean_width, r.coverage), xytext=off[k],
                    textcoords="offset points", fontsize=6.5)
    ax.axhline(0.95, color="k", ls="--", lw=0.7)
    ax.text(0.005, 0.955, "nominal 95%", fontsize=6.5, va="bottom")
    ax.set_xlim(0, 0.32)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("mean interval width (IC)")
    ax.set_ylabel("coverage of the actual IC (36 cases)")
    c.clean(ax)
    fig.tight_layout()
    c.save(fig, "fig7_block_coverage_summary")


if __name__ == "__main__":
    main()
