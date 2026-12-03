"""Fig 4: forest plot of each method's mean |gap| and bias (one run) with 95% intervals.
Intervals resample whole test years (20,000 resamples), plus floors that guess the actual IC by past means.
  .venv/bin/python scripts/compare_forest.py
"""

import numpy as np
import pandas as pd

import compare_common as c

plt = c.plt
N_BOOT = 20000


def boot(per_case, rng_idx):
    """per_case: Series indexed by KEYS. Returns point estimate and 95% interval."""
    by_year = per_case.groupby(level="window").mean().loc[c.YEARS].to_numpy()
    vals = by_year[rng_idx].mean(axis=1)
    return per_case.mean(), *np.percentile(vals, [2.5, 97.5])


def main():
    est, actual = c.load()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(c.YEARS), size=(N_BOOT, len(c.YEARS)))
    absg = c.one_draw_abs(est)
    gap = est.groupby(["method"] + c.KEYS).gap.mean()
    rows = []
    for m in c.ORDER:
        a = boot(absg.loc[m], idx)
        b = boot(gap.loc[m], idx)
        rows.append(dict(method=m, abs=a[0], abs_lo=a[1], abs_hi=a[2], bias=b[0], bias_lo=b[1],
                         bias_hi=b[2]))
    loo, allm = c.floors(actual)
    for name, f in (("floor_other_years", loo), ("floor_long_run", allm)):
        a = boot(f.abs(), idx)
        rows.append(dict(method=name, abs=a[0], abs_lo=a[1], abs_hi=a[2], bias=np.nan,
                         bias_lo=np.nan, bias_hi=np.nan))
    t = pd.DataFrame(rows).set_index("method")
    t.to_csv(f"{c.OUT}/fig4_forest.csv")
    print(t.round(3))

    label = dict(c.NAMES, floor_other_years="Floor: other years' mean",
                 floor_long_run="Floor: long-run mean")
    color = dict(c.COLOR, floor_other_years="k", floor_long_run="#7f7f7f")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 3.6), sharey=True,
                                 gridspec_kw=dict(width_ratios=[1, 1]))
    y = np.arange(len(t))[::-1]
    for yi, (m, r) in zip(y, t.iterrows()):
        a1.errorbar(r["abs"], yi, xerr=[[r["abs"] - r.abs_lo], [r.abs_hi - r["abs"]]], fmt="o",
                    color=color[m], ms=4, capsize=2, lw=1, mfc="white" if m.startswith("floor") else color[m])
        a1.text(r.abs_hi + 0.003, yi, f"{r['abs']:.3f}", va="center", fontsize=6)
        if not np.isnan(r.bias):
            a2.errorbar(r.bias, yi, xerr=[[r.bias - r.bias_lo], [r.bias_hi - r.bias]], fmt="o",
                        color=color[m], ms=4, capsize=2, lw=1)
            a2.text(r.bias_hi + 0.003, yi, f"{r.bias:+.3f}".replace("-", "\u2212"), va="center",
                    fontsize=6)
    a1.axvline(t.loc["floor_other_years", "abs"], color="k", ls="--", lw=0.6)
    a2.axvline(0, color="k", lw=0.6)
    a1.set_yticks(y)
    a1.set_yticklabels([label[m] for m in t.index])
    for lab, m in zip(a1.get_yticklabels(), t.index):
        lab.set_color(color[m])
    a1.set_xlabel("mean |gap| of one run")
    a2.set_xlabel("bias (mean gap; > 0 optimistic)")
    a1.set_xlim(0.02, 0.135)
    a2.set_xlim(-0.08, 0.10)
    for ax in (a1, a2):
        c.clean(ax)
    fig.suptitle("95% intervals resample the nine test years (4 cases per year kept together)",
                 fontsize=7.5)
    fig.tight_layout()
    c.save(fig, "fig4_forest")


if __name__ == "__main__":
    main()
