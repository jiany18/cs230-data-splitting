"""Bias of each split method against label length and model capacity, with 95% intervals from resampling the nine test years.
Uses the same data and scoring as robust_tables.py and seq_nine_tables.py, and adds the MLP-minus-linear bias per method.
Run: .venv/bin/python scripts/design_leak_ci.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design_common as c  # noqa: E402
from design_common import na, plt  # noqa: E402
import robust_tables as rt  # noqa: E402
import seq_nine_tables as snt  # noqa: E402

SHOW = [
    "random_rows",
    "by_stock",
    "random_months",
    "by_half_year",
    "purged_kfold",
    "cutoff_gap",
    "rolling_gap",
    "multi_period_gap",
]
LS = {
    "random_rows": "-",
    "by_stock": "--",
    "random_months": ":",
    "by_half_year": "-",
    "purged_kfold": "--",
    "cutoff_gap": "-",
    "rolling_gap": "--",
    "multi_period_gap": "-",
}


def bias_ci(e, n=5000, seed=0):
    """Bias (mean gap over rows) and its 95% interval from resampling test years."""
    by_year = e.groupby("window").gap.agg(["sum", "count"])
    s, k = by_year["sum"].to_numpy(), by_year["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (n, len(s)))
    boots = s[idx].sum(1) / k[idx].sum(1)
    return e.gap.mean(), *np.percentile(boots, [2.5, 97.5])


def horizon_table():
    est_m, act_m = na.load(("logreg", "mlp"))
    studies = {63: (est_m, act_m)}
    for study, days in (("h21", 21), ("h126", 126)):
        est_s, act_s, _ = rt.load(study)
        studies[days] = (est_s, act_s)
    rows = []
    for days, (e, a) in studies.items():
        cases = rt.complete(e)
        cases = cases[cases.isin(a.index)]
        r = rt.restrict(e, cases)
        check = rt.one_bias(e, a)
        for m in na.ORDER:
            b, lo, hi = bias_ci(r[r.method == m])
            assert abs(b - check[na.NAMES[m]]) < 1e-12
            rows.append(
                dict(axis=f"{days}d", method=m, bias=b, lo=lo, hi=hi, cases=len(cases))
            )
    return pd.DataFrame(rows)


def capacity_table():
    ests, _ = snt.load()
    rows = []
    for label, e in ests.items():
        for m in na.ORDER:
            b, lo, hi = bias_ci(e[e.method == m])
            rows.append(
                dict(
                    axis=label, method=m, bias=b, lo=lo, hi=hi, cases=e.window.nunique()
                )
            )
    # MLP minus linear, paired by year (mean over draws per year first).
    diff = []
    for m in na.ORDER:
        g = {
            lab: ests[lab][ests[lab].method == m].groupby("window").gap.mean()
            for lab in ("Linear", "MLP")
        }
        d = (g["MLP"] - g["Linear"]).dropna()
        lo, hi = c.year_ci(d.to_numpy())
        diff.append(
            dict(
                method=m,
                mlp_minus_linear=d.mean(),
                lo=lo,
                hi=hi,
                years_higher=int((d > 0).sum()),
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(diff)


def panel(ax, t, order, xlabels, xlab):
    x0 = np.arange(len(order))
    for k, m in enumerate(SHOW):
        s = t[t.method == m].set_index("axis").reindex(order)
        x = x0 + (k - (len(SHOW) - 1) / 2) * 0.035
        ax.errorbar(
            x,
            s.bias,
            yerr=[s.bias - s.lo, s.hi - s.bias],
            color=c.COLOR[m],
            ls=LS[m],
            marker="o",
            ms=3,
            lw=1.3 if m == "multi_period_gap" else 1,
            elinewidth=0.7,
            capsize=0,
            label=na.NAMES[m],
        )
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x0)
    ax.set_xticklabels(xlabels)
    ax.set_xlabel(xlab)
    c.style(ax)


def main():
    h = horizon_table()
    cap, diff = capacity_table()
    h.to_csv(f"{c.OUT}/leak_horizon_ci.csv", index=False)
    cap.to_csv(f"{c.OUT}/leak_capacity_ci.csv", index=False)
    diff.to_csv(f"{c.OUT}/leak_mlp_minus_linear.csv", index=False)
    fmt = lambda r: f"{r.bias:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"  # noqa: E731
    for name, t, order in (
        ("horizon", h, ["21d", "63d", "126d"]),
        ("capacity", cap, [lab for _, lab in snt.MODELS]),
    ):
        w = t.assign(s=t.apply(fmt, axis=1)).pivot(
            index="method", columns="axis", values="s"
        )
        print(f"\n## Bias with 95% year-resampled interval: {name}\n")
        print(w.reindex(na.ORDER)[order].rename(index=na.NAMES).to_markdown())
    print("\n## MLP minus linear bias (paired by year)\n")
    print(diff.set_index("method").rename(index=na.NAMES).to_markdown(floatfmt="+.3f"))

    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.5]}
    )
    panel(
        axes[0],
        h,
        ["21d", "63d", "126d"],
        ["21 days", "63 days", "126 days"],
        "return horizon (label length)",
    )
    panel(
        axes[1],
        cap,
        [lab for _, lab in snt.MODELS],
        [lab for _, lab in snt.MODELS],
        "model (54 inputs)",
    )
    axes[0].set_ylabel("mean error, 95% interval")
    axes[0].set_title("(a) linear + MLP, 36 cases per horizon", fontsize=7.5)
    axes[1].set_title("(b) 9 test years per model", fontsize=7.5)
    hd, lb = axes[1].get_legend_handles_labels()
    fig.legend(
        hd,
        lb,
        loc="lower center",
        ncol=4,
        fontsize=6.5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.09),
    )
    c.save(fig, "fig_leak_ci")


if __name__ == "__main__":
    os.makedirs(c.OUT, exist_ok=True)
    main()
