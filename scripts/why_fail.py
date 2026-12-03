"""Relate each split method's |gap| to the distance between style payoffs in its test rows and in the final year.

.venv/bin/python scripts/why_fail.py  -> results/nine/why_fail.csv
"""

import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, ".")
from splitstudy import data, splits  # noqa: E402
from splitstudy.run_study import WINDOWS  # noqa: E402

METHODS = {
    "cutoff_gap": (splits.cutoff_v2, {"gap": True}),
    "rolling_gap": (splits.rolling_v2, {"gap": True}),
    "multi_period_gap": (splits.multi_period_v2, {}),
    "random_rows": (splits.random_rows_v2, {}),
    "by_half_year": (splits.by_half_year, {}),
}


def payoffs(rows):
    """Mean over dates of the Spearman IC of each style rank with the 63-day return."""
    out = {}
    for s in data.STYLES:
        ics = rows.groupby("date").apply(
            lambda g: g[s].corr(g.fwd_ret_63d, method="spearman")
        )
        out[s] = ics.mean()
    return pd.Series(out)


def main():
    cols = ["ticker", "date", "is_month_end", "fwd_ret_63d", "end_63d"] + data.STYLES
    panel = pd.read_parquet(
        data.PANEL, columns=cols, filters=[("is_month_end", "==", True)]
    )
    rows = panel[panel.fwd_ret_63d.notna()].reset_index(drop=True)
    sys.path.insert(0, "scripts")
    import nine_analysis

    est, _ = nine_analysis.load()  # Per-draw gaps.
    out = []
    for w, (start, end) in WINDOWS.items():
        fs = pd.Timestamp(start)
        pool, final = data.pool_and_final(rows, "63d", fs, pd.Timestamp(end) if end else None)
        p_final = payoffs(final)
        for name, (fn, kw) in METHODS.items():
            seeds = range(5) if name in ("random_rows", "by_half_year") else [0]
            dists, gaps = [], []
            for s in seeds:  # Random methods: each draw's own test rows and gap, then averaged.
                folds = fn(pool, "63d", fs, **({**kw, "seed": s} if len(seeds) > 1 else kw))
                folds = [folds] if isinstance(folds, tuple) else list(folds)
                test = np.zeros(len(pool), bool)
                for _, _, tm in folds:
                    test |= np.asarray(tm, bool)
                dists.append(float(np.linalg.norm(payoffs(pool[test]) - p_final)))
                g = est[(est.window == int(w)) & (est.method == name) & (est.seed == s)]
                gaps.append(g.gap.abs().mean())
            out.append(dict(window=int(w), method=name, payoff_distance=np.mean(dists),
                            abs_gap=np.mean(gaps)))
        print(w, "done", flush=True)
    d = pd.DataFrame(out)
    d.to_csv("results/nine/why_fail.csv", index=False)
    print(
        "\n## Style-payoff distance (test rows vs final year) and |gap|, per method\n"
    )
    rows_out = []
    for name, g in d.groupby("method"):
        rows_out.append(
            dict(
                method=name,
                mean_distance=g.payoff_distance.mean(),
                r_pearson=pearsonr(g.payoff_distance, g.abs_gap).statistic,
                r_spearman=spearmanr(g.payoff_distance, g.abs_gap).statistic,
            )
        )
    print(pd.DataFrame(rows_out).set_index("method").to_markdown(floatfmt=".3f"))
    allr = pearsonr(d.payoff_distance, d.abs_gap)
    print(
        f"\nAll methods pooled ({len(d)} year-method pairs): Pearson r = {allr.statistic:.3f} (p = {allr.pvalue:.3g})"
    )
    print(
        "\n",
        d.pivot(index="window", columns="method", values="payoff_distance")
        .round(3)
        .to_markdown(),
    )


if __name__ == "__main__":
    main()
