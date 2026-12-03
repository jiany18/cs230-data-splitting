"""Can purged k-fold's estimate be improved? Composes variant estimates from per-quarter runs in results/purged_variants/.

  .venv/bin/python scripts/purged_variants_analysis.py [--out results/purged_variants]
Variants: 2 quarters (averaged over 1, 5, 10, 20 draws), 8 random quarters, 4 quarters from the last 4 years.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nine_analysis as na  # noqa: E402
from splitstudy.splits import purged_kfold_quarters  # noqa: E402

KEYS = ["window", "news", "base"]
VARIANTS = {  # name: (k, recent_years, seeds, fits per draw)
    "standard": (2, None, range(20), 2),
    "k8": (8, None, range(5), 8),
    "recent": (4, 4, range(5), 4),
}


def composed(folder):
    """Gap rows (window, news, base, variant, seed, ic) composed from the per-quarter runs."""
    rows = []
    for w in range(2018, 2027):
        for news in ("none", "k8"):
            for base in ("logreg", "mlp"):
                path = f"{folder}/w{w}_63d_pkv_{news}_{base}_per_date.parquet"
                if not os.path.exists(path):
                    continue
                d = pd.read_parquet(path)
                ic = d[d.method == "purged_kfold_every"].drop_duplicates(
                    "date", keep="last"
                )
                ic = ic.set_index("date").ic
                q = ic.index.to_period("Q")
                quarters = np.sort(q.unique())
                for var, (k, recent, seeds, _) in VARIANTS.items():
                    for s in seeds:
                        sel = quarters[purged_kfold_quarters(quarters, k, s, recent)]
                        rows.append(
                            dict(
                                window=w,
                                news=news,
                                base=base,
                                variant=var,
                                seed=s,
                                ic=ic[q.isin(sel)].mean(),
                            )
                        )
    return pd.DataFrame(rows)


def metrics(gaps):
    """gaps: DataFrame with case keys, 'seed' and 'gap'. One-draw scoring as nine_analysis.one_split."""
    by_seed = gaps.groupby("seed").gap
    return dict(
        mean_abs_gap=by_seed.apply(lambda g: g.abs().mean()).mean(),
        rmse=by_seed.apply(lambda g: np.sqrt((g**2).mean())).mean(),
        bias=gaps.gap.mean(),
        sd=gaps.gap.std(ddof=0),
        optimistic=(gaps.gap > 0).mean(),
        cases=gaps.groupby(KEYS).ngroups,
        draws=gaps.seed.nunique(),
    )


def averaged(g, n):
    """Average the estimates of n draws per disjoint seed group, giving one 'seed' per group."""
    g = g[g.seed < (g.seed.max() + 1) // n * n].assign(seed=lambda d: d.seed // n)
    return g.groupby(KEYS + ["seed"]).gap.mean().reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/purged_variants")
    args = ap.parse_args()
    est, actual = na.load(("logreg", "mlp"))
    comp = composed(args.out)
    comp["actual"] = comp.set_index(KEYS).index.map(actual)
    comp["gap"] = comp.ic - comp.actual
    comp.to_csv(f"{args.out}/composed_draws.csv", index=False)
    n_cases = comp.groupby(KEYS).ngroups
    print(f"Cases composed: {n_cases} of 36\n")

    # Check: composed standard seeds 0-4 vs the direct runs in results/runs_nine.
    direct = est[est.method == "purged_kfold"].set_index(KEYS + ["seed"]).ic
    c = (
        comp[(comp.variant == "standard") & (comp.seed < 5)]
        .set_index(KEYS + ["seed"])
        .ic
    )
    diff = (c - direct.reindex(c.index)).dropna()
    chk = diff.abs().groupby(level="base").agg(["count", "mean", "max"])
    chk.to_csv(f"{args.out}/check_composed_vs_direct.csv")
    print(
        "## Check: |composed - direct| purged k-fold estimate, seeds 0-4 (results/runs_nine)\n"
    )
    print(na.md(chk, 5), "\n")

    mp = est[est.method == "multi_period_gap"][KEYS + ["seed", "gap"]]
    mp = mp[mp.set_index(KEYS).index.isin(comp.set_index(KEYS).index.unique())]
    std = comp[comp.variant == "standard"]
    table = {
        "Multi-period, gap (4 fits)": (metrics(mp), 4, mp),
        "B1 standard, 1 draw (2 fits)": (metrics(std), 2, std),
        "B1 standard, seeds 0-4 only, 1 draw": (
            metrics(std[std.seed < 5]),
            2,
            std[std.seed < 5],
        ),
    }
    for n in (5, 10, 20):
        a = averaged(std, n)
        table[f"B1 standard, average of {n} draws ({2 * n} fits)"] = (
            metrics(a),
            2 * n,
            a,
        )
    for var, label in (("k8", "B2 k=8 quarters"), ("recent", "B3 recent 4 years, k=4")):
        g = comp[comp.variant == var]
        f = VARIANTS[var][3]
        table[f"{label}, 1 draw ({f} fits)"] = (metrics(g), f, g)
        a = averaged(g, 5)
        table[f"{label}, average of 5 draws ({5 * f} fits)"] = (metrics(a), 5 * f, a)

    # Floors: guess each case's actual IC as the mean actual IC of the other years (or all years).
    act = actual[actual.index.isin(comp.set_index(KEYS).index.unique())]
    loo, allm = [], []
    for (w, n, b), v in act.items():
        same = act[
            (act.index.get_level_values("news") == n)
            & (act.index.get_level_values("base") == b)
        ]
        loo.append(abs(v - same.drop((w, n, b)).mean()))
        allm.append(abs(v - same.mean()))

    rows, pvals = [], []
    mp_case = mp.groupby(KEYS).gap.mean().abs()
    for name, (m, fits, g) in table.items():
        # Paired Wilcoxon vs multi-period on |gap| per case (the variant's per-draw |gap| averaged
        # over draws), over 36 cases and over the 9 years' means.
        a = g.assign(a=g.gap.abs()).groupby(KEYS).a.mean()
        d = (a - mp_case.reindex(a.index)).rename("d")
        by_year = d.groupby(level="window").mean()
        is_mp = name.startswith("Multi")
        rows.append(
            dict(
                method=name,
                fits=fits,
                **m,
                diff_vs_mp=np.nan if is_mp else d.mean(),
                closer_than_mp=None if is_mp else f"{int((d < 0).sum())}/{len(d)}",
                p_cases=np.nan if is_mp else wilcoxon(d).pvalue,
                p_years=np.nan if is_mp else wilcoxon(by_year).pvalue,
            )
        )
    rows.append(
        dict(
            method="Floor: other years' mean actual IC",
            mean_abs_gap=np.mean(loo),
            rmse=np.sqrt(np.mean(np.square(loo))),
        )
    )
    rows.append(
        dict(
            method="Floor: all years' mean actual IC",
            mean_abs_gap=np.mean(allm),
            rmse=np.sqrt(np.mean(np.square(allm))),
        )
    )
    t = pd.DataFrame(rows).set_index("method")
    t.to_csv(f"{args.out}/variants_table.csv")
    print(
        "## Variants vs multi-period (one-draw scoring as the main table, diff = mean per-case |gap| - "
        "multi-period's, negative = closer; Wilcoxon paired)\n"
    )
    print(na.md(t.drop(columns=["cases"]), 3), "\n")

    print("## Mean |gap| per year (4 cases; one-draw |gap| averaged over draws)\n")
    per_year = {}
    for name in [
        "Multi-period, gap (4 fits)",
        "B1 standard, 1 draw (2 fits)",
        "B1 standard, average of 20 draws (40 fits)",
        "B2 k=8 quarters, 1 draw (8 fits)",
        "B3 recent 4 years, k=4, 1 draw (4 fits)",
    ]:
        g = table[name][2]
        per_year[name] = (
            g.assign(a=g.gap.abs())
            .groupby(KEYS)
            .a.mean()
            .groupby(level="window")
            .mean()
        )
    py = pd.DataFrame(per_year)
    py.to_csv(f"{args.out}/per_year_abs_gap.csv")
    print(na.md(py, 3), "\n")

    print("## Selection (2018-2023) vs check (2024-2026) tests: one-draw mean |gap|\n")
    split_rows = []
    for name, (m, fits, g) in table.items():
        r = {"method": name}
        for label, yrs in (
            ("2018-2023", range(2018, 2024)),
            ("2024-2026", range(2024, 2027)),
        ):
            r[label] = metrics(g[g.window.isin(yrs)])["mean_abs_gap"]
        split_rows.append(r)
    sp = pd.DataFrame(split_rows).set_index("method")
    sp.to_csv(f"{args.out}/periods_abs_gap.csv")
    print(na.md(sp, 3))


if __name__ == "__main__":
    main()
