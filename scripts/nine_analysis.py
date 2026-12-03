"""Prints markdown tables of how well each split method's score matches the next year's actual IC.
Reads results/runs_nine*/*.jsonl for nine test years (2018-2026) and bootstraps over whole years.
  .venv/bin/python scripts/nine_analysis.py [--out results/nine]
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

RANDOM_METHODS = [
    "random_rows",
    "random_months",
    "by_stock",
    "by_half_year",
    "purged_kfold",
]
ORDER = [
    "random_rows",
    "random_months",
    "by_stock",
    "by_half_year",
    "purged_kfold",
    "cutoff_no_gap",
    "cutoff_gap",
    "expanding",
    "rolling_no_gap",
    "rolling_gap",
    "multi_period_gap",
]
NAMES = {
    "random_rows": "Random rows",
    "random_months": "Random months",
    "by_stock": "By stock",
    "by_half_year": "By half-year",
    "purged_kfold": "Purged k-fold",
    "cutoff_no_gap": "Cutoff, no gap",
    "cutoff_gap": "Cutoff, gap",
    "expanding": "Expanding",
    "rolling_no_gap": "Rolling, no gap",
    "rolling_gap": "Rolling, gap",
    "multi_period_gap": "Multi-period, gap",
}
FILE = re.compile(
    r"w(\d{4})_63d_nine_return_(none|k8)_(logreg|mlp|transformer3|lstm3|cnn3)(?:_split(\d))?\.jsonl$"
)
FOLDERS = ("results/runs_nine", "results/runs_nine_seq")


def load(models=("logreg", "mlp")):
    rows = []
    paths = sorted(p for f in FOLDERS for p in glob.glob(f"{f}/*.jsonl"))
    for path in paths:
        m = FILE.search(os.path.basename(path))
        if not m or m.group(3) not in models:
            continue
        window, news, base, seed = m.groups()
        for line in open(path):
            r = json.loads(line)
            rows.append(
                dict(
                    window=int(window),
                    news=news,
                    base=base,
                    seed=int(seed or 0),
                    method=r["method"],
                    ic=r["ic_per_date"],
                )
            )
    df = pd.DataFrame(rows).drop_duplicates(
        ["window", "news", "base", "seed", "method"], keep="last"
    )
    actual = (
        df[(df.method == "actual") & (df.seed == 0)]
        .set_index(["window", "news", "base"])
        .ic
    )
    # Sequence models' actual IC, rescored with peer inputs on every day.
    for path in glob.glob("results/runs_nine_seq_actual/*.jsonl"):
        m = FILE.search(os.path.basename(path))
        lines = [json.loads(line) for line in open(path)]
        if m and m.group(3) in models and lines:
            actual.loc[(int(m.group(1)), m.group(2), m.group(3))] = lines[-1]["ic_per_date"]
    est = df[df.method != "actual"].copy()
    est["actual"] = est.set_index(["window", "news", "base"]).index.map(actual)
    est["gap"] = est.ic - est.actual
    return est, actual


def per_case(est):
    """One gap per (method, case): random methods averaged over their draws."""
    g = est.groupby(["method", "window", "news", "base"]).agg(
        gap=("gap", "mean"),
        est=("ic", "mean"),
        actual=("actual", "first"),
        draws=("seed", "nunique"),
    )
    return g.reset_index()


def one_split(est):
    """Per-method gap statistics for single runs, averaged over draws, plus the |gap| of the draw average."""
    rows = []
    for m in ORDER:
        e = est[est.method == m]
        if e.empty:
            continue
        by_seed = e.groupby("seed").gap
        avg = e.groupby(["window", "news", "base"]).gap.mean()
        rows.append(dict(method=NAMES[m], mean_abs_gap=by_seed.apply(lambda g: g.abs().mean()).mean(),
                         rmse=by_seed.apply(lambda g: np.sqrt((g**2).mean())).mean(),
                         bias=e.gap.mean(), sd=e.gap.std(ddof=0), optimistic=(e.gap > 0).mean(),
                         abs_gap_of_draw_average=avg.abs().mean() if e.seed.nunique() > 1 else np.nan,
                         draws=e.seed.nunique()))
    return pd.DataFrame(rows).set_index("method").sort_values("mean_abs_gap")


def year_bootstrap(cases, stat, n=20000, seed=0):
    """95% interval of stat(cases) from resampling whole test years with replacement."""
    years = np.sort(cases.window.unique())
    by_year = {y: cases[cases.window == y] for y in years}
    rng = np.random.default_rng(seed)
    vals = [
        stat(pd.concat([by_year[y] for y in rng.choice(years, len(years))]))
        for _ in range(n)
    ]
    return np.percentile(vals, [2.5, 97.5])


def summary(cases, n_boot):
    out = []
    for m in ORDER:
        c = cases[cases.method == m]
        if c.empty:
            continue
        lo, hi = year_bootstrap(c, lambda d: d.gap.abs().mean(), n_boot)
        out.append(
            dict(
                method=NAMES[m],
                mean_abs_gap=c.gap.abs().mean(),
                ci_lo=lo,
                ci_hi=hi,
                bias=c.gap.mean(),
                sd=c.gap.std(ddof=0),
                rmse=np.sqrt((c.gap**2).mean()),
                optimistic=(c.gap > 0).mean(),
                track_r=c.est.corr(c.actual),
                draws=int(c.draws.min()),
                cases=len(c),
            )
        )
    return pd.DataFrame(out).sort_values("mean_abs_gap")


def ranks(cases):
    wide = cases.pivot_table(
        index=["window", "news", "base"], columns="method", values="gap"
    ).abs()
    r = wide.rank(axis=1)
    return (
        pd.DataFrame({"avg_rank": r.mean(), "best_in": (r == 1).sum()})
        .rename(index=NAMES)
        .sort_values("avg_rank")
    )


def paired(cases, a, b, n_boot):
    wide = cases.pivot_table(
        index=["window", "news", "base"], columns="method", values="gap"
    ).abs()
    d = (wide[a] - wide[b]).rename("d").reset_index()
    lo, hi = year_bootstrap(d, lambda x: x.d.mean(), n_boot)
    by_year = d.groupby("window").d.mean()
    return dict(
        comparison=f"{NAMES[a]} - {NAMES[b]}",
        mean_diff=d.d.mean(),
        ci_lo=lo,
        ci_hi=hi,
        a_better=f"{int((d.d < 0).sum())}/{len(d)}",
        p_cases=wilcoxon(d.d).pvalue,
        p_years=wilcoxon(by_year).pvalue,
    )


def picking(cases):
    """Per year and method: Spearman of estimates vs actual IC over configurations, and regret of the top pick."""
    out = []
    for (m, w), g in cases.groupby(["method", "window"]):
        rho = spearmanr(g.est, g.actual).statistic
        out.append(
            dict(
                method=m,
                window=w,
                rho=rho,
                regret=g.actual.max() - g.actual.iloc[int(np.argmax(g.est.to_numpy()))],
            )
        )
    p = pd.DataFrame(out)
    t = p.groupby("method").agg(
        mean_rho=("rho", "mean"),
        mean_regret=("regret", "mean"),
        zero_regret_years=("regret", lambda r: int((r.abs() < 1e-12).sum())),
    )
    return t.rename(index=NAMES).sort_values("mean_regret")


def md(df, digits=3):
    return df.to_markdown(floatfmt=f".{digits}f")


GROUP = {"random_rows": "#C44E52", "random_months": "#C44E52", "by_stock": "#C44E52",
         "by_half_year": "#DD8452", "purged_kfold": "#DD8452", "cutoff_no_gap": "#4C72B0",
         "cutoff_gap": "#4C72B0", "expanding": "#4C72B0", "rolling_no_gap": "#4C72B0",
         "rolling_gap": "#4C72B0", "multi_period_gap": "#55A868"}


OFFSET = {"random_rows": (4, 5), "random_months": (-62, 6), "by_stock": (4, -10),
          "cutoff_gap": (-50, -12), "expanding": (4, 5), "cutoff_no_gap": (4, -10),
          "by_half_year": (6, 3), "purged_kfold": (6, -9), "multi_period_gap": (-84, -4)}


def figure(s, path):
    """Each method's bias (mean gap) against the spread of its gap. Circles mark equal RMSE."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key = {v: k for k, v in NAMES.items()}
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    t = np.linspace(-np.pi / 2, np.pi / 2, 200)
    for r in (0.06, 0.08, 0.10, 0.12):
        ax.plot(r * np.cos(t), r * np.sin(t), color="#d9d9d9", lw=0.8, zorder=0)
        ax.text(r * np.cos(0.3), r * np.sin(0.3), f"RMSE {r:.2f}", color="#a6a6a6", fontsize=7)
    for _, row in s.iterrows():
        k = key[row.method]
        ax.scatter(row.sd, row.bias, color=GROUP[k], s=28, zorder=3)
        ax.annotate(row.method, (row.sd, row.bias), xytext=OFFSET.get(k, (4, 3)),
                    textcoords="offset points", fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlim(0, 0.14)
    ax.set_ylim(-0.04, 0.08)
    ax.set_xlabel("spread of the gap across cases (SD)")
    ax.set_ylabel("bias (mean gap)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=170, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/nine")
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--models", default="logreg,mlp", help="comma list: logreg, mlp, transformer3, lstm3, cnn3")
    ap.add_argument("--figure", action="store_true", help="also draw the bias/spread figure")
    args = ap.parse_args()
    models = tuple(args.models.split(","))
    est, actual = load(models)
    cases = per_case(est)
    os.makedirs(args.out, exist_ok=True)
    suffix = "" if models == ("logreg", "mlp") else "_" + "_".join(models)
    cases.to_csv(f"{args.out}/cases{suffix}.csv", index=False)
    n_cases = cases.groupby(["window", "news", "base"]).ngroups
    draws = est[est.method.isin(RANDOM_METHODS)].groupby("seed").size()
    print(
        f"Cases: {cases.groupby(['window', 'news', 'base']).ngroups}; random-method draws per case: "
        f"{cases[cases.method.isin(RANDOM_METHODS)].draws.min()}-{cases.draws.max()} (rows by seed: {dict(draws)})\n"
    )
    print("## 0. Each method run once (random methods: mean over single draws)\n")
    one = one_split(est)
    one.to_csv(f"{args.out}/one_split_table{suffix}.csv")
    print(md(one), "\n")
    print(f"## 1. Random methods averaged over their draws ({n_cases} cases; 95% interval resamples test years)\n")
    s = summary(cases, args.boot)
    print(md(s.set_index("method")), "\n")
    if args.figure:  # One-split scoring, as in section 0.
        figure(one.reset_index(), f"results/figures/fig_nine_bias_spread{suffix}")
    print("## 2. Average rank by |gap| (1 = closest) and number of cases where best\n")
    print(md(ranks(cases), 2), "\n")
    print("## 3. Paired comparisons of |gap| (negative = first is closer)\n")
    pairs = [
        ("multi_period_gap", "cutoff_gap"),
        ("multi_period_gap", "rolling_gap"),
        ("cutoff_gap", "cutoff_no_gap"),
        ("rolling_gap", "rolling_no_gap"),
        ("cutoff_gap", "random_rows"),
        ("rolling_gap", "random_rows"),
        ("multi_period_gap", "random_rows"),
        ("by_half_year", "random_rows"),
        ("purged_kfold", "random_rows"),
        ("by_half_year", "cutoff_gap"),
    ]
    print(
        md(
            pd.DataFrame([paired(cases, a, b, args.boot) for a, b in pairs]).set_index(
                "comparison"
            )
        ),
        "\n",
    )
    print(
        "## 4. Per test year: actual IC of the deployed model, and |gap| of key methods\n"
    )
    act = actual.unstack(["news", "base"])
    act.columns = [f"actual {n}/{b}" for n, b in act.columns]
    key = [
        "random_rows",
        "by_half_year",
        "purged_kfold",
        "cutoff_gap",
        "rolling_gap",
        "multi_period_gap",
    ]
    g = (
        cases[cases.method.isin(key)]
        .assign(a=lambda d: d.gap.abs())
        .pivot_table(index="window", columns="method", values="a")[key]
        .rename(columns=NAMES)
    )
    print(md(pd.concat([act, g], axis=1)), "\n")
    print(
        "## 5. Picking among the configurations (models x inputs) in each year\n"
    )
    print(md(picking(cases)), "\n")


if __name__ == "__main__":
    main()
