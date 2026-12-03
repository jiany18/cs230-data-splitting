"""Robustness of the split-method comparison: 1-, 21- and 126-day returns, a second universe, per-date early stopping.

Each variation runs all 11 methods on the nine test years and is scored against the main 63-day study.
Run: .venv/bin/python scripts/robust_tables.py [--out results/nine]
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nine_analysis as na  # noqa: E402

STUDIES = {
    "h1": ("results/runs_h1", "1d", "1-day horizon"),
    "h21": ("results/runs_h21", "21d", "21-day horizon"),
    "h126": ("results/runs_h126", "126d", "126-day horizon"),
    "u2": ("results/runs_u2", "63d", "Stocks ranked 2,001-3,000"),
    "perdate": ("results/runs_perdate", "63d", "MLP early-stopped on daily IC"),
}
KEYS = ["window", "news", "base"]
DRAWS = 3
ORDER = [na.NAMES[m] for m in na.ORDER]


def load(study):
    folder, h, _ = STUDIES[study]
    pat = re.compile(
        rf"w(\d{{4}})_{h}_{study}_(none|k8)_(logreg|mlp)_split(\d)\.jsonl$"
    )
    rows = []
    for path in sorted(glob.glob(f"{folder}/*.jsonl")):
        m = pat.search(os.path.basename(path))
        if not m:
            continue
        w, news, base, seed = m.groups()
        for line in open(path):
            r = json.loads(line)
            rows.append(
                dict(
                    window=int(w),
                    news=news,
                    base=base,
                    seed=int(seed),
                    method=r["method"],
                    ic=r["ic_per_date"],
                    n_dates=r["n_dates"],
                )
            )
    if not rows:
        return None, None, None
    df = pd.DataFrame(rows).drop_duplicates(KEYS + ["seed", "method"], keep="last")
    deployed = df[(df.method == "actual") & (df.seed == 0)]
    actual = deployed.set_index(KEYS).ic
    est = df[df.method != "actual"].copy()
    est["actual"] = est.set_index(KEYS).index.map(actual)
    est["gap"] = est.ic - est.actual
    return (
        est.dropna(subset=["actual"]),
        actual,
        deployed.groupby("window").n_dates.max(),
    )


def complete(est):
    """Cases with every method in draw 0 and the random methods in all draws."""
    want = {(m, 0) for m in na.ORDER} | {
        (m, s) for m in na.RANDOM_METHODS for s in range(DRAWS)
    }
    have = est.groupby(KEYS)[["method", "seed"]].apply(
        lambda g: want <= set(zip(g.method, g.seed))
    )
    return have[have].index


def restrict(est, cases):
    idx = est.set_index(KEYS).index
    return est[idx.isin(cases) & (est.seed < DRAWS)]


def per_case_abs(est):
    """Per (method, case): mean over draws of |gap|, i.e. the expected miss of one run."""
    return est.assign(a=est.gap.abs()).groupby(["method"] + KEYS).a.mean()


def floor(actual, cases):
    """|real IC - mean real IC of the other test years| (same inputs and model)."""
    a = actual[actual.index.isin(cases)]
    out = []
    for (w, n, b), v in a.items():
        others = a[
            (a.index.get_level_values("news") == n)
            & (a.index.get_level_values("base") == b)
            & (a.index.get_level_values("window") != w)
        ]
        out.append(abs(v - others.mean()))
    return float(np.mean(out))


def paired(pc, other):
    """Multi-period minus another method, per-case expected |gap|, with p over test years."""
    d = (pc.loc["multi_period_gap"] - pc.loc[other]).rename("d").reset_index()
    by_year = d.groupby("window").d.mean()
    return dict(
        vs=na.NAMES[other],
        mean_diff=d.d.mean(),
        multi_closer=f"{int((d.d < 0).sum())}/{len(d)}",
        p_years=wilcoxon(by_year).pvalue if len(by_year) > 5 else np.nan,
    )


def compare(study, est_s, act_s, est_m, act_m):
    cases = complete(est_s)
    cases = cases[cases.isin(act_m.index)]
    if len(cases) == 0:
        return None, dict(cases=0), None, None, None, None
    s, m = restrict(est_s, cases), restrict(est_m, cases)
    one_s, one_m = na.one_split(s), na.one_split(m)
    t = pd.DataFrame(
        {
            "abs_gap": one_s.mean_abs_gap,
            "bias": one_s.bias,
            "main_abs_gap": one_m.mean_abs_gap,
            "main_bias": one_m.bias,
        }
    )
    t["rank"], t["main_rank"] = (
        t.abs_gap.rank().astype(int),
        t.main_abs_gap.rank().astype(int),
    )
    t = t.sort_values("abs_gap")[
        ["abs_gap", "bias", "rank", "main_abs_gap", "main_bias", "main_rank"]
    ]
    t.loc["Floor: mean of the other years' real IC"] = [
        floor(act_s, cases),
        np.nan,
        np.nan,
        floor(act_m, cases),
        np.nan,
        np.nan,
    ]
    a_s, a_m = act_s[act_s.index.isin(cases)], act_m[act_m.index.isin(cases)]
    info = dict(
        cases=len(cases),
        floor=floor(act_s, cases),
        main_floor=floor(act_m, cases),
        real_ic=a_s.mean(),
        real_ic_sd_years=a_s.groupby("window").mean().std(),
        main_real_ic=a_m.mean(),
        main_real_ic_sd_years=a_m.groupby("window").mean().std(),
        rank_corr=spearmanr(
            one_s.mean_abs_gap, one_m.reindex(one_s.index).mean_abs_gap
        ).statistic,
    )
    pc = per_case_abs(s)
    pairs = pd.DataFrame(
        [
            paired(pc, o)
            for o in (
                "random_rows",
                "by_stock",
                "random_months",
                "by_half_year",
                "purged_kfold",
                "cutoff_gap",
                "rolling_gap",
            )
        ]
    ).set_index("vs")
    by_model = {}
    for base, name in (("logreg", "Linear"), ("mlp", "MLP")):
        if (s.base == base).any():
            by_model[name] = na.one_split(s[s.base == base]).mean_abs_gap
            by_model[f"{name}, main"] = na.one_split(m[m.base == base]).mean_abs_gap
    by_model = pd.DataFrame(by_model).sort_values(next(iter(by_model)))
    return t, info, pairs, one_s, one_m, by_model


def perdate_effect(act_s, act_m):
    """Real IC of the deployed MLP: per-date early stopping minus pooled."""
    j = pd.DataFrame({"per_date": act_s, "pooled": act_m}).dropna()
    d = j.per_date - j.pooled
    return dict(
        cases=len(j),
        per_date=j.per_date.mean(),
        pooled=j.pooled.mean(),
        mean_diff=d.mean(),
        identical=int((d.abs() < 1e-9).sum()),
        higher=int((d > 1e-9).sum()),
        lower=int((d < -1e-9).sum()),
        p_cases=wilcoxon(d[d.abs() > 1e-9]).pvalue
        if (d.abs() > 1e-9).sum() > 5
        else np.nan,
    )


MARKERS = {"Main (63-day)": ("o", "k"), "21-day horizon": ("^", "#4C72B0"),
           "126-day horizon": ("s", "#DD8452"), "Stocks ranked 2,001-3,000": ("D", "#55A868")}


def relative(est, actual):
    """Each method's mean |gap| of one run over the study's complete cases, divided by its floor."""
    cases = complete(est)
    cases = cases[cases.isin(actual.index)]
    return na.one_split(restrict(est, cases)).mean_abs_gap / floor(actual, cases), len(cases)


def one_bias(est, actual):
    cases = complete(est)
    cases = cases[cases.isin(actual.index)]
    return na.one_split(restrict(est, cases)).bias


def figure(rel, path):
    """Dot plot: each method's miss relative to the floor, one marker per study."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    y = {m: i for i, m in enumerate(reversed(ORDER))}
    for k, (title, (r, n)) in enumerate(rel.items()):
        marker, color = MARKERS[title]
        ax.scatter([r[m] for m in ORDER], [y[m] + 0.15 * (k - 1.5) for m in ORDER], marker=marker,
                   color=color, s=18, label=f"{title}, {n} cases", zorder=3)
    ax.axvline(1, color="#a6a6a6", lw=0.8, ls="--")
    ax.set_yticks(list(y.values()), list(y.keys()), fontsize=7)
    ax.set_xlabel("mean |gap| of one run / mean |gap| of the other years' average")
    ax.legend(fontsize=6, frameon=False, loc="upper right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=170, bbox_inches="tight")


def bias_figure(biases, path):
    """Each method's bias (mean gap of one run) at the 21-, 63- and 126-day horizons."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = ["random_rows", "by_stock", "random_months", "by_half_year", "purged_kfold", "cutoff_gap",
            "rolling_gap", "multi_period_gap"]
    style = {"random_rows": "-", "by_stock": "--", "random_months": ":", "by_half_year": "-",
             "purged_kfold": "--", "cutoff_gap": "-", "rolling_gap": "--", "multi_period_gap": "-"}
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    days = sorted(biases)
    for m in show:
        name = na.NAMES[m]
        v = [biases[d][name] for d in days]
        ax.plot(days, v, style[m], marker="o", ms=3, color=na.GROUP[m], lw=1.3 if m == "multi_period_gap" else 1)
        ax.annotate(name, (days[-1], v[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7, va="center")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(days, [f"{d} days" for d in days])
    ax.set_xlim(days[0] - 8, days[-1] + 45)
    ax.set_xlabel("return horizon (label length)")
    ax.set_ylabel("bias (mean gap of one run)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=170, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/nine")
    ap.add_argument("--figure", action="store_true", help="also draw the relative-miss dot plot")
    args = ap.parse_args()
    est_m, act_m = na.load(("logreg", "mlp"))
    lines, wide, bias, rel = [], {}, {}, {}
    for study, (_, _, title) in STUDIES.items():
        est_s, act_s, nd_s = load(study)
        if est_s is None:
            lines.append(f"## {title}\n\nNo results yet.\n")
            continue
        t, info, pairs, one_s, one_m, by_model = compare(
            study, est_s, act_s, est_m, act_m
        )
        if info["cases"] == 0:
            lines.append(
                f"## {title}\n\nNo complete cases yet ({est_s.groupby(KEYS).ngroups} started).\n"
            )
            continue
        wide[title], bias[title] = one_s.mean_abs_gap, one_s.bias
        rel[title] = one_s.mean_abs_gap / info["floor"]
        rel.setdefault(f"Main, same cases as {study}", one_m.mean_abs_gap / info["main_floor"])
        wide.setdefault(f"Main, same cases as {study}", one_m.mean_abs_gap)
        lines += [
            f"## {title}\n",
            f"{info['cases']} complete cases of {est_s.groupby(KEYS).ngroups} started. Mean real IC "
            f"{info['real_ic']:.3f} (SD across years {info['real_ic_sd_years']:.3f}); main study on the same "
            f"cases {info['main_real_ic']:.3f} ({info['main_real_ic_sd_years']:.3f}). Rank correlation of the "
            f"methods' mean |gap| with the main study: {info['rank_corr']:.2f}.\n",
            na.md(t),
            "",
            "Multi-period minus other methods (negative = multi-period closer):\n",
            na.md(pairs),
            "",
            "Mean |gap| of one run by model:\n",
            na.md(by_model),
            "",
        ]
        if study == "perdate":
            e = perdate_effect(act_s, act_m.xs("mlp", level="base", drop_level=False))
            lines += [
                "Deployed MLP's real IC, per-date minus pooled early stopping:\n",
                na.md(pd.DataFrame([e])),
                "",
            ]
        else:
            lines.append(
                "Final-test dates of the deployed model by year: "
                + ", ".join(f"{w} {n}" for w, n in nd_s.items())
                + "\n"
            )
    if wide:
        lines += [
            "## Summary: mean |gap| of one run, by study\n",
            na.md(pd.DataFrame(wide).reindex(ORDER)),
            "",
            "## Summary: bias (mean gap), by study\n",
            na.md(pd.DataFrame(bias).reindex(ORDER)),
            "",
            "## Summary: mean |gap| of one run / the study's floor (1 = as close as the other years' mean)\n",
            na.md(pd.DataFrame(rel).reindex(ORDER), 2),
            "",
        ]
    if args.figure:
        rel = {"Main (63-day)": relative(est_m, act_m)}
        for study in ("h21", "h126", "u2"):
            est_s, act_s, _ = load(study)
            if est_s is not None and len(complete(est_s)):
                rel[STUDIES[study][2]] = relative(est_s, act_s)
        figure(rel, "results/figures/fig_robust")
        biases = {63: one_bias(est_m, act_m)}
        for study, days in (("h21", 21), ("h126", 126)):
            est_s, act_s, _ = load(study)
            if est_s is not None and len(complete(est_s)) == 36:
                biases[days] = one_bias(est_s, act_s)
        if len(biases) == 3:
            bias_figure(biases, "results/figures/fig_bias_horizon")
    text = "\n".join(lines)
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/robust_tables.md", "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
