"""Compares monthly, daily and daily-plus-calendar training rows for the top 3 combos, per test window.
  .venv/bin/python scripts/daily_test_analysis.py [--out results/daily_test]
Prints per-window IC, paired tests and a verdict, and writes actual_ic.csv and comparisons.csv to --out.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, ttest_rel, wilcoxon

COMBOS = [
    ("none", "mlp", "MLP, price"),
    ("k8", "mlp", "MLP, price + 8-K"),
    ("k8", "logreg", "Linear, price + 8-K"),
]
VARIANTS = ["monthly", "daily", "dailycal"]
WINDOWS = range(2018, 2027)
SELECT, CHECK = range(2018, 2024), range(2024, 2027)
LAGS = 63


def newey_west(d, lags=LAGS):
    """Mean of d, its HAC standard error (Bartlett weights) and two-sided normal p."""
    d = np.asarray(d, float)
    n, e = len(d), d - d.mean()
    v = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(v / n)
    t = d.mean() / se
    return d.mean(), se, t, 2 * norm.sf(abs(t))


def load(folder):
    ic, per_date = {}, {}
    for news, model, _ in COMBOS:
        for v in VARIANTS:
            for w in WINDOWS:
                stem = f"{folder}/w{w}_63d_dt_{v}_{news}_{model}"
                if not os.path.exists(stem + ".jsonl"):
                    continue
                recs = [json.loads(x) for x in open(stem + ".jsonl")]
                recs = [r for r in recs if r["method"] == "actual"]
                if not recs:
                    continue
                ic[(news, model, v, w)] = recs[-1]["ic_per_date"]
                d = pd.read_parquet(stem + "_per_date.parquet")
                d = d[d.method == "actual"].drop_duplicates("date", keep="last")
                per_date[(news, model, v, w)] = d.set_index("date").ic
    return ic, per_date


def nine_actual(news, model, w):
    path = f"results/runs_nine/w{w}_63d_nine_return_{news}_{model}.jsonl"
    for line in open(path):
        r = json.loads(line)
        if r["method"] == "actual":
            return r["ic_per_date"]
    return np.nan


def compare(ic, per_date, news, model, a, b):
    """Variant b minus variant a for one combo."""
    ws = [w for w in WINDOWS if (news, model, a, w) in ic and (news, model, b, w) in ic]
    d = pd.Series({w: ic[(news, model, b, w)] - ic[(news, model, a, w)] for w in ws})
    out = dict(
        windows=len(ws),
        diff_2018_2023=d[d.index.isin(SELECT)].mean(),
        diff_2024_2026=d[d.index.isin(CHECK)].mean(),
        diff_all=d.mean(),
        improved=f"{int((d > 0).sum())}/{len(d)}",
    )
    if len(d) >= 3:
        out["p_t"] = ttest_rel(
            [ic[(news, model, b, w)] for w in ws], [ic[(news, model, a, w)] for w in ws]
        ).pvalue
        out["p_wilcoxon"] = wilcoxon(d).pvalue
    series = (
        pd.concat(
            [
                (per_date[(news, model, b, w)] - per_date[(news, model, a, w)]).dropna()
                for w in ws
            ]
        ).sort_index()
        if ws
        else pd.Series(dtype=float)
    )
    if len(series) > LAGS:
        m, se, t, p = newey_west(series)
        out.update(per_date_mean=m, hac_t=t, hac_p=p, n_dates=len(series))
        for label, yrs in (("2018_2023", SELECT), ("2024_2026", CHECK)):
            s = pd.concat(
                [
                    (
                        per_date[(news, model, b, w)] - per_date[(news, model, a, w)]
                    ).dropna()
                    for w in ws
                    if w in yrs
                ]
            ).sort_index()
            if len(s) > LAGS:
                out[f"hac_t_{label}"] = newey_west(s)[2]
    out["verdict"] = (
        (
            "helps"
            if out["diff_2018_2023"] > 0 and out["diff_2024_2026"] > 0
            else "does not help"
        )
        if len(ws) == 9
        else "incomplete"
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/daily_test")
    args = ap.parse_args()
    ic, per_date = load(args.out)

    print("## 1. Actual IC of the deployed model per test window\n")
    rows = []
    for news, model, name in COMBOS:
        for w in WINDOWS:
            r = dict(combo=name, window=w, runs_nine=nine_actual(news, model, w))
            for v in VARIANTS:
                r[v] = ic.get((news, model, v, w), np.nan)
            rows.append(r)
    t = pd.DataFrame(rows)
    t["monthly_minus_runs_nine"] = t.monthly - t.runs_nine
    t.to_csv(f"{args.out}/actual_ic.csv", index=False)
    for name, g in t.groupby("combo", sort=False):
        print(f"### {name}\n")
        g = g.drop(columns="combo").set_index("window")
        means = pd.DataFrame(
            {
                p: g[g.index.isin(yrs)].mean()
                for p, yrs in (
                    ("mean 2018-2023", SELECT),
                    ("mean 2024-2026", CHECK),
                    ("mean all", WINDOWS),
                )
            }
        ).T
        print(pd.concat([g, means]).to_markdown(floatfmt=".4f"), "\n")

    print("## 2. Paired comparisons (later variant minus earlier; positive = better)\n")
    comps = []
    for news, model, name in COMBOS:
        for a, b in (
            ("monthly", "daily"),
            ("monthly", "dailycal"),
            ("daily", "dailycal"),
        ):
            if model == "logreg" and "dailycal" in (a, b):
                continue
            comps.append(
                dict(
                    combo=name,
                    comparison=f"{b} - {a}",
                    **compare(ic, per_date, news, model, a, b),
                )
            )
    c = pd.DataFrame(comps).set_index(["combo", "comparison"])
    c.to_csv(f"{args.out}/comparisons.csv")
    print(c.to_markdown(floatfmt=".4f"), "\n")

    print("## 3. Averaged over the three combos (daily - monthly)\n")
    rows = []
    for w in WINDOWS:
        ds = [
            ic[(n, m, "daily", w)] - ic[(n, m, "monthly", w)]
            for n, m, _ in COMBOS
            if (n, m, "daily", w) in ic and (n, m, "monthly", w) in ic
        ]
        if len(ds) == 3:
            rows.append(dict(window=w, diff=np.mean(ds)))
    if rows:
        a = pd.DataFrame(rows).set_index("window")["diff"]
        s, k = a[a.index.isin(SELECT)].mean(), a[a.index.isin(CHECK)].mean()
        res = dict(
            diff_2018_2023=s,
            diff_2024_2026=k,
            diff_all=a.mean(),
            improved=f"{int((a > 0).sum())}/{len(a)}",
            p_wilcoxon=wilcoxon(a).pvalue if len(a) >= 3 else np.nan,
            verdict=("helps" if s > 0 and k > 0 else "does not help")
            if len(a) == 9
            else "incomplete",
        )
        print(pd.Series(res).to_markdown(), "\n")


if __name__ == "__main__":
    main()
