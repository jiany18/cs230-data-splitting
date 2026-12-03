"""Check whether each split method picks the MLP settings that do best on the final test.

Reads results/runs_tune/*.jsonl and prints picked settings, regret and rank correlation of estimated vs actual IC.
.venv/bin/python scripts/tune_analysis.py
"""

import glob
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FILE = re.compile(r"w(\d{4})_63d_tune_h([\d-]+)_d([\d.]+)_wd([\de.-]+)\.jsonl$")
METHODS = [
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


def load():
    rows = []
    for f in glob.glob("results/runs_tune/*.jsonl"):
        m = FILE.search(f)
        if not m:
            continue
        w, h, dr, wd = m.groups()
        for line in open(f):
            r = json.loads(line)
            rows.append(
                dict(
                    window=int(w),
                    setting=f"h{h} d{dr} wd{wd}",
                    method=r["method"],
                    ic=r["ic_per_date"],
                )
            )
    d = pd.DataFrame(rows).drop_duplicates(["window", "setting", "method"], keep="last")
    act = d[d.method == "actual"].set_index(["window", "setting"]).ic.rename("actual")
    e = (
        d[d.method != "actual"]
        .join(act, on=["window", "setting"])
        .dropna(subset=["actual"])
    )
    return act, e


def main():
    act, e = load()
    full = act.groupby("window").size()
    done = e.groupby("window").size()  # Years where every method has all 8 settings.
    years = full[(full == 8) & (done.reindex(full.index) == 8 * len(METHODS))].index
    a = act[act.index.get_level_values(0).isin(years)].unstack("setting")
    print(f"Years with all 8 settings: {list(years)}\n")
    print("## Actual IC of each setting (deployed model)\n")
    print(a.to_markdown(floatfmt=".3f"), "\n")
    spread = (a.max(axis=1) - a.min(axis=1)).mean()
    print(f"Mean spread (best - worst setting) per year: {spread:.3f}\n")
    out = []
    for (method, w), g in e[e.window.isin(years)].groupby(["method", "window"]):
        if len(g) < 8:
            continue
        pick = g.iloc[int(np.argmax(g.ic.to_numpy()))]
        out.append(
            dict(
                method=method,
                window=w,
                picked=pick.setting,
                picked_actual=pick.actual,
                regret=a.loc[w].max() - pick.actual,
                rho=spearmanr(g.ic, g.actual).statistic,
            )
        )
    p = pd.DataFrame(out)
    t = p.groupby("method").agg(
        actual_of_pick=("picked_actual", "mean"),
        regret=("regret", "mean"),
        rho=("rho", "mean"),
        years=("window", "nunique"),
    )
    base = pd.DataFrame(
        {
            "actual_of_pick": [a.max(axis=1).mean(), a.mean(axis=1).mean()],
            "regret": [0.0, (a.max(axis=1) - a.mean(axis=1)).mean()],
        },
        index=["(oracle: best setting)", "(average setting)"],
    )
    for s in a.columns:
        base.loc[f"(always {s})"] = [a[s].mean(), (a.max(axis=1) - a[s]).mean()]
    print("## Picking with each split method (mean over years)\n")
    print(
        pd.concat([t.reindex([m for m in METHODS if m in t.index]), base]).to_markdown(
            floatfmt=".3f"
        ),
        "\n",
    )
    print("## Setting picked per year\n")
    print(
        p.pivot(index="method", columns="window", values="picked")
        .reindex(METHODS)
        .to_markdown(),
        "\n",
    )


if __name__ == "__main__":
    main()
