"""Compare targets and split methods on prediction quality and on how well each split estimate matches the final test.

.venv/bin/python scripts/final_comparison.py  -> results/v2/final_comparison.md
"""

import glob
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from splitstudy.splits import METHODS_V2

V2 = pathlib.Path("results/v2")
V1 = pathlib.Path.home() / "cs230-stock-prediction/results/split_study.csv"
SELECT, CONFIRM = list(range(2018, 2024)), [2024, 2025, 2026]
FAMILIES = {  # Model-name suffix in the v2 split study -> target.
    "": "Raw return, squared error",
    "_huber": "Raw return, Huber",
    "_l1": "Raw return, absolute error",
    "_mcfixed": "Multi-class, 13 return ranges (median)",
    "_mcdecile": "Multi-class, day's tenths (expected tenth)",
}
BASES = {
    "logreg": "Linear",
    "lgbm": "LightGBM",
    "mlp": "MLP",
    "transformer_pavg": "Transformer",
    "peers": "Transformer + peers",
}
METHOD_NAMES = {
    "random_rows": "Random rows",
    "random_months": "Random months",
    "by_stock": "By stock",
    "by_half_year": "By half-year (v1: by year)",
    "by_year": "By half-year (v1: by year)",
    "cutoff_no_gap": "Cutoff, no gap",
    "cutoff_gap": "Cutoff, gap",
    "expanding": "Expanding (v1: yearly cutoffs)",
    "yearly_cutoffs": "Expanding (v1: yearly cutoffs)",
    "rolling_no_gap": "Rolling, no gap",
    "rolling_gap": "Rolling, gap",
    "purged_kfold": "Purged k-fold",
}
SWEEP_NAMES = {
    "raw": "Raw return, squared error",
    "raw_mse": "Raw return, squared error",
    "cap_-50_+100": "Capped at -50% / +100%",
    "winsor_day_1_99": "Winsorized at each day's 1% / 99%",
    "log_return": "Log return",
    "minus_day_mean": "Return minus day's average",
    "zscore_day": "Z-score within day",
    "zscore_day_clip3": "Z-score within day, clipped at ±3",
    "rank_day": "Rank within day",
    "rankgauss_day": "Rank within day, normal curve",
    "huber_raw": "Huber loss",
    "huber_zscore_day": "Z-score within day, Huber",
    "huber_raw_delta0.25": "Huber, 0.25 SD threshold (LightGBM, MLP)",
    "median_l1_raw": "Absolute error",
    "l1_raw": "Absolute error",
    "l1_minus_day_mean": "Absolute error, minus day's average",
    "l1_minus_industry_mean": "Absolute error, minus industry's average",
    "xendcg_rank": "Ranking objective (LightGBM)",
    "multiclass_expected": "Multi-class % ranges -> expected return",
    "multiclass_median": "Multi-class % ranges -> median return",
    "multiclass_p_up": "Multi-class % ranges -> P(up)",
    "multiclass_decile": "Multi-class day's tenths -> expected tenth",
    "multiclass_fixed": "Multi-class % ranges -> median (main code)",
    "l1_daily_rows": "Absolute error, trained on every trading day",
    "ens_3models_l1": "Average of 3 models, absolute error",
    "ens_3models_3targets": "Average of 3 models x 3 robust targets",
    "ens_lgbm_3targets": "Average of LightGBM's 3 robust targets",
    "ens_9_plus_xendcg": "Average of 9 + ranking objective",
    "beat_spy_v1": "Beat SPY, 0/1 (v1)",
    "mlp_ic_loss": "MLP trained to maximize the day's rank correlation (IC loss)",
    "mlp_pairwise": "MLP, pairwise ranking loss (RankNet)",
    "xgb_pairwise": "XGBoost, pairwise ranking (uniform pairs)",
}


def sweep_table():
    """Mean IC per target over models, selection and check windows, rounds 1-3."""
    frames = []
    for k, f in [
        (1, "target_sweep/target_sweep.csv"),
        (2, "target_sweep2/target_sweep2.csv"),
        (3, "target_sweep3/target_sweep3.csv"),
    ]:
        p = V2 / f
        if p.exists():
            d = pd.read_csv(p)
            d = d[d.model != "constant"].assign(round=k)
            if k == 3:
                d = d[d.part != "tuning"]
            frames.append(d[["round", "window", "model", "target", "ic"]])
    r4 = [
        json.loads(l)
        for f in glob.glob(str(V2 / "target_sweep4/w*.jsonl"))
        for l in open(f)
    ]
    if r4:
        frames.append(
            pd.DataFrame(r4).assign(round=4)[
                ["round", "window", "model", "target", "ic"]
            ]
        )
    d = pd.concat(frames)
    d["name"] = d.target.map(SWEEP_NAMES).fillna(d.target)
    d = d.sort_values("round").drop_duplicates(["name", "window", "model"], keep="last")
    per_w = d.groupby(["name", "window"]).ic.mean().unstack()
    t = pd.DataFrame(
        {
            "IC 2018-23": per_w[[w for w in SELECT if w in per_w]].mean(axis=1),
            "IC 2024-now": per_w[[w for w in CONFIRM if w in per_w]].mean(axis=1),
            "Windows": per_w.notna().sum(axis=1),
            "Models": d.groupby("name").model.apply(
                lambda s: ", ".join(sorted(set(s)))
            ),
        }
    )
    return t.sort_values("IC 2018-23", ascending=False)


def v2_actual(r):
    act = r[r.method == "actual"]
    rows = {}
    for suf, fam in FAMILIES.items():
        row = {}
        for b, bname in BASES.items():
            g = act[act.model == b + suf]
            if g.window.nunique() == 3:
                row[bname] = g.ic_per_date.mean()
        rows[fam] = row
    return pd.DataFrame(rows).T[[b for b in BASES.values()]]


def v2_gaps(r):
    act = r[r.method == "actual"][["window", "model", "ic_per_date"]]
    e = r[r.method != "actual"].merge(act, on=["window", "model"], suffixes=("", "_a"))
    e["absgap"] = (e.ic_per_date - e.ic_per_date_a).abs()
    full = e.groupby("model").method.count()
    complete = full[full == 30].index  # 10 methods x 3 windows.
    out = {}
    for suf, fam in FAMILIES.items():
        ms = [b + suf for b in BASES if b + suf in complete]
        if ms:
            out[f"{fam} ({len(ms)} models)"] = (
                e[e.model.isin(ms)].groupby("method").absgap.mean()
            )
    t = pd.DataFrame(out)
    t.index = [METHOD_NAMES[m] for m in t.index]
    return t


def v1_gaps():
    if not V1.exists():
        return None
    r = pd.read_csv(V1, dtype={"window": str})
    r = r[(r.horizon == "63d") & ~r.model.str.endswith("_tuned")]
    act = r[r.method == "actual"][["window", "model", "auc_per_date"]]
    e = r[r.method != "actual"].merge(act, on=["window", "model"], suffixes=("", "_a"))
    e["absgap"] = (e.auc_per_date - e.auc_per_date_a).abs()
    s = e.groupby("method").absgap.mean()
    s.index = [METHOD_NAMES[m] for m in s.index]
    return s.rename("v1, beat SPY (AUC gap, 5 models)")


def v3_tables():
    """v3 (news inputs): actual IC and split-method IC gaps, as selected by report_v3."""
    f, g = pathlib.Path("results/v3/v3_study.csv"), pathlib.Path("results/v3/v3_gaps.csv")
    if not (f.exists() and g.exists()):
        return None
    r = pd.read_csv(f, dtype={"window": str})
    e = pd.read_csv(g, dtype={"window": str})
    e["absgap"] = e.gap.abs()
    names = {"beat_spy": "beat SPY", "return": "return"}
    gaps = e.groupby(["method", "target", "news"]).absgap.mean().unstack(["target", "news"])
    models = e.groupby(["target", "news"]).base.unique()
    gaps.columns = [
        f"v3, {names[t]}, {s} ({', '.join(sorted(models[t, s]))})" for t, s in gaps.columns
    ]
    gaps.index = [METHOD_NAMES[m] for m in gaps.index]
    act = r[r.method == "actual"]
    have = set(zip(act.target, act.news, act.base))
    seeded = {(t, n, re.sub(r"_s\d+$", "", b)) for t, n, b in have if re.search(r"_s\d+$", b)}
    act = act[[k not in seeded for k in zip(act.target, act.news, act.base)]]
    actual = act.pivot_table(index=["target", "news"], columns="base", values="ic_per_date")
    return actual, gaps


def main():
    lines = ["# Final comparison: v1 (beat SPY) vs v2 (predict the 63-day return)\n"]
    lines.append(
        "IC: rank correlation of prediction and real 63-day return within each day, "
        "averaged over days (higher is better; 0 = random).\n"
    )
    lines.append(
        "## 1. Prediction quality on nine yearly windows (linear, LightGBM, MLP)\n"
    )
    lines.append(
        "Choose on 2018-23; 2024-now is the check. Mean over the listed models.\n"
    )
    lines.append(sweep_table().round(4).to_markdown() + "\n")
    r = pd.read_csv(V2 / "v2_study.csv", dtype={"window": str})
    lines.append(
        "## 2. Prediction quality on the study's three final tests (all five models)\n"
    )
    lines.append(
        "Mean actual IC over the 2024, 2025 and 2026 final tests; blank = not finished.\n"
    )
    lines.append(v2_actual(r).round(4).to_markdown() + "\n")
    lines.append(
        "## 3. Split methods: mean absolute gap between estimate and final test\n"
    )
    lines.append(
        "v2 columns: IC gaps with 6-month tests, over complete models and the three final "
        "tests. v1 column: AUC gaps with the original test lengths (different units; compare "
        "the order of the methods, not the sizes).\n"
    )
    g = v2_gaps(r)
    v1 = v1_gaps()
    if v1 is not None:
        g = g.join(v1, how="outer")
    lines.append(g.round(3).to_markdown() + "\n")
    rank = g.rank()
    rank.columns = [c.split(" (")[0] for c in rank.columns]
    lines.append("Rank of each method within each column (1 = smallest gap):\n")
    lines.append(rank.astype("Int64").to_markdown() + "\n")
    ci = V2 / "ic_gap_ci.csv"
    if ci.exists():
        c = pd.read_csv(ci, dtype={"window": str})
        c["family"] = c.model.map(
            lambda m: next(
                (
                    FAMILIES[s]
                    for s in sorted(FAMILIES, key=len, reverse=True)
                    if s and m.endswith(s)
                ),
                FAMILIES[""],
            )
        )
        c = c[
            ~c.model.str.contains("_pavg$|_pavg_huber$")
            | c.model.str.startswith("transformer")
        ]
        above = (c.lo > 0).groupby([c.method, c.family]).mean().unstack() * 100
        above.index = [METHOD_NAMES[m] for m in above.index]
        lines.append(
            "## 4. Share of estimates whose whole 95% interval is above the final test (%)\n"
        )
        lines.append(above.round(0).to_markdown() + "\n")
    v3 = v3_tables()
    if v3 is not None:
        actual, gaps = v3
        lines.append(
            "## 5. v3: news and 8-K inputs (rows from April 2021, Mar-Nov 2026 test)\n"
        )
        lines.append("Actual IC on the final test (none = price inputs only):\n")
        lines.append(actual.round(4).to_markdown() + "\n")
        lines.append("Mean absolute IC gap of each split method:\n")
        lines.append(gaps.round(3).to_markdown() + "\n")
        rank = gaps.rank()
        rank.columns = [c.split(" (")[0] for c in rank.columns]
        lines.append("Rank (1 = smallest gap):\n")
        lines.append(rank.astype("Int64").to_markdown() + "\n")
    (V2 / "final_comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
