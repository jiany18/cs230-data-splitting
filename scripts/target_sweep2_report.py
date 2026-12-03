"""Summarize scripts/target_sweep2.py: IC, decile spread and consistency per target.

.venv/bin/python scripts/target_sweep2_report.py
"""

import glob
import json
import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path("results/v2/target_sweep2")
SELECT = list(range(2018, 2024))
CONFIRM = [2024, 2025, 2026]
NAMES = {
    "raw_mse": "Raw return, squared error (v2 as first run)",
    "l1_raw": "Raw return, absolute error (median)",
    "huber_raw": "Raw return, Huber (threshold 1 SD)",
    "huber_raw_delta0.25": "Raw return, Huber (threshold 0.25 SD)",
    "l1_minus_day_mean": "Return minus day's average, absolute error",
    "l1_minus_industry_mean": "Return minus industry's average, absolute error",
    "rankgauss_day": "Rank within day, mapped to a normal curve",
    "xendcg_rank": "Ranking objective (LightGBM XE-NDCG)",
    "multiclass_expected": "Multi-class bins -> expected return",
    "multiclass_median": "Multi-class bins -> median return",
    "multiclass_p_up": "Multi-class bins -> P(return > 0)",
    "beat_spy_v1": "Beat SPY, 0/1 (v1)",
    "ens_3models_l1": "Ensemble: 3 models, absolute error",
    "ens_lgbm_3targets": "Ensemble: LightGBM, 3 robust targets",
    "ens_3models_3targets": "Ensemble: 3 models x 3 robust targets",
    "ens_9_plus_xendcg": "Ensemble: the 9 above + ranking objective",
}
MODELS = {"logreg": "Linear", "lgbm": "LightGBM", "mlp": "MLP", "ensemble": "Ensemble"}


def table(r, wins, metric):
    s = r[r.window.isin(wins)]
    t = s.pivot_table(index="target", columns="model", values=metric, aggfunc="mean")
    t = t.reindex([k for k in NAMES if k in t.index])[[m for m in MODELS if m in t]]
    per_w = s.groupby(["target", "window"])[metric].mean().unstack()
    t["Mean"] = per_w.mean(axis=1)
    diff = per_w.sub(per_w.loc["l1_raw"], axis=1) if "l1_raw" in per_w.index else None
    if diff is not None and len(wins) > 1:
        t["vs abs. error"] = diff.mean(axis=1)
        t["SE"] = diff.std(axis=1, ddof=1) / np.sqrt(diff.notna().sum(axis=1))
    t.index = [NAMES[k] for k in t.index]
    return t.rename(columns=MODELS)


def main():
    rows = [json.loads(l) for f in glob.glob(str(OUT / "w*.jsonl")) for l in open(f)]
    r = pd.DataFrame(rows).drop_duplicates(["window", "model", "target"], keep="last")
    r["decile_spread"] *= 100
    r["top_vs_avg"] *= 100
    r["ic_pos_days"] *= 100
    done = sorted(int(w) for w in r.window.unique())
    lines = [
        "# Round 2: more targets, ranking, multi-class bins and ensembles\n",
        f"Windows: {done}. Means over windows (models averaged within a window "
        "for the Mean column). SE: paired standard error of the difference from "
        "absolute error across windows.\n",
    ]
    for metric, label in [
        ("ic", "IC (higher is better; 0 = random)"),
        (
            "decile_spread",
            "Decile spread: real 63-day return of the top 10% minus the "
            "bottom 10%, in percentage points (higher is better)",
        ),
        ("ic_pos_days", "Share of days with IC above 0, % (higher is better)"),
    ]:
        for name, wins in [
            ("Selection windows, Mar 2018 - Feb 2024", SELECT),
            ("Confirmation windows, Mar 2024 - now", CONFIRM),
        ]:
            wins = [w for w in wins if w in done]
            if wins:
                lines.append(f"## {label}: {name}\n")
                lines.append(table(r, wins, metric).round(3).to_markdown() + "\n")
    per = r.pivot_table(index="target", columns="window", values="ic", aggfunc="mean")
    per = per.reindex([k for k in NAMES if k in per.index])
    per.index = [NAMES[k] for k in per.index]
    lines.append("## IC by window (mean over models)\n")
    lines.append(per.round(3).to_markdown() + "\n")
    (OUT / "summary.md").write_text("\n".join(lines))
    r.to_csv(OUT / "target_sweep2.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
