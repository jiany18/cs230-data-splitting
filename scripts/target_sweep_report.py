"""Summarize scripts/target_sweep.py: mean IC per target, selection vs confirmation windows.

.venv/bin/python scripts/target_sweep_report.py
"""

import glob
import json
import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path("results/v2/target_sweep")
SELECT = list(range(2018, 2024))
CONFIRM = [2024, 2025, 2026]
NAMES = {
    "raw": "Raw return (v2 as first run)",
    "cap_-50_+100": "Capped at -50% / +100%",
    "winsor_day_1_99": "Winsorized at each day's 1% / 99%",
    "log_return": "Log return, log(1 + r)",
    "minus_day_mean": "Return minus the day's average",
    "zscore_day": "Z-score within each day",
    "zscore_day_clip3": "Z-score within each day, clipped at ±3",
    "rank_day": "Percentile rank within each day",
    "rankgauss_day": "Rank within each day, mapped to a normal curve",
    "huber_raw": "Raw return, Huber loss",
    "huber_zscore_day": "Z-score within each day, Huber loss",
    "median_l1_raw": "Raw return, absolute-error loss (median)",
    "beat_spy_v1": "Beat SPY, 0/1 (v1)",
}
MODELS = {"logreg": "Linear", "lgbm": "LightGBM", "mlp": "MLP"}


def main():
    rows = [json.loads(l) for f in glob.glob(str(OUT / "w*.jsonl")) for l in open(f)]
    r = pd.DataFrame(rows)
    const = r[r.model == "constant"].set_index("window").mae
    r = r[r.model != "constant"]
    r["period"] = np.where(r.window.isin(SELECT), "select", "confirm")
    lines = ["# Which training target predicts the 63-day return best?\n"]
    lines.append(
        f"Windows done: {[int(w) for w in sorted(r.window.unique())]}. Score: mean per-date IC "
        "(rank correlation of prediction and real return; 0 = no skill).\n"
    )
    for period, wins in [("select", SELECT), ("confirm", CONFIRM)]:
        s = r[r.period == period]
        if s.empty:
            continue
        t = s.pivot_table(index="target", columns="model", values="ic", aggfunc="mean")
        t = t.reindex([k for k in NAMES if k in t.index])[[m for m in MODELS if m in t]]
        t["Mean"] = t.mean(axis=1)
        # Paired standard error vs raw, across windows (models averaged per window).
        per_w = s.groupby(["target", "window"]).ic.mean().unstack()
        diff = per_w.sub(per_w.loc["raw"], axis=1)
        t["vs raw"] = diff.mean(axis=1)
        t["SE"] = diff.std(axis=1, ddof=1) / np.sqrt(diff.notna().sum(axis=1))
        t["Windows better than raw"] = (diff > 0).sum(axis=1).astype(
            str
        ) + f" of {diff.shape[1]}"
        t.index = [NAMES[k] for k in t.index]
        t = t.rename(columns=MODELS)
        title = (
            "Selection windows (Mar 2018 - Feb 2024)"
            if period == "select"
            else "Confirmation windows (the study's final tests, Mar 2024 - now)"
        )
        lines.append(f"## {title}\n")
        lines.append(t.round(4).to_markdown() + "\n")
    m = r[r.mae.notna()].pivot_table(
        index="target", columns="window", values="mae", aggfunc="mean"
    )
    m = m.reindex([k for k in NAMES if k in m.index])
    m.loc["constant"] = const.reindex(m.columns)
    m.index = [NAMES.get(k, "Constant (pool mean)") for k in m.index]
    lines.append("## MAE of percentage-output targets (mean over models), by window\n")
    lines.append(m.round(4).to_markdown() + "\n")
    per = r.pivot_table(index="target", columns="window", values="ic", aggfunc="mean")
    per = per.reindex([k for k in NAMES if k in per.index])
    per.index = [NAMES[k] for k in per.index]
    lines.append("## IC by window (mean over models)\n")
    lines.append(per.round(3).to_markdown() + "\n")
    (OUT / "summary.md").write_text("\n".join(lines))
    r.to_csv(OUT / "target_sweep.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
