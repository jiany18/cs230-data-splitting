"""Prints two numbers quoted in the report: the March 31, 2020 example and the compute time.

  .venv/bin/python scripts/report_extra_facts.py
"""

import glob
import json

import pandas as pd

# 1. Test year 2020, linear regression on the 27 price and accounting inputs (deployed model).
d = pd.read_parquet("results/deployed/preds/w2020_63d_nine_return_none_logreg_logreg_l1_preds.parquet")
g = d[d.date == pd.Timestamp("2020-03-31")].copy()
g["pct"] = g.prediction.rank(pct=True)
print("March 31, 2020: stocks", len(g), "IC %.3f" % g.prediction.rank().corr(g.fwd_ret_63d.rank()))
for t in ["WMT", "PG", "KO", "TSLA", "MRNA"]:
    r = g[g.ticker == t].iloc[0]
    print(f"  {t}: prediction percentile {r.pct:.3f}, next-63-day return {r.fwd_ret_63d:+.1%}")
q = pd.qcut(g.prediction, 5, labels=False)
print("  mean next-63-day return by prediction fifth (0 = lowest):", g.groupby(q).fwd_ret_63d.mean().round(3).to_dict())

# 2. Run time of the main study, summed over runs (CPU wall time per run).
rows = []
for f in glob.glob("results/runs_nine/*.jsonl") + glob.glob("results/runs_nine_seq/*.jsonl"):
    if "mpsens" in f:
        continue
    for line in open(f):
        if line.startswith("{"):
            rows.append(json.loads(line))
df = pd.DataFrame(rows)
fam = df.model.str.extract(r"(lstm|cnn|transformer|mlp|logreg)", expand=False)
print("hours by model:", (df.groupby(fam).seconds.sum() / 3600).round(1).to_dict(), "runs:", fam.value_counts().to_dict())
