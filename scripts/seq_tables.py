"""Prints markdown tables for the 2024-2026 tests with all six models, including the CNN and LSTM.
Tables: actual IC per test and inputs, mean |gap| per split method and model, and model-picking Spearman and regret.
  .venv/bin/python scripts/seq_tables.py
"""

import glob
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, ".")
from splitstudy.report_v3 import _base  # noqa: E402

RUN = re.compile(r"w(202[456])_63d_v3_return_(none|all)(?:_[a-z0-9]+)?\.jsonl$")
MODELS = {
    "logreg": "Linear",
    "mlp_s5": "MLP",
    "transformer_s3": "Transformer",
    "cnn_s3": "CNN",
    "lstm_s3": "LSTM",
    "peers": "Peer model",
}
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
]


def load():
    rows = []
    for f in glob.glob("results/runs/w202[456]_63d_v3_return_*.jsonl"):
        m = RUN.search(f)
        if not m:
            continue
        for line in open(f):
            r = json.loads(line)
            base = _base(r["model"])
            if base in MODELS and (r["method"] == "actual" or r["method"] in METHODS):
                rows.append(
                    dict(
                        window=int(m.group(1)),
                        news=m.group(2),
                        model=MODELS[base],
                        method=r["method"],
                        ic=r["ic_per_date"],
                    )
                )
    d = pd.DataFrame(rows).drop_duplicates(
        ["window", "news", "model", "method"], keep="last"
    )
    act = d[d.method == "actual"].set_index(["window", "news", "model"]).ic
    e = d[d.method != "actual"].copy()
    e["actual"] = e.set_index(["window", "news", "model"]).index.map(act)
    e["gap"] = e.ic - e.actual
    return act, e.dropna(subset=["gap"])


def picking(e):
    out = []
    for (method, w, news), g in e.groupby(["method", "window", "news"]):
        if len(g) < 3:
            continue
        out.append(
            dict(
                method=method,
                rho=spearmanr(g.ic, g.actual).statistic,
                regret=g.actual.max() - g.actual.iloc[int(np.argmax(g.ic.to_numpy()))],
                picked=g.model.iloc[int(np.argmax(g.ic.to_numpy()))],
            )
        )
    p = pd.DataFrame(out)
    return (
        p.groupby("method")
        .agg(
            mean_rho=("rho", "mean"),
            mean_regret=("regret", "mean"),
            picks=("picked", lambda s: ", ".join(s)),
        )
        .reindex(METHODS)
    )


def main():
    act, e = load()
    print("## 1. Actual IC of the deployed model\n")
    print(
        act.unstack("model")
        .reindex(columns=list(MODELS.values()))
        .to_markdown(floatfmt=".3f"),
        "\n",
    )
    print("## 2. Mean |gap| per split method and model (tests x inputs)\n")
    t = e.assign(a=e.gap.abs()).pivot_table(
        index="method", columns="model", values="a", aggfunc="mean"
    )
    n = e.pivot_table(index="method", columns="model", values="gap", aggfunc="count")
    t = t.reindex(METHODS)[[c for c in MODELS.values() if c in t.columns]]
    print(t.to_markdown(floatfmt=".3f"))
    print("\ncases per cell:", n.reindex(METHODS).max().to_dict(), "\n")
    print("## 3. Picking the model (per test and inputs, across available models)\n")
    print(picking(e).to_markdown(floatfmt=".3f"), "\n")


if __name__ == "__main__":
    main()
