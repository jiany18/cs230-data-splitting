"""Checks the regenerated deployed models against runs_nine, with IC recomputed from the saved predictions.

  .venv/bin/python scripts/deployed_verify.py  (writes rerun_vs_runs_nine.csv)
"""

import json
import sys

import pandas as pd

sys.path.insert(0, "scripts")
import deployed_common as c  # noqa: E402
from deployed_portfolio import FILE, per_date_spearman  # noqa: E402


def actual_rec(path):
    for line in open(path):
        r = json.loads(line)
        if r["method"] == "actual":
            return r


def main():
    rows = []
    for y in c.YEARS:
        for k, label in FILE.items():
            a = actual_rec(f"results/runs_nine/w{y}_63d_nine_return_{k}.jsonl")
            b = actual_rec(f"results/deployed/rerun/w{y}_63d_nine_return_{k}.jsonl")
            p = pd.read_parquet(
                c.OUT / "preds" / f"w{y}_63d_nine_return_{k}_{label}_preds.parquet"
            )
            ic_p = per_date_spearman(p, "prediction", "fwd_ret_63d", ["date"]).mean()
            rows.append(
                dict(
                    window=y,
                    combo=k,
                    model_nine=a["model"],
                    model_rerun=b["model"],
                    ic_nine=a["ic_per_date"],
                    ic_rerun=b["ic_per_date"],
                    ic_from_preds=round(float(ic_p), 5),
                    beyond_nine=a["ic_beyond"],
                    beyond_rerun=b["ic_beyond"],
                    n_test=b["n_test"],
                )
            )
    t = pd.DataFrame(rows)
    t["diff"] = (t.ic_rerun - t.ic_nine).round(5)
    t.to_csv(c.OUT / "rerun_vs_runs_nine.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False))
    print(t.groupby("combo")["diff"].agg(["mean", lambda s: s.abs().max()]).round(5))
    print(
        "labels match:",
        bool((t.model_nine == t.model_rerun).all()),
        "| preds reproduce the logged IC:",
        bool(((t.ic_from_preds - t.ic_rerun).abs() < 1e-4).all()),
    )
    print(
        "mean IC over 9 years:",
        t.groupby("combo")[["ic_nine", "ic_rerun"]].mean().round(4).to_dict(),
    )


if __name__ == "__main__":
    main()
