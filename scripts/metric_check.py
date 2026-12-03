"""Compares each deployed model's MAE and MSE on the nine final tests with a constant median-return prediction.

  .venv/bin/python scripts/metric_check.py
"""

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from splitstudy import data  # noqa: E402

FILE = re.compile(r"w(\d{4})_63d_nine_return_(none|k8)_(logreg|mlp)\.jsonl$")


def deployed():
    rows = []
    for path in glob.glob("results/runs_nine/*.jsonl"):
        m = FILE.search(os.path.basename(path))
        if not m:
            continue
        for r in map(json.loads, open(path)):
            if r["method"] == "actual":
                rows.append(
                    dict(
                        window=int(m.group(1)),
                        news=m.group(2),
                        base=m.group(3),
                        ic=r["ic_per_date"],
                        mae=r["mae_per_date"],
                    )
                )
    return pd.DataFrame(rows).drop_duplicates(["window", "news", "base"], keep="last")


def main():
    dep = deployed()
    panel = data.load_panel(extra=["fwd_ret_63d"])
    rows = data.rows_for(panel, "63d", daily=True)
    out = []
    for y in sorted(dep.window.unique()):
        start = pd.Timestamp(f"{y}-03-01")
        pool = rows[rows.is_month_end & (rows.date < start) & (rows.end_63d < start)]
        final = rows[
            (rows.date >= start) & (rows.date < start + pd.DateOffset(years=1))
        ]
        c = pool.fwd_ret_63d.median()
        err = final.fwd_ret_63d - c
        by_day = pd.DataFrame(
            {"d": final.date.values, "a": err.abs().values, "s": (err**2).values}
        ).groupby("d")
        d = dep[dep.window == y]
        out.append(
            dict(
                year=y,
                model_ic=d.ic.mean(),
                model_mae=d.mae.mean(),
                constant_mae=by_day.a.mean().mean(),
                constant_rmse=np.sqrt(by_day.s.mean().mean()),
                return_sd=final.fwd_ret_63d.std(),
            )
        )
    t = pd.DataFrame(out).set_index("year")
    t["mae_saved"] = t.constant_mae - t.model_mae
    print(t.round(4).to_string())
    print(
        f"\nAcross years: SD of the models' MAE {t.model_mae.std():.4f}; mean MAE saved by the models over the "
        f"do-nothing prediction {t.mae_saved.mean():.4f} ({100 * (t.mae_saved / t.constant_mae).mean():.1f}%)."
    )
    spread = dep.groupby("window").mae.agg(lambda s: s.max() - s.min()).mean()
    print(
        f"MAE range across the 4 models in a year (mean over years): {spread:.4f}; "
        f"IC range across the 4 models in a year: {dep.groupby('window').ic.agg(lambda s: s.max() - s.min()).mean():.3f}"
    )
    print(
        f"Correlation across years of the models' MAE with the return SD: {t.model_mae.corr(t.return_sd):.2f}"
    )


if __name__ == "__main__":
    main()
