"""Trains on a volatility-scaled return, r / (daily vol x sqrt(63)), and scores the scaled and percent predictions.
  .venv/bin/python scripts/diagnose_v2_volscaled.py
Writes results/v2/diagnosis/volscaled.csv.
"""

import json
import sys

sys.path.insert(0, ".")
import numpy as np
import pandas as pd

from splitstudy import data, metrics, models, task
from splitstudy.run_study import WINDOWS, actual

H, R = "63d", "fwd_ret_63d"


def scale(df):
    g = df.groupby("date").vol_63d
    vol = df.vol_63d.fillna(g.transform("median")).clip(lower=g.transform("quantile", 0.01))
    return df.assign(vol_h=vol * np.sqrt(63), t_vs=df[R] / (vol * np.sqrt(63)))


def main():
    models.LGB_PARAMS["num_threads"] = 4
    task.CLASSIFY = False
    panel = data.load_panel(extra=[R, "vol_63d"])
    feats = data.features(panel)
    rows = []
    for w, (s, e) in WINDOWS.items():
        s = pd.Timestamp(s)
        pool = scale(data.pool_and_final(data.rows_for(panel, H, daily=False), H, s)[0])
        final = scale(data.pool_and_final(
            data.rows_for(panel, H, daily=True), H, s, pd.Timestamp(e) if e else None)[1])
        for m in ["logreg", "lgbm", "mlp"]:
            z, _, _ = actual(pool, final, H, m, "t_vs", feats, s)
            rows.append(dict(
                window=w, model=m,
                ic_scaled=metrics.per_date_ics(final, z, R).mean(),
                ic_percent=metrics.per_date_ics(final, z * final.vol_h.to_numpy(), R).mean(),
            ))
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}), flush=True)
    pd.DataFrame(rows).to_csv("results/v2/diagnosis/volscaled.csv", index=False)


if __name__ == "__main__":
    main()
