"""Do the news and 8-K inputs help? Trains on rows from 2021-04-01 on with the input sets base, k8, steady and all.

  .venv/bin/python scripts/news_experiment.py --horizons 63d 1d
Writes per-date IC and AUC of the final test to results/v2/news_experiment.csv.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, ".")
import pandas as pd

from splitstudy import data, metrics, models, task
from splitstudy.run_study import WINDOWS, actual

START = pd.Timestamp("2021-04-01")
OUT = pathlib.Path("results/v2/news_experiment.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", default=["63d", "1d"])
    ap.add_argument("--models", nargs="+", default=["logreg", "lgbm", "mlp"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--windows", nargs="+", default=["2026"], help="final tests (run_study.WINDOWS)")
    args = ap.parse_args()
    models.LGB_PARAMS["num_threads"] = args.threads
    panel = data.load_panel(extra=[f"fwd_ret_{h}" for h in args.horizons], news="every")
    base = [c for c in data.features(panel) if not c.startswith(("r_k8_", "r_news_"))]
    sets = {"base": base}
    for name in ["k8", "steady", "all"]:
        sets[name] = base + [c for c in panel.columns if c.startswith(data.NEWS_SETS[name])]
    print({k: len(v) for k, v in sets.items()}, flush=True)
    rows = []
    for h in args.horizons:
        me = data.rows_for(panel, h, daily=False)
        dl = data.rows_for(panel, h, daily=True)
        for w in args.windows:
            s, e = WINDOWS[w]
            s = pd.Timestamp(s)
            pool = data.pool_and_final(me, h, s)[0]
            pool = pool[pool.date >= START].reset_index(drop=True)
            final = data.pool_and_final(dl, h, s, pd.Timestamp(e) if e else None)[1]
            for target in ["beat_spy", "return_abs_error"]:
                task.CLASSIFY = target == "beat_spy"
                task.LOSS = "mse" if task.CLASSIFY else "l1"
                y = f"y_{h}" if task.CLASSIFY else f"fwd_ret_{h}"
                for m in args.models:
                    for name, feats in sets.items():
                        p = actual(pool, final, h, m, y, feats, s)[0]
                        rec = dict(
                            horizon=h,
                            window=w,
                            target=target,
                            model=m,
                            inputs=name,
                            n_inputs=len(feats),
                            ic=round(
                                float(
                                    metrics.per_date_ics(
                                        final, p, f"fwd_ret_{h}"
                                    ).mean()
                                ),
                                5,
                            ),
                            auc=round(
                                float(metrics.per_date_aucs(final, p, f"y_{h}").mean()),
                                5,
                            ),
                            train_rows=len(pool),
                        )
                        rows.append(rec)
                        print(json.dumps(rec), flush=True)
                        pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
