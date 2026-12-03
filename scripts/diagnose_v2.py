"""Trains each target on the full pool and scores the final tests by per-date IC against the real 63-day return.

Targets: raw, winsorized, market-demeaned, daily percentile rank, and beat SPY.
Run: .venv/bin/python scripts/diagnose_v2.py
"""

import json
import pathlib
import sys

sys.path.insert(0, ".")
import numpy as np
import pandas as pd

from splitstudy import data, metrics, models, task
from splitstudy.run_study import WINDOWS, actual

OUT = pathlib.Path("results/v2/diagnosis")
H = "63d"
R = f"fwd_ret_{H}"


def add_targets(df, lo=None, hi=None):
    g = df.groupby("date")[R]
    df = df.assign(
        t_raw=df[R],
        t_demeaned=df[R] - g.transform("mean"),
        t_rank=g.rank(pct=True),
    )
    if lo is not None:
        df["t_winsor"] = df[R].clip(lo, hi)
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models.LGB_PARAMS["num_threads"] = 4
    panel = data.load_panel(extra=[R])
    feats = data.features(panel)
    month_end = add_targets(data.rows_for(panel, H, daily=False))
    daily = add_targets(data.rows_for(panel, H, daily=True))

    # How much of the return is the market-wide move that day? Inputs are
    # within-day ranks, so they carry no information about it.
    pool_all = month_end[month_end.date < "2026-03-01"]
    total = pool_all[R].var()
    market = pool_all.groupby("date")[R].transform("mean").var()
    err = (pool_all[R] - pool_all[R].mean()) ** 2
    top = np.sort(err.to_numpy())[::-1]
    facts = dict(
        var_total=total,
        share_market=market / total,
        share_top_0_1pct_rows=top[: len(top) // 1000].sum() / top.sum(),
        share_top_1pct_rows=top[: len(top) // 100].sum() / top.sum(),
    )

    rows, examples = [], {}
    targets = ["t_raw", "t_winsor", "t_demeaned", "t_rank", "y_63d"]
    for w, (s, e) in WINDOWS.items():
        s = pd.Timestamp(s)
        pool = data.pool_and_final(month_end, H, s)[0]
        lo, hi = pool[R].quantile([0.01, 0.99])
        pool = pool.assign(t_winsor=pool[R].clip(lo, hi))
        final = data.pool_and_final(daily, H, s, pd.Timestamp(e) if e else None)[1]
        final = final.assign(t_winsor=final[R].clip(lo, hi))
        for m in ["logreg", "lgbm", "mlp"]:
            for t in targets:
                task.CLASSIFY = t == "y_63d"
                p, _, _ = actual(pool, final, H, m, t, feats, s)
                ic = metrics.per_date_ics(final, p, R)
                fit = (
                    metrics.per_date_ics(
                        pool, models.fit_predict(m, pool, pool, feats, t), R
                    ).mean()
                    if m != "mlp"
                    else np.nan
                )
                rows.append(
                    dict(
                        window=w,
                        model=m,
                        target=t,
                        ic=ic.mean(),
                        train_ic=fit,
                        pred_sd=float(np.std(p)),
                    )
                )
                print(
                    json.dumps(
                        {
                            k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in rows[-1].items()
                        }
                    ),
                    flush=True,
                )
                if w == "2026" and m == "lgbm" and t in ("t_raw", "y_63d"):
                    examples[t] = final[["date", "ticker", R, "y_63d"]].assign(p=p)
    task.CLASSIFY = True
    pd.DataFrame(rows).to_csv(OUT / "targets.csv", index=False)
    ex = examples["t_raw"].rename(columns={"p": "pred_return"})
    ex["p_beat_spy"] = examples["y_63d"].p.to_numpy()
    ex.to_parquet(OUT / "examples_2026_lgbm.parquet", index=False)
    (OUT / "facts.json").write_text(json.dumps({k: float(v) for k, v in facts.items()}, indent=1))
    print(facts)


if __name__ == "__main__":
    main()
