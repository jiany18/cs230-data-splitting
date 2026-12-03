"""Runs five seeds per input set to test whether the MLP's news gain is real (63-day return, 2026 test).
The MLP's IC moves about 0.01 between identical runs, so one run can't separate news from noise.
Usage: .venv/bin/python scripts/news_seeds.py --sets base k8 steady all compact -> results/v3/news_seeds.csv
"""

import argparse
import json
import os
import pathlib
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import pandas as pd
import torch

from splitstudy import data, metrics, models, task
from splitstudy.run_study import WINDOWS, actual
from news_followup import pick_compact

START = pd.Timestamp("2021-04-01")
NEW = ["lm", "kkx", "flsesg", "insider"]  # Loaded when their feature files exist.
H = "63d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sets", nargs="+", default=["base", "k8", "steady", "all", "compact"]
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model", default="mlp", choices=["mlp", "lgbm", "logreg"])
    ap.add_argument("--start", default="2021-04-01", help="first training date (2014 = all rows)")
    ap.add_argument("--window", default="2026")
    ap.add_argument("--target", default="return", choices=["return", "resid", "rresid"])
    ap.add_argument("--out", default="results/v3/news_seeds.csv")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    models.LGB_PARAMS["num_threads"] = args.threads
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    task.CLASSIFY, task.LOSS = False, "l1"
    y = f"fwd_ret_{H}"

    panel = data.load_panel(extra=[y], news="every")
    new = [m for m in NEW if all(os.path.exists(data.MORE_FILES[p]) for p in data.MORE_SETS[m])]
    # Load only the groups the requested sets use (all of them take about 15 GB).
    want = " ".join(args.sets)
    new = [m for m in new if m in want or "new" in want]
    load = [m for m in ("emb", "text") if m in want or (m == "text" and "evt" in want)]
    for more in load + new:
        extra = data.load_panel(more=more)
        cols = [c for c in extra.columns if c.startswith(data.MORE_SETS[more])]
        panel = panel.merge(extra[["ticker", "date"] + cols], on=["ticker", "date"], how="left")
    panel["resid"] = data.style_residual(panel, y)
    panel["rresid"] = data.rank_style_residual(panel, y)
    train_y = {"resid": "resid", "rresid": "rresid"}.get(args.target, y)
    # The MLP and linear model fill missing news with 0.5, which looks neutral, so flag it.
    flags = []
    for c in ["r_news_all_sent_21", "r_news_all_sent_63", "r_news_all_sent_126", "r_k8_days_since_earnings"]:
        flags.append("miss_" + c.removeprefix("r_"))  # Not r_*: kept out of the news sets.
        panel[flags[-1]] = panel[c].isna().astype("float32")
    base = [
        c
        for c in data.features(panel)
        if not c.startswith(
            ("r_k8_", "r_news_", "r_emb_") + sum((data.MORE_SETS[m] for m in ["text"] + new), ())
        )
    ]
    s, e = WINDOWS[args.window]
    s = pd.Timestamp(s)
    pool = data.pool_and_final(data.rows_for(panel, H, daily=False), H, s)[0]
    pool = pool[pool.date >= pd.Timestamp(args.start)].reset_index(drop=True)
    final = data.pool_and_final(
        data.rows_for(panel, H, daily=True), H, s, pd.Timestamp(e) if e else None
    )[1]
    sets = {"base": base}
    for name in ["k8", "steady", "all"]:
        sets[name] = base + [
            c for c in panel.columns if c.startswith(data.NEWS_SETS[name])
        ]
    sets["all_ind"] = sets["all"] + flags
    embs = [c for c in panel.columns if c.startswith("r_emb_")]
    sets["emb"] = base + embs
    sets["all_emb"] = sets["all"] + embs
    text = [c for c in panel.columns if c.startswith(data.MORE_SETS["text"])]
    sets["evt"] = base + [c for c in text if c.startswith("r_evt_")]
    sets["text"] = base + text
    sets["all_text"] = sets["all"] + text
    sets["all_text_emb"] = sets["all"] + text + embs
    cols = {m: [c for c in panel.columns if c.startswith(data.MORE_SETS[m])] for m in new}
    for m in new:  # Each new input group alone and on top of 8-K + all news.
        sets[m] = base + cols[m]
        sets[f"all_{m}"] = sets["all"] + cols[m]
    sets["all_newtext"] = sets["all"] + sum((cols[m] for m in new if m != "insider"), [])
    sets["all_new"] = sets["all"] + sum(cols.values(), [])
    if "compact" in args.sets or "compact_ind" in args.sets:
        news = [c for c in panel.columns if c.startswith(("r_k8_", "r_news_all_"))]
        sets["compact"] = base + pick_compact(pool, news)[0]
        sets["compact_ind"] = sets["compact"] + flags

    rows = []
    for seed in args.seeds:
        for name in args.sets:
            p = actual(pool, final, H, args.model, train_y, sets[name], s, params={"seed": seed})
            p = p[0]
            rec = dict(
                window=args.window,
                start=args.start,
                model=args.model,
                inputs=name,
                seed=seed,
                target=args.target,
                ic=round(float(metrics.per_date_ics(final, p, y).mean()), 5),
                ic_resid=round(float(metrics.per_date_ics(final, p, "resid").mean()), 5),
                ic_beyond=round(
                    float(metrics.per_date_ics_beyond(final, p, y, data.STYLES).mean()), 5
                ),
            )
            rows.append(rec)
            print(json.dumps(rec), flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    r = pd.DataFrame(rows)
    print(r.groupby("inputs").ic.agg(["mean", "std", "min", "max", "count"]).round(4))


if __name__ == "__main__":
    main()
