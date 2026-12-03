"""Compares ranking losses for the 63-day return: an MLP with an IC loss, an MLP with pairwise loss, and XGBoost rank:pairwise.

  .venv/bin/python scripts/target_sweep4.py --windows 2019
Writes results/v2/target_sweep4/w{window}.jsonl.
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn

from splitstudy import data
from splitstudy.mlp import MLP, MLP_PARAMS

sys.path.insert(0, "scripts")
from target_sweep2 import scores  # noqa: E402

H, R = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v2/target_sweep4")
PAIRS_PER_DATE = 8192


def by_date(df):
    """Row positions of each date, in date order."""
    d = df.date.to_numpy()
    starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
    return [np.arange(s, e) for s, e in zip(starts, np.r_[starts[1:], len(d)])]


def daily_ic(df, p):
    s = pd.DataFrame({"date": df.date.to_numpy(), "p": p, "r": df[R].to_numpy()})
    return s.groupby("date").apply(lambda g: g.p.corr(g.r, method="spearman")).mean()


def fit_mlp_ranking(pool, final, feats, start, kind, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pool = pool.sort_values("date", kind="stable").reset_index(drop=True)
    d0 = start - pd.DateOffset(years=1)
    train = pool[(pool.date < d0) & (pool[f"end_{H}"] < d0)].reset_index(drop=True)
    dev = pool[pool.date >= d0].reset_index(drop=True)  # The pool's last year.
    x = torch.tensor(train[feats].fillna(0.5).to_numpy(np.float32))
    # The day's return rank, centered: the IC loss correlates scores with it.
    rank = train.groupby("date")[R].rank(pct=True).to_numpy(np.float32) - 0.5
    r = torch.from_numpy(rank)
    xd = torch.tensor(dev[feats].fillna(0.5).to_numpy(np.float32))
    xf = torch.tensor(final[feats].fillna(0.5).to_numpy(np.float32))
    model = MLP(len(feats), MLP_PARAMS["hidden"], MLP_PARAMS["dropout"])
    opt = torch.optim.Adam(
        model.parameters(), lr=MLP_PARAMS["lr"], weight_decay=MLP_PARAMS["weight_decay"]
    )
    bce = nn.BCEWithLogitsLoss()
    groups = by_date(train)
    best, state, bad = -2.0, None, 0
    for _ in range(MLP_PARAMS["max_epochs"]):
        model.train()
        for k in rng.permutation(len(groups)):
            idx = torch.from_numpy(groups[k])
            s, t = model(x[idx]), r[idx]
            if kind == "ic":
                s, t = s - s.mean(), t - t.mean()
                loss = -(s * t).sum() / (s.norm() * t.norm() + 1e-8)
            else:
                i = torch.randint(len(idx), (PAIRS_PER_DATE,))
                j = torch.randint(len(idx), (PAIRS_PER_DATE,))
                keep = t[i] != t[j]
                loss = bce((s[i] - s[j])[keep], (t[i] > t[j])[keep].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = daily_ic(dev, model(xd).numpy())
        if score > best:
            best, bad, state = (
                score,
                0,
                {k: v.clone() for k, v in model.state_dict().items()},
            )
        else:
            bad += 1
            if bad >= MLP_PARAMS["patience"]:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return model(xf).numpy()


def fit_xgb_pairwise(pool, final, feats, threads):
    pool = pool.sort_values("date", kind="stable").reset_index(drop=True)
    label = pool.groupby("date")[R].rank(pct=True).to_numpy()
    qid = pool.date.factorize()[0]
    # "mean" samples pairs across the whole day. The default ("topk") only uses pairs near the top.
    m = xgb.XGBRanker(
        objective="rank:pairwise",
        lambdarank_pair_method="mean",
        lambdarank_num_pair_per_sample=8,
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=threads,
    )
    m.fit(pool[feats], label, qid=qid)
    return m.predict(final[feats])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    panel = data.load_panel(extra=[R])
    feats = data.features(panel)
    month_end = data.rows_for(panel, H, daily=False)
    daily = data.rows_for(panel, H, daily=True)
    for w in args.windows:
        start, end = pd.Timestamp(f"{w}-03-01"), pd.Timestamp(f"{w + 1}-03-01")
        pool = data.pool_and_final(month_end, H, start)[0]
        final = data.pool_and_final(daily, H, start, end)[1]
        with open(OUT / f"w{w}.jsonl", "a") as log:
            for name, fit in [
                (
                    "mlp_ic_loss",
                    lambda: fit_mlp_ranking(pool, final, feats, start, "ic"),
                ),
                (
                    "mlp_pairwise",
                    lambda: fit_mlp_ranking(pool, final, feats, start, "pairwise"),
                ),
                (
                    "xgb_pairwise",
                    lambda: fit_xgb_pairwise(pool, final, feats, args.threads),
                ),
            ]:
                t0 = time.time()
                p = fit()
                rec = dict(
                    window=w,
                    model=name.split("_")[0],
                    target=name,
                    **{k: round(v, 5) for k, v in scores(final, p).items()},
                    seconds=round(time.time() - t0, 1),
                )
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()


if __name__ == "__main__":
    main()
