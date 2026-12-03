"""Target sweep, round 2: demeaned targets, small-delta Huber, LightGBM ranking, multi-class bins and rank ensembles.
Scores each prediction by IC, share of days with IC > 0, and decile spread. Saves all predictions.
  .venv/bin/python scripts/target_sweep2.py --window 2019
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, ".")
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from torch import nn

from splitstudy import data, models, task
from splitstudy.run_study import actual

H, R = "63d", "fwd_ret_63d"
OUT = pathlib.Path("results/v2/target_sweep2")
PRED = pathlib.Path.home() / "scratch/cs230/sweep2_preds"
# name: (target column, loss, Huber delta, models)
ALL = ("logreg", "lgbm", "mlp")
TARGETS = {
    "raw_mse": ("t_raw", "mse", 1.0, ALL),
    "l1_raw": ("t_raw", "l1", 1.0, ALL),
    "huber_raw": ("t_raw", "huber", 1.0, ALL),
    "huber_raw_delta0.25": ("t_raw", "huber", 0.25, ("lgbm", "mlp")),
    "l1_minus_day_mean": ("t_demeaned", "l1", 1.0, ALL),
    "l1_minus_industry_mean": ("t_ind", "l1", 1.0, ALL),
    "rankgauss_day": ("t_rankgauss", "mse", 1.0, ALL),
    "beat_spy_v1": ("y_63d", "bce", 1.0, ALL),
}


# Multi-class bins for the 63-day return: [-100%, -70%), [-70%, -40%), ..., [+100%, inf).
EDGES = np.array([-1.0, -0.7, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.7, 1.0, np.inf])
K = len(EDGES) - 1


def add_targets(df):
    r = df[R]
    g = r.groupby(df.date)
    rank = g.rank()
    ind = r.groupby([df.date, df.famaindustry.fillna("none")])
    return df.assign(
        t_raw=r,
        t_demeaned=r - g.transform("mean"),
        t_ind=r - ind.transform("mean"),
        t_rankgauss=norm.ppf((rank - 0.5) / g.transform("count")),
        t_decile=np.minimum((10 * (rank - 1) / g.transform("count")).astype(int), 9),
        t_bin=np.digitize(r, EDGES[1:-1]),
    )


def multiclass(model, pool, final, feats, start):
    """(len(final), K) bin probabilities, and each bin's mean training return."""
    yb = pool.t_bin.to_numpy()
    means = np.array([pool[R][yb == k].mean() if (yb == k).any() else
                      (EDGES[k] + min(EDGES[k + 1], 2.0)) / 2 for k in range(K)])
    x, xf = pool[feats].fillna(0.5), final[feats].fillna(0.5)
    if model == "logreg":
        m = LogisticRegression(max_iter=1000).fit(x, yb)
        probs = np.zeros((len(final), K))
        probs[:, m.classes_] = m.predict_proba(xf)
        return probs, means
    if model == "lgbm":
        p = dict(models.LGB_PARAMS, objective="multiclass", num_class=K)
        b = lgb.train(p, lgb.Dataset(pool[feats], yb), num_boost_round=models.LGB_ROUNDS)
        return b.predict(final[feats]), means
    # MLP: same layers as the regression MLP with K outputs. Early stopping uses the dev year.
    torch.manual_seed(0)
    d0 = start - pd.DateOffset(years=1)
    tr = ((pool.date < d0) & (pool[f"end_{H}"] < d0)).to_numpy()
    dv = (pool.date >= d0).to_numpy()
    xt = torch.tensor(x.to_numpy(np.float32))
    yt = torch.tensor(yb, dtype=torch.long)
    c = torch.tensor(means, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(len(feats), 64), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, K))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.CrossEntropyLoss()
    itr = torch.from_numpy(np.flatnonzero(tr))
    best, state, bad = -2.0, None, 0
    for _ in range(30):
        net.train()
        for idx in itr[torch.randperm(len(itr))].split(1024):
            loss = loss_fn(net(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            ev = (torch.softmax(net(xt[dv]), 1) @ c).numpy()
        score = pd.Series(ev).corr(pd.Series(pool[R].to_numpy()[dv]), method="spearman")
        if score > best:
            best, bad, state = score, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(torch.tensor(xf.to_numpy(np.float32))), 1).numpy(), means


def from_probs(probs, means):
    """Expected return, median return (interpolated within its bin), P(return > 0)."""
    ev = probs @ means
    cdf = np.cumsum(probs, 1)
    k = np.minimum((cdf < 0.5).sum(1), K - 1)
    below = np.where(k > 0, cdf[np.arange(len(k)), np.maximum(k - 1, 0)], 0.0)
    frac = (0.5 - below) / np.maximum(probs[np.arange(len(k)), k], 1e-12)
    hi = np.minimum(EDGES[k + 1], 2.0)
    median = EDGES[k] + np.clip(frac, 0, 1) * (hi - EDGES[k])
    p_up = probs[:, EDGES[:-1] >= 0].sum(1)
    return ev, median, p_up


def xendcg(pool, final, feats):
    """LightGBM ranking objective: one query per date, relevance = return decile."""
    pool = pool.sort_values("date", kind="stable")
    p = {k: v for k, v in models.LGB_PARAMS.items()}
    p.update(objective="rank_xendcg")
    ds = lgb.Dataset(
        pool[feats],
        pool.t_decile.to_numpy(),
        group=pool.groupby("date", sort=True).size().to_numpy(),
    )
    return lgb.train(p, ds, num_boost_round=models.LGB_ROUNDS).predict(final[feats])


def scores(final, p):
    d = final[["date", R]].assign(p=p)
    rows = []
    for date, g in d.groupby("date"):
        k = max(1, len(g) // 10)
        o = g.sort_values("p")
        rows.append(
            (
                g.p.corr(g[R], method="spearman"),
                o[R].iloc[-k:].mean() - o[R].iloc[:k].mean(),
                o[R].iloc[-k:].mean() - g[R].mean(),
            )
        )
    a = np.array(rows)
    return dict(
        ic=float(np.nanmean(a[:, 0])),
        ic_pos_days=float(np.mean(a[:, 0] > 0)),
        decile_spread=float(np.mean(a[:, 1])),
        top_vs_avg=float(np.mean(a[:, 2])),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    models.LGB_PARAMS["num_threads"] = args.threads
    import torch

    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(f"{args.window}-03-01")
    end = pd.Timestamp(f"{args.window + 1}-03-01")
    panel = data.load_panel(extra=[R, "famaindustry"])
    feats = data.features(panel)
    pool = add_targets(
        data.pool_and_final(data.rows_for(panel, H, daily=False), H, start)[0]
    )
    final = data.pool_and_final(data.rows_for(panel, H, daily=True), H, start, end)[1]
    preds = final[["date", "ticker", R]].copy()
    log = open(OUT / f"w{args.window}.jsonl", "a")

    def record(model, target, p, t0):
        preds[f"{model}|{target}"] = np.asarray(p, dtype=np.float32)
        rec = dict(
            window=args.window,
            model=model,
            target=target,
            **{k: round(v, 5) for k, v in scores(final, p).items()},
            seconds=round(time.time() - t0, 1),
        )
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    for name, (col, loss, delta, ms) in TARGETS.items():
        for m in ms:
            t0 = time.time()
            task.CLASSIFY, task.LOSS, task.HUBER_DELTA = loss == "bce", loss, delta
            record(m, name, actual(pool, final, H, m, col, feats, start)[0], t0)
    t0 = time.time()
    record("lgbm", "xendcg_rank", xendcg(pool, final, feats), t0)

    def ens(cols):
        ranks = preds.groupby("date")[cols].rank(pct=True)
        return ranks.mean(axis=1).to_numpy()

    robust = ["l1_raw", "huber_raw", "rankgauss_day"]
    for name, cols in {
        "ens_3models_l1": [f"{m}|l1_raw" for m in ALL],
        "ens_lgbm_3targets": [f"lgbm|{t}" for t in robust],
        "ens_3models_3targets": [f"{m}|{t}" for m in ALL for t in robust],
        "ens_9_plus_xendcg": [f"{m}|{t}" for m in ALL for t in robust]
        + ["lgbm|xendcg_rank"],
    }.items():
        record("ensemble", name, ens(cols), time.time())
    preds.to_parquet(PRED / f"w{args.window}.parquet", index=False)
    for m in ALL:
        t0 = time.time()
        ev, median, p_up = from_probs(*multiclass(m, pool, final, feats, start))
        record(m, "multiclass_expected", ev, t0)
        record(m, "multiclass_median", median, t0)
        record(m, "multiclass_p_up", p_up, t0)
    preds.to_parquet(PRED / f"w{args.window}.parquet", index=False)


if __name__ == "__main__":
    main()
