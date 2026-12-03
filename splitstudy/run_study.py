"""Run the split study for one final-test window: estimated vs actual AUC per method.

Example:
  .venv/bin/python -m splitstudy.run_study --window 2026 --horizons 63d
"""

import argparse
import inspect
import json
import pathlib
import time

import numpy as np
import pandas as pd
import torch

from splitstudy import data, metrics, mlp, models, peers, task
from splitstudy.peer_model import PEER_PARAMS, PeerContext, fit_predict_peers
from splitstudy.pricepath import PP_PARAMS, PricePaths, fit_predict_pricepath
from splitstudy.sequences import HISTORY, MonthlyHistory
from splitstudy.splits import METHODS, METHODS_EXTRA, METHODS_V2
from splitstudy.transformer import TF_PARAMS, fit_predict_transformer

# Final-test windows: start and (exclusive) end. 2026 runs to the end of the data.
WINDOWS = {
    "2026": ("2026-03-01", None),
    **{str(y): (f"{y}-03-01", f"{y + 1}-03-01") for y in range(2018, 2026)},  # Yearly, March to March.
}


def estimate(
    pool, h, split, kwargs, model, y, feats, final_start, seq=None, params=None
):
    """Predictions for every test row of one method (all folds), and fold sizes."""
    params = params or {}
    folds = split(pool, h, final_start, **kwargs)
    folds = [folds] if isinstance(folds, tuple) else list(folds)
    p = np.full(len(pool), np.nan)
    n_train = n_dev = 0
    for train, dev, test in folds:
        train, dev, test = (np.asarray(m, dtype=bool) for m in (train, dev, test))
        n_train, n_dev = n_train + int(train.sum()), n_dev + int(dev.sum())
        if model == "mlp":
            p[test] = mlp.fit_predict_mlp(
                pool[train],
                pool[dev],
                pool[test],
                feats,
                y,
                {**mlp.MLP_PARAMS, **params},
            )
        elif model in ("transformer", "lstm", "cnn"):
            store, hist = seq["store"], seq["pool"]
            p[test] = fit_predict_transformer(
                store,
                pool[train],
                hist[train],
                pool[dev],
                hist[dev],
                pool[test],
                hist[test],
                feats,
                y,
                {**TF_PARAMS, "arch": model, **params},
            )
        elif model == "peers":
            g, labels = seq["g"], task.target(pool, y)
            p[test] = fit_predict_peers(
                seq["ctx"],
                g[train],
                labels[train],
                g[dev],
                labels[dev],
                seq["ctx"],
                g[test],
                {**PEER_PARAMS, **params},
            )
        elif model == "pricepath":
            p[test] = fit_predict_pricepath(
                seq["paths"], pool[train], pool[dev], pool[test], feats, y, {**PP_PARAMS, **params}
            )
        else:  # Baselines don't stop early, so dev joins training.
            p[test] = models.fit_predict(
                model, pool[train | dev], pool[test], feats, y, params
            )
    return p, len(folds), n_train, n_dev


def actual(pool, final, h, model, y, feats, final_start, seq=None, params=None):
    """The deployed model: the whole pool (neural models keep its last year as dev)."""
    params = params or {}
    if model in ("mlp", "transformer", "lstm", "cnn", "peers", "pricepath"):
        d0 = final_start - pd.DateOffset(years=1)
        train = np.asarray((pool.date < d0) & (pool[f"end_{h}"] < d0))
        dev = np.asarray(pool.date >= d0)
        if model == "pricepath":
            p = fit_predict_pricepath(
                seq["paths"], pool[train], pool[dev], final, feats, y, {**PP_PARAMS, **params}
            )
        elif model == "mlp":
            p = mlp.fit_predict_mlp(
                pool[train], pool[dev], final, feats, y, {**mlp.MLP_PARAMS, **params}
            )
        elif model in ("transformer", "lstm", "cnn"):
            p = fit_predict_transformer(
                seq["store"],
                pool[train],
                seq["pool"][train],
                pool[dev],
                seq["pool"][dev],
                final,
                seq["final"],
                feats,
                y,
                {**TF_PARAMS, "arch": model, **params},
            )
        else:
            g, labels = seq["g"], task.target(pool, y)
            p = fit_predict_peers(
                seq["ctx"],
                g[train],
                labels[train],
                g[dev],
                labels[dev],
                seq["ctx_final"],
                seq["g_final"],
                {**PEER_PARAMS, **params},
            )
        return p, int(train.sum()), int(dev.sum())
    return models.fit_predict(model, pool, final, feats, y, params), len(pool), 0


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--window", choices=list(WINDOWS), default="2026")
    ap.add_argument("--horizons", nargs="+", default=data.HORIZONS)
    ap.add_argument("--models", nargs="+", default=["logreg", "lgbm", "mlp"])
    ap.add_argument(
        "--methods", nargs="+", help="default: all of the target's methods; none: final test only"
    )
    ap.add_argument(
        "--seed", type=int, help="random seed for every model (logged as <model>_seed<N>)"
    )
    ap.add_argument(
        "--split-seed", type=int, default=0, help="seed of the random split methods' draws"
    )
    ap.add_argument(
        "--split-seeds",
        type=int,
        nargs="+",
        help="run the random methods once per seed in one process (records get split_seed);"
        " overrides --split-seed",
    )
    ap.add_argument(
        "--target",
        choices=["beat_spy", "beat_styles", "return", "resid", "rresid"],
        default="beat_spy",
        help="return (v2): predict the forward return, with ~6-month tests (METHODS_V2),"
        " scored by per-date IC and MAE; beat_styles: yes/no, did the stock beat what its"
        " styles predicted (rresid > 0), scored like beat_spy on the plain return",
    )
    ap.add_argument(
        "--loss",
        choices=["mse", "huber", "l1"],
        default="mse",
        help="return target only; huber models are logged as <model>_huber",
    )
    ap.add_argument(
        "--multiclass",
        choices=["fixed", "decile"],
        help="return target only: one-hot classes (13 return ranges, or the day's"
        " tenths); models are logged as <model>_mc<scheme>",
    )
    ap.add_argument(
        "--peer-avg",
        action="store_true",
        help="add the 20 peers' average inputs (models are logged as <model>_pavg)",
    )
    ap.add_argument(
        "--news",
        choices=["k8", "steady", "all", "compact"],
        help="add news and 8-K inputs (data.NEWS_SETS); models are logged as <model>_news<set>",
    )
    ap.add_argument(
        "--more",
        choices=list(data.MORE_SETS),
        help="add more inputs (data.MORE_SETS: text, emb, sue_mac...); logged as <model>_<set>",
    )
    ap.add_argument(
        "--industry", action="store_true", help="add industry as yes/no inputs (logged _ind)"
    )
    ap.add_argument(
        "--daily",
        action="store_true",
        help="train on every trading day, not month-ends: LightGBM weights each stock-month once,"
        " the MLP draws one day per stock-month each epoch (logged _daily)",
    )
    ap.add_argument(
        "--calendar",
        action="store_true",
        help="add raw (not ranked) per-date calendar inputs: weekday, position in the month and"
        " quarter, month of year (data.calendar_features; logged _cal)",
    )
    ap.add_argument(
        "--since", help="train only on pool rows dated on or after this date"
    )
    ap.add_argument(
        "--mlp-seeds",
        type=int,
        default=1,
        help="average the MLP over this many seeds (logged as mlp_s<N>)",
    )
    ap.add_argument(
        "--lgbm-seeds",
        type=int,
        default=1,
        help="average LightGBM over this many seeds (logged as lgbm_s<N>)",
    )
    ap.add_argument(
        "--path-data",
        default="data/processed/daily_returns.npz",
        help="price-path model input: daily_returns.npz (returns) or daily_paths.npz (return, volume,"
        " news, filings per day; logged _news)",
    )
    ap.add_argument(
        "--pp-seeds",
        type=int,
        default=1,
        help="average the price-path model over this many seeds (logged as pricepath_s<N>)",
    )
    ap.add_argument(
        "--tf-seeds",
        type=int,
        default=1,
        help="average the Transformer over this many seeds (logged as transformer_s<N>)",
    )
    ap.add_argument(
        "--split-set",
        choices=["v1", "v2"],
        help="split methods: v1 (default for beat_spy) or v2 (6-month tests; default for return)",
    )
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mlp-params", help='JSON overrides of the MLP settings, e.g. \'{"dropout": 0.4}\'')
    ap.add_argument("--linear-params", help='JSON overrides of the linear model, e.g. \'{"C": 0.1}\'')
    ap.add_argument("--tf-params", help='JSON overrides of the sequence models, e.g. \'{"d_model": 64}\'')
    ap.add_argument(
        "--insample",
        action="store_true",
        help="also log the deployed model's IC on training rows (ic_train), for learning curves",
    )
    ap.add_argument("--no-actual", action="store_true",
                    help="skip the deployed model (e.g. extra split draws reuse seed 0's)")
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--save-preds", metavar="DIR",
                    help="also write the deployed model's final-test predictions"
                    " (date, ticker, prediction, fwd_ret_<h>) to DIR/<tag>_<model>_preds.parquet")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    ap.add_argument(
        "--params",
        help="tuned settings (results/tuned_params.json); models are logged as <model>_tuned",
    )
    args = ap.parse_args()
    tuned = json.loads(pathlib.Path(args.params).read_text()) if args.params else None
    task.CLASSIFY = args.target in ("beat_spy", "beat_styles")
    task.LOSS = args.loss
    task.MULTICLASS = args.multiclass
    if args.multiclass and task.CLASSIFY:
        ap.error("--multiclass needs --target return")
    split_set = args.split_set or ("v1" if task.CLASSIFY else "v2")
    methods = METHODS if split_set == "v1" else {**METHODS_V2, **METHODS_EXTRA}
    default = METHODS if split_set == "v1" else METHODS_V2  # Extra methods only when named.
    args.methods = [] if args.methods == ["none"] else (args.methods or list(default))
    if args.peer_avg and "peers" in args.models:
        ap.error("--peer-avg is for the other models; the peer model attends to peers")

    torch.set_num_threads(args.threads)
    mlp.MLP_PARAMS["n_seeds"] = args.mlp_seeds
    if args.mlp_params:
        mlp.MLP_PARAMS.update(json.loads(args.mlp_params))
    if args.seed is not None:
        for p in (TF_PARAMS, PEER_PARAMS, mlp.MLP_PARAMS):
            p["seed"] = args.seed
        models.LGB_PARAMS["seed"] = args.seed
    models.LGB_SEEDS = args.lgbm_seeds
    TF_PARAMS["n_seeds"] = args.tf_seeds
    if args.tf_params:
        TF_PARAMS.update(json.loads(args.tf_params))
    if args.linear_params:
        models.LINEAR_C = json.loads(args.linear_params)["C"]
    PP_PARAMS["n_seeds"] = args.pp_seeds
    paths = PricePaths(args.path_data) if "pricepath" in args.models else None
    models.LGB_PARAMS["num_threads"] = args.threads
    start, end = WINDOWS[args.window]
    final_start = pd.Timestamp(start)
    final_end = pd.Timestamp(end) if end else None
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"w{args.window}_{'-'.join(args.horizons)}{args.tag}"

    panel = data.load_panel(
        extra=[f"fwd_ret_{h}" for h in args.horizons] + (["famaindustry"] if args.industry else []),
        news=args.news,
        more=args.more,
    )
    if args.calendar:  # Raw per-date values: a daily rank would make them all 0.5.
        panel = panel.merge(data.calendar_features(panel.date), on="date", how="left")
    feats = data.features(panel)
    if args.industry:  # One yes/no input per industry, named r_ind_* so models pick them up.
        dummies = pd.get_dummies(panel.famaindustry, prefix="r_ind", dtype="float32")
        panel = pd.concat([panel.drop(columns="famaindustry"), dummies], axis=1)
        feats = data.features(panel)
    if args.peer_avg:
        panel, extra = peers.with_peer_averages(panel, feats)
        feats = feats + extra
    sequential = {"transformer", "lstm", "cnn", "peers"} & set(args.models)
    store = MonthlyHistory(panel, feats) if sequential else None
    peer_table = peers.load() if "peers" in args.models else None
    per_date = []
    with open(out / f"{tag}.jsonl", "a") as log:
        for h in args.horizons:
            y = f"y_{h}" if task.CLASSIFY else f"fwd_ret_{h}"
            if args.target == "resid":  # The return left after the style ranks' part.
                y = f"resid_{h}"
                if y not in panel:
                    panel[y] = data.style_residual(panel, f"fwd_ret_{h}")
            elif args.target in ("rresid", "beat_styles"):  # Same from the return's daily normal scores.
                y = f"rresid_{h}"
                if y not in panel:
                    panel[y] = data.rank_style_residual(panel, f"fwd_ret_{h}")
                if args.target == "beat_styles":  # Yes/no: beat what its styles predicted.
                    r = panel.pop(y)
                    y = f"beat_styles_{h}"
                    panel[y] = (r > 0).astype("float32").where(r.notna())
            pool = data.pool_and_final(
                data.rows_for(panel, h, daily=args.daily), h, final_start
            )[0]
            if args.since:
                pool = pool[pool.date >= pd.Timestamp(args.since)].reset_index(
                    drop=True
                )
            final = data.pool_and_final(
                data.rows_for(panel, h, daily=True), h, final_start, final_end
            )[1]
            seq = None
            if store is not None:  # Each row's monthly history, looked up once.
                seq = {
                    "store": store,
                    "pool": store.history(pool),
                    "final": store.history(final),
                }
            if paths is not None:  # Each row's last 800 daily returns, read per batch.
                seq = {**(seq or {}), "paths": paths}
            if peer_table is not None:  # Every stock on each date, as peer context.
                ctx = PeerContext(panel, pool.date.unique(), store, peer_table, feats)
                ctx_final = PeerContext(
                    panel, final.date.unique(), store, peer_table, feats
                )
                seq.update(
                    ctx=ctx,
                    g=ctx.locate(pool),
                    ctx_final=ctx_final,
                    g_final=ctx_final.locate(final),
                )
            for model in args.models:
                params = tuned[model][h] if tuned else None
                if args.daily:  # Neighboring days are near copies: count each stock-month once.
                    params = {**(params or {}), **{
                        "lgbm": {"weight_per_month": True, "min_data_in_leaf": 21000},
                        "mlp": {"one_per_month": True},
                    }.get(model, {})} or None
                label = f"{model}_tuned" if tuned else model
                label += f"_s{args.mlp_seeds}" if model == "mlp" and args.mlp_seeds > 1 else ""
                label += f"_s{args.lgbm_seeds}" if model == "lgbm" and args.lgbm_seeds > 1 else ""
                label += f"_s{args.tf_seeds}" if model in ("transformer", "lstm", "cnn") and args.tf_seeds > 1 else ""
                label += f"_s{args.pp_seeds}" if model == "pricepath" and args.pp_seeds > 1 else ""
                label += "_news" if model == "pricepath" and "daily_paths" in args.path_data else ""
                label += f"_seed{args.seed}" if args.seed is not None else ""
                label += "_pavg" if args.peer_avg else ""
                label += "" if args.loss == "mse" else f"_{args.loss}"
                label += f"_mc{args.multiclass}" if args.multiclass else ""
                label += f"_news{args.news}" if args.news else ""
                label += f"_{args.more}" if args.more else ""
                label += "_ind" if args.industry else ""
                label += "_daily" if args.daily else ""
                label += "_cal" if args.calendar else ""
                label += f"_hist{HISTORY + 1}" if HISTORY != 23 and model in ("transformer", "lstm", "cnn", "peers") else ""
                label += "_since" + args.since[:4] if args.since else ""
                seeds = args.split_seeds or [args.split_seed]
                runs = [] if args.no_actual else [("actual", None)]
                for name in args.methods:  # Non-random methods run once.
                    split, kwargs = methods[name]
                    random = "seed" in inspect.signature(split).parameters and not kwargs.get("every")
                    runs += [(name, s) for s in seeds] if random else [(name, seeds[0])]
                for name, split_seed in runs:
                    t = time.time()
                    ic_train = None
                    if name == "actual":
                        scored_in = None
                        target_rows = final
                        if args.insample and seq is None:  # Score training rows too (in-sample IC).
                            d0 = final_start - pd.DateOffset(years=1)
                            fit_rows = pool[pool.date < d0]
                            scored_in = fit_rows.sample(min(len(fit_rows), 60000), random_state=0)
                            target_rows = pd.concat([final, scored_in], ignore_index=True)
                        p, n_train, n_dev = actual(
                            pool, target_rows, h, model, y, feats, final_start, seq, params
                        )
                        if scored_in is not None:
                            p_in, p = p[len(final):], p[: len(final)]
                            ic_train = round(float(metrics.per_date_ics(
                                scored_in.reset_index(drop=True), p_in, f"fwd_ret_{h}").mean()), 5)
                        scored, n_folds = final, 1
                        if args.save_preds:
                            d = pathlib.Path(args.save_preds)
                            d.mkdir(parents=True, exist_ok=True)
                            final[["date", "ticker", f"fwd_ret_{h}"]].assign(
                                prediction=np.asarray(p, dtype="float32")
                            ).to_parquet(d / f"{tag}_{label}_preds.parquet", index=False)
                    else:
                        split, kwargs = methods[name]
                        if "seed" in inspect.signature(split).parameters:
                            kwargs = {**kwargs, "seed": split_seed}
                        p, n_folds, n_train, n_dev = estimate(
                            pool,
                            h,
                            split,
                            kwargs,
                            model,
                            y,
                            feats,
                            final_start,
                            seq,
                            params,
                        )
                        tested = ~np.isnan(p)
                        scored, p = pool[tested], p[tested]
                    rec = dict(window=args.window, horizon=h, model=label, method=name)
                    if args.split_seeds and name != "actual":
                        rec["split_seed"] = split_seed
                    if ic_train is not None:
                        rec["ic_train"] = ic_train
                    if task.CLASSIFY:
                        aucs = metrics.per_date_aucs(scored, p, y)
                        ics = metrics.per_date_ics(scored, p, f"fwd_ret_{h}")
                        scores = pd.concat([aucs, ics], axis=1)
                        rec.update(
                            auc_per_date=round(float(aucs.mean()), 5),
                            auc_pooled=round(
                                float(metrics.auc_pooled(scored, p, y)), 5
                            ),
                            ic_per_date=round(float(ics.mean()), 5),
                            ic_beyond=round(float(metrics.per_date_ics_beyond(
                                scored, p, f"fwd_ret_{h}", data.STYLES).mean()), 5),
                        )
                    else:
                        ret = f"fwd_ret_{h}"
                        # rresid is scored on the plain return, as v1-v3, so gaps compare.
                        ics = metrics.per_date_ics(scored, p, ret if args.target == "rresid" else y)
                        maes = metrics.per_date_maes(scored, p, y)
                        rec["ic_beyond"] = round(
                            float(metrics.per_date_ics_beyond(scored, p, ret, data.STYLES).mean()), 5
                        )
                        if args.target == "resid":  # Also against the real return.
                            rec["ic_raw"] = round(
                                float(metrics.per_date_ics(scored, p, f"fwd_ret_{h}").mean()), 5
                            )
                        scores = pd.concat([ics, maes], axis=1)
                        pct = (
                            task.MULTICLASS != "decile"
                        )  # The expected tenth isn't a %.
                        rec.update(
                            target=args.target,
                            ic_per_date=round(float(ics.mean()), 5),
                            mae=(
                                round(float(np.abs(scored[y].to_numpy() - p).mean()), 5)
                                if pct
                                else None
                            ),
                            mae_per_date=round(float(maes.mean()), 5) if pct else None,
                            pred_sd=round(float(np.std(p)), 5),
                        )
                    rec.update(
                        n_dates=len(scores),
                        n_test=len(scored),
                        n_train=n_train,
                        n_dev=n_dev,
                        n_folds=n_folds,
                        seconds=round(time.time() - t, 1),
                    )
                    print(json.dumps(rec), flush=True)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    per_date.append(
                        scores.rename_axis("date")
                        .reset_index()
                        .assign(window=args.window, horizon=h, model=label, method=name,
                                **({"split_seed": rec.get("split_seed", -1)} if args.split_seeds else {}))
                    )
                    # Saved after every method, so a crash keeps what finished.
                    pd.concat(per_date).to_parquet(
                        out / f"{tag}_per_date.parquet", index=False
                    )


if __name__ == "__main__":
    main()
