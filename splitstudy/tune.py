"""Random search over one model's settings, scored by mean dev AUC over the dev years 2019-2022.

  .venv/bin/python -m splitstudy.tune --model lgbm --horizon 63d --trials 30
  .venv/bin/python -m splitstudy.tune --collect  (writes results/tuned_params.json)
"""

import argparse
import json
import pathlib
import time

import numpy as np
import pandas as pd
from splitstudy import data, metrics, mlp, models, transformer
from splitstudy.sequences import MonthlyHistory
import torch

OUT = pathlib.Path("results/tuning")
PARAMS_FILE = pathlib.Path("results/tuned_params.json")
DEV_YEARS = [2019, 2020, 2021, 2022]
MODELS = ["logreg", "lgbm", "mlp", "transformer"]


def folds(rows, h):
    """(train, dev) per dev year: all earlier years, then that year, with the gap."""
    end = rows[f"end_{h}"]
    for year in DEV_YEARS:
        d0, d1 = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(
            f"{year + 1}-01-01"
        )
        train = rows[(rows.date < d0) & (end < d0)]
        dev = rows[(rows.date >= d0) & (rows.date < d1) & (end < d1)]
        yield train.reset_index(drop=True), dev.reset_index(drop=True)


def sample(model, rng) -> dict:
    """One random setting. Rates and penalties are drawn log-uniformly."""

    def logu(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    if model == "logreg":
        return {"C": logu(1e-4, 10)}
    if model == "lgbm":
        return {
            "learning_rate": logu(0.01, 0.1),
            "num_boost_round": int(rng.choice([100, 200, 300, 500, 800])),
            "num_leaves": int(rng.choice([7, 15, 31, 63, 127])),
            "min_data_in_leaf": int(rng.choice([100, 300, 1000, 3000, 10000])),
            "feature_fraction": float(rng.uniform(0.5, 1.0)),
            "bagging_fraction": float(rng.uniform(0.5, 1.0)),
            "lambda_l2": logu(1e-3, 10),
        }
    if model == "mlp":
        hidden = [[32], [64, 32], [128, 64], [256, 128], [128, 64, 32]]
        return {
            "hidden": hidden[rng.integers(len(hidden))],
            "dropout": float(rng.uniform(0.0, 0.5)),
            "lr": logu(1e-4, 3e-3),
            "weight_decay": logu(1e-6, 1e-3),
            "batch_size": int(rng.choice([256, 512, 1024, 2048])),
        }
    if model == "transformer":
        d = int(rng.choice([16, 32, 64]))
        return {
            "d_model": d,
            "heads": int(rng.choice([2, 4])),
            "layers": int(rng.choice([1, 2, 3])),
            "ff": d * int(rng.choice([2, 4])),
            "dropout": float(rng.uniform(0.0, 0.3)),
            "lr": logu(1e-4, 3e-3),
            "weight_decay": logu(1e-6, 1e-3),
            "batch_size": int(rng.choice([512, 1024, 2048])),
        }
    raise ValueError(model)


def dev_auc(model, params, train, dev, feats, y, seq=None) -> float:
    """Per-date AUC on dev of a model fit on train (neural models also stop on dev)."""
    if model in ("logreg", "lgbm"):
        p = models.fit_predict(model, train, dev, feats, y, params)
    elif model == "mlp":
        p = mlp.fit_predict_mlp(
            train, dev, dev, feats, y, {**mlp.MLP_PARAMS, **params}
        )
    else:
        p = transformer.fit_predict_transformer(
            seq["store"],
            train,
            seq["train"],
            dev,
            seq["dev"],
            dev,
            seq["dev"],
            feats,
            y,
            {**transformer.TF_PARAMS, **params},
        )
    return float(metrics.per_date_aucs(dev, p, y).mean())


def collect() -> None:
    """Writes the best trial per model and horizon to results/tuned_params.json."""
    best, lines = {}, []
    for f in sorted(OUT.glob("*.jsonl")):
        trials = [json.loads(line) for line in f.read_text().splitlines()]
        top = max(trials, key=lambda t: t["dev_auc"])
        default = next((t for t in trials if t["trial"] == -1), None)
        best.setdefault(top["model"], {})[top["horizon"]] = top["params"]
        lines.append(
            f"{top['model']:12s} {top['horizon']:5s} {len(trials):3d} trials; "
            f"default {default['dev_auc'] if default else float('nan'):.4f}, "
            f"best {top['dev_auc']:.4f} (trial {top['trial']}) {top['params']}"
        )
    PARAMS_FILE.write_text(json.dumps(best, indent=2) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--horizon", choices=data.HORIZONS)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    if args.collect:
        collect()
        return

    torch.set_num_threads(args.threads)
    models.LGB_PARAMS["num_threads"] = args.threads
    model, h, y = args.model, args.horizon, f"y_{args.horizon}"
    panel = data.load_panel()
    feats = data.features(panel)
    fold_data = []
    store = MonthlyHistory(panel, feats) if model == "transformer" else None
    for train, dev in folds(data.rows_for(panel, h, daily=False), h):
        seq = None
        if store is not None:  # Each row's monthly history, looked up once.
            seq = {
                "store": store,
                "train": store.history(train),
                "dev": store.history(dev),
            }
        fold_data.append((train, dev, seq))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{model}_{h}.jsonl"
    done = set()
    if path.exists():  # Resume: skip trials already logged.
        done = {
            json.loads(line)["trial"] for line in path.read_text().splitlines()
        }
    with open(path, "a") as log:
        for trial in range(-1, args.trials):  # Trial -1 is the fixed default.
            if trial in done:
                continue
            params = (
                {}
                if trial == -1
                else sample(model, np.random.default_rng(trial))
            )
            t = time.time()
            aucs = [
                dev_auc(model, params, train, dev, feats, y, seq)
                for train, dev, seq in fold_data
            ]
            rec = dict(
                model=model,
                horizon=h,
                trial=trial,
                dev_auc=round(float(np.mean(aucs)), 5),
                fold_aucs=[round(a, 5) for a in aucs],
                params=params,
                seconds=round(time.time() - t, 1),
            )
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
