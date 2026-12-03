"""Pipeline checks: shuffled labels (~0.50), leakage canary (~0.95), MLP small-batch overfit (~1.0)."""

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from splitstudy import data, mlp, models
from splitstudy.splits import random_rows

H = "63d"
FINAL_START = pd.Timestamp("2026-03-01")


def main() -> None:
    panel = data.load_panel(extra=[f"fwd_ret_{H}"])
    feats = data.features(panel)
    y = f"y_{H}"
    pool = data.pool_and_final(data.rows_for(panel, H, daily=False), H, FINAL_START)[0]
    train, dev, test = random_rows(pool, H, FINAL_START)
    tr, te = pool[train | dev], pool[test]

    shuffled = tr.assign(**{y: np.random.default_rng(1).permutation(tr[y].to_numpy())})
    auc_shuffled = roc_auc_score(
        te[y], models.fit_predict("lgbm", shuffled, te, feats, y)
    )
    canary = feats + [f"fwd_ret_{H}"]
    auc_canary = roc_auc_score(te[y], models.fit_predict("lgbm", tr, te, canary, y))
    small = pool.sample(256, random_state=0)
    tiny = dict(
        mlp.MLP_PARAMS,
        dropout=0.0,
        lr=1e-2,
        batch_size=64,
        max_epochs=300,
        patience=300,
    )
    auc_small = roc_auc_score(
        small[y], mlp.fit_predict_mlp(small, small, small, feats, y, tiny)
    )

    result = {
        "horizon": H,
        "shuffled_labels_auc": round(auc_shuffled, 4),
        "leakage_canary_auc": round(auc_canary, 4),
        "mlp_small_batch_train_auc": round(auc_small, 4),
    }
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
