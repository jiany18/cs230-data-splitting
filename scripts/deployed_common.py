"""Shared helpers for the deployed-model IC figures: per-date ICs, block bootstrap, Newey-West and plot style."""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = pathlib.Path("results/deployed")
YEARS = list(range(2018, 2027))
BLOCK = 63  # Overlapping 63-day labels: neighboring days share most of their returns.
COMBOS = [  # (file key, label, color, line style)
    ("none_logreg", "Linear, price", "#4C72B0", "-"),
    ("k8_logreg", "Linear, price + 8-K", "#4C72B0", "--"),
    ("none_mlp", "MLP, price", "#C44E52", "-"),
    ("k8_mlp", "MLP, price + 8-K", "#C44E52", "--"),
]
LABEL = {k: n for k, n, *_ in COMBOS}
EPISODES = [  # Well-documented market episodes, shaded in the timeline figures.
    ("COVID crash", "2020-02-20", "2020-03-23"),
    ("2022 bear market", "2022-01-03", "2022-10-12"),
]


def nine_per_date():
    """Deployed model ('actual') daily IC from runs_nine: columns date, window, combo, ic."""
    rows = []
    for y in YEARS:
        for k, *_ in COMBOS:
            d = pd.read_parquet(
                f"results/runs_nine/w{y}_63d_nine_return_{k}_per_date.parquet"
            )
            d = d[d.method == "actual"][["date", "ic"]].assign(window=y, combo=k)
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def daily_test_per_date():
    """daily_test deployed models: columns date, window, variant (monthly|daily|dailycal), combo, ic."""
    rows = []
    for f in sorted(
        pathlib.Path("results/daily_test").glob("w*_63d_dt_*_per_date.parquet")
    ):
        _, _, _, variant, news, model, _, _ = f.stem.split("_")
        d = pd.read_parquet(f)
        rows.append(
            d[["date", "ic"]].assign(
                window=int(f.stem[1:5]), variant=variant, combo=f"{news}_{model}"
            )
        )
    return pd.concat(rows, ignore_index=True)


def nine_records():
    """The 'actual' run records of runs_nine: window, combo, ic, ic_beyond, mae."""
    rows = []
    for y in YEARS:
        for k, *_ in COMBOS:
            for line in open(f"results/runs_nine/w{y}_63d_nine_return_{k}.jsonl"):
                r = json.loads(line)
                if r["method"] == "actual":
                    rows.append(
                        dict(
                            window=y,
                            combo=k,
                            ic=r["ic_per_date"],
                            ic_beyond=r["ic_beyond"],
                            mae=r["mae"],
                        )
                    )
    return pd.DataFrame(rows)


def block_indices(n, rng, block=BLOCK, reps=2000):
    """Circular moving-block bootstrap: reps x n indices into a time-ordered series."""
    block = min(block, n)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(reps, -1)[:, :n]


def block_ci(x, block=BLOCK, reps=2000, seed=0):
    """Mean and 95% block-bootstrap interval of a time-ordered series."""
    x = np.asarray(x, float)
    idx = block_indices(len(x), np.random.default_rng(seed), block, reps)
    m = x[idx].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def newey_west_se(x, lags=BLOCK - 1):
    """Newey-West (Bartlett) standard error of the mean."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    lags = min(lags, n - 1)
    s = x @ x / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n
    return np.sqrt(max(s, 0) / n)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{name}.{ext}", dpi=170, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)
