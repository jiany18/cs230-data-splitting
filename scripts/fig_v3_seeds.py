"""Plot each seed's real 2026 IC by model and input set (63-day % return).

.venv/bin/python scripts/fig_v3_seeds.py  -> results/v3/fig_v3_seeds.png and .pdf
"""

import glob
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V3 = pathlib.Path("results/v3")
SETS = {"base": "Price only", "k8": "+ 8-K", "all": "+ all news"}
MODELS = {
    "logreg": "Linear",
    "lgbm": "LightGBM",
    "mlp": "MLP",
    "transformer": "Transformer",
    "peers": "Peer model",
}


def load():
    rows = []
    for f in glob.glob(str(V3 / "news_seeds*.csv")):
        if "2014" in f:
            continue
        r = pd.read_csv(f)
        if "window" in r and (r.window.astype(str) != "2026").any():
            continue
        rows += r[["model", "inputs", "seed", "ic"]].to_dict("records")
    files = glob.glob("results/runs_seeds/w2026_63d_v3_return_*_seed*.jsonl")
    files += [
        f"results/runs/w2026_63d_v3_return_{n}_{m}.jsonl"
        for n in ("none", "k8", "all")
        for m in ("tf", "peers")
    ]
    for f in files:
        if not pathlib.Path(f).exists():
            continue
        for line in open(f):
            r = json.loads(line)
            if r["method"] != "actual":
                continue
            m = r["model"]
            news = (
                "all"
                if "newsall" in m
                else "k8"
                if "newsk8" in m
                else "base"
                if "news" not in m
                else None
            )
            if news is None:
                continue
            seed = int(m.split("_seed")[1].split("_")[0]) if "_seed" in m else 0
            rows.append(
                dict(model=m.split("_")[0], inputs=news, seed=seed, ic=r["ic_per_date"])
            )
    r = pd.DataFrame(rows).drop_duplicates(["model", "inputs", "seed"])
    return r[r.inputs.isin(SETS)]


def main():
    r = load()
    models = [m for m in MODELS if m in set(r.model)]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    width = 0.8 / len(SETS)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, (s, label) in enumerate(SETS.items()):
        labeled = False
        for i, m in enumerate(models):
            v = r[(r.model == m) & (r.inputs == s)].ic.to_numpy()
            if not len(v):
                continue
            x = i + (j - (len(SETS) - 1) / 2) * width
            ax.scatter(
                np.full(len(v), x),
                v,
                s=14,
                color=colors[j],
                alpha=0.7,
                label=None if labeled else label,
            )
            labeled = True
            ax.hlines(v.mean(), x - width * 0.4, x + width * 0.4, color=colors[j], lw=2)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(models)), [MODELS[m] for m in models], fontsize=8.5)
    ax.set_ylabel("Real IC, Mar-Nov 2026 test", fontsize=8.5)
    ax.set_title(
        "Each dot is one seed; bars are seed means (63-day % return)", fontsize=9.5
    )
    ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            V3 / f"fig_v3_seeds.{ext}",
            dpi=170,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    print(
        r.groupby(["model", "inputs"])
        .ic.agg(["mean", "min", "max", "count"])
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
