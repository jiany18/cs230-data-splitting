"""Writes markdown tables from the news seed tests, follow-up variants and 5-seed split-study runs.

Run: .venv/bin/python scripts/v3_tables.py > results/v3/tables.md
"""

import glob
import json
import pathlib

import pandas as pd

V3 = pathlib.Path("results/v3")
RUNS = pathlib.Path("results/runs")
SETS = {
    "base": "Price only",
    "k8": "+ 8-K only",
    "compact": "+ top 8 news/8-K",
    "compact_ind": "+ top 8 + no-news flags",
    "steady": "+ 8-K + steady news",
    "all": "+ 8-K + all news",
    "all_ind": "+ 8-K + all news + no-news flags",
    "residual": "+ top 8, price part removed",
    "weekly": "+ top 8, weekly rows",
    "interactions": "+ top 8 x calm, x earnings",
}
MODELS = {"logreg": "Linear", "lgbm": "LightGBM", "mlp": "MLP"}


def seeds():
    files = sorted(glob.glob(str(V3 / "news_seeds*.csv")))
    if not files:
        return None
    r = pd.concat(pd.read_csv(f) for f in files).drop_duplicates(
        ["model", "inputs", "seed"]
    )
    t = r.groupby(["inputs", "model"]).ic.agg(["mean", "min", "max", "count"])
    t["cell"] = t.apply(
        lambda x: (
            f"{x['mean']:.3f} ({x['min']:.3f} to {x['max']:.3f}, n={int(x['count'])})"
        ),
        axis=1,
    )
    out = t.cell.unstack("model")
    out = out.reindex([s for s in SETS if s in out.index])
    out.index = [SETS[s] for s in out.index]
    out.columns = [MODELS.get(m, m) for m in out.columns]
    return out


def variants(window):
    pat = "news_followup_w2025_*.csv" if window == "2025" else "news_followup_*.csv"
    files = [
        f for f in glob.glob(str(V3 / pat)) if (window == "2025") == ("_w2025_" in f)
    ]
    if not files:
        return None
    r = pd.concat(pd.read_csv(f) for f in files)
    r = r[r.window.astype(str) == window].drop_duplicates(
        ["model", "variant"], keep="last"
    )
    t = r.pivot_table(index="variant", columns="model", values="ic")
    t = t.reindex([s for s in SETS if s in t.index])
    t.index = [SETS[s] for s in t.index]
    t.columns = [MODELS.get(m, m) for m in t.columns]
    return t


def seeded_study():
    rows = []
    for f in glob.glob(str(RUNS / "w2026_63d_v3_return_*_s5.jsonl")) + glob.glob(
        str(RUNS / "w2026_63d_v3_return_*_lgbm5.jsonl")
    ):
        news = f.split("_v3_return_")[1].split("_")[0]
        for line in open(f):
            r = json.loads(line)
            rows.append(
                dict(
                    news=news,
                    model=r["model"].split("_l1")[0],
                    method=r["method"],
                    ic=r["ic_per_date"],
                )
            )
    if not rows:
        return None
    r = pd.DataFrame(rows)
    act = r[r.method == "actual"].pivot_table(
        index="news", columns="model", values="ic"
    )
    names = {"none": "base"}
    act.index = [SETS[names.get(n, n)] for n in act.index]
    return act


def main():
    print("# v3 tables (63-day % return, Mar-Nov 2026 final test unless noted)\n")
    s = seeds()
    if s is not None:
        print("## Real IC over seeds: mean (min to max, number of seeds)\n")
        print(s.to_markdown() + "\n")
    for w, title in (
        ("2025", "Mar 2025-Feb 2026 test (choose here)"),
        ("2026", "Mar-Nov 2026 test (check here)"),
    ):
        v = variants(w)
        if v is not None:
            print(f"## News variants, one run each: {title}\n")
            print(v.round(4).to_markdown() + "\n")
    a = seeded_study()
    if a is not None:
        print(
            "## Seed-averaged models (5 seeds averaged into one prediction), real 2026 IC\n"
        )
        print(a.round(4).to_markdown() + "\n")


if __name__ == "__main__":
    main()
