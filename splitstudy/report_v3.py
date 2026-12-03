"""Reports whether news and 8-K inputs help at 63 days and whether split-method rankings change.
Reads results/runs/*_v3_*.jsonl and writes results/v3/summary.md plus results/v3/v3_study.csv.
  .venv/bin/python -m splitstudy.report_v3
"""

import glob
import json
import pathlib
import re
import sys
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from splitstudy.report import _block_means
from splitstudy.report_v2 import METHOD_NAMES

RUNS = pathlib.Path("results/runs")
OUT = pathlib.Path("results/v3")
NEWS_NAMES = {
    "none": "Price only",
    "k8": "+ 8-K only",
    "compact": "+ top 8 news/8-K inputs",
    "steady": "+ 8-K + steady-publisher news",
    "all": "+ 8-K + all-publisher news",
    "allnew": "+ 8-K + all news + every new news and insider input",
}
TARGET_NAMES = {
    "beat_spy": "Beat SPY (binary)",
    "return": "63-day return, abs. error",
    "resid": "OLS style-neutral 63-day return (withdrawn)",
    "rresid": "Rank style-neutral target, scored on the 63-day return (v4)",
}
MODEL_NAMES = {
    "logreg": "Linear",
    "lgbm": "LightGBM",
    "mlp": "MLP",
    "mlp_s5": "MLP, 5 seeds",
    "lgbm_s5": "LightGBM, 5 seeds",
    "transformer_s3": "Transformer + peer avg, 3 seeds",
    "transformer": "Transformer + peer avg",
    "peers": "Transformer + peers",
}
TAG = re.compile(r"w(\d+)_63d_v[34]b?_(beat_spy|return|resid|rresid)_(none|k8|compact|steady|allnew|all)(?:_|\.)")
PATTERN = "*_v3_return_*"


def _base(label):
    """Model family from a run label, e.g. mlp_s5_l1_newsall_since2021 -> mlp_s5."""
    return re.match(r"(?:mlp|lgbm|transformer|lstm|cnn)_s\d+|[a-z]+", label).group(0)


def _single_where_seeded(have):
    """(target, news, model) keys of single-seed runs that have a seed-averaged twin."""
    seeded = {(t, n, re.sub(r"_s\d+$", "", b)) for t, n, b in have if re.search(r"_s\d+$", b)}
    return {k for k in have if k in seeded}


def _key(f):
    m = TAG.search(f)
    return m.groups() if m else None


def load():
    rows = []
    for f in glob.glob(str(RUNS / f"{PATTERN}.jsonl")):
        _, target, news = _key(f)
        for line in open(f):
            r = json.loads(line)
            r.update(target=target, news=news, base=_base(r["model"]))
            rows.append(r)
    r = pd.DataFrame(rows).drop_duplicates(
        ["window", "target", "news", "base", "method"], keep="last"
    )
    r["window"] = r.window.astype(str)
    return r


def per_date():
    frames = []
    for f in glob.glob(str(RUNS / f"{PATTERN}_per_date.parquet")):
        _, target, news = _key(f)
        d = pd.read_parquet(f).assign(target=target, news=news)
        d["base"] = d.model.map(_base)
        d["window"] = d.window.astype(str)
        frames.append(d)
    return pd.concat(frames) if frames else None


def news_effect(pd_, n_boot=10000):
    """Actual IC with news minus without, paired by date, 63-day block bootstrap."""
    act = (
        pd_[pd_.method == "actual"]
        .set_index(["target", "base", "window", "news", "date"])
        .ic
    )
    rows = []
    for (target, base), g in act.groupby(level=["target", "base"]):
        wide = g.droplevel(["target", "base"]).unstack("news")
        for news in ["k8", "compact", "steady", "all", "allnew"]:
            if news not in wide or "none" not in wide:
                continue
            diff = (wide[news] - wide["none"]).dropna()
            if diff.empty:
                continue
            rng = np.random.default_rng(
                [1, zlib.crc32(f"{target}/{base}/{news}".encode())]
            )
            # Blocks within each window, so no block spans two final tests.
            boots = np.mean(
                [
                    _block_means(d.sort_index().to_numpy(), 63, n_boot, rng)
                    for _, d in diff.groupby(level="window")
                ],
                axis=0,
            )
            rows.append(
                dict(
                    target=TARGET_NAMES[target],
                    model=MODEL_NAMES.get(base, base),
                    news=NEWS_NAMES[news],
                    ic_change=diff.groupby(level="window").mean().mean(),
                    lo=np.percentile(boots, 2.5),
                    hi=np.percentile(boots, 97.5),
                    better_dates=f"{(diff > 0).mean():.0%}",
                )
            )
    return pd.DataFrame(rows)


def _save(fig, name):
    """Save PNG and PDF, omitting the PDF creation date so reruns match."""
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(OUT / f"{name}.{ext}", dpi=170, metadata=meta)
    plt.close(fig)


def fig_actual(act):
    targets = [t for t in TARGET_NAMES if t in set(act.target)]
    fig, axes = plt.subplots(
        1, len(targets), figsize=(7.2 * len(targets), 4.2), squeeze=False
    )
    for ax, target in zip(axes[0], targets):
        g = act[act.target == target].pivot_table(
            index="base", columns="news", values="ic_per_date"
        )
        g = g.reindex([m for m in MODEL_NAMES if m in g.index])
        cols = [n for n in NEWS_NAMES if n in g.columns]
        w = 0.8 / len(cols)
        for i, n in enumerate(cols):
            x = np.arange(len(g)) + (i - (len(cols) - 1) / 2) * w
            ax.bar(x, g[n], w, label=NEWS_NAMES[n])
        short = {"Transformer + peer avg": "Transformer", "Transformer + peers": "Peer model"}
        labels = [short.get(MODEL_NAMES[m], MODEL_NAMES[m]).replace(", ", "\n") for m in g.index]
        ax.set_xticks(range(len(g)), labels, fontsize=8)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(TARGET_NAMES[target], fontsize=9.5)
        ax.set_ylabel("Actual IC, Mar-Nov 2026 test", fontsize=8.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save(fig, "fig_v3_actual_ic")


def fig_gaps(est):
    combos = [
        (t, n)
        for t in TARGET_NAMES
        for n in NEWS_NAMES
        if ((est.target == t) & (est.news == n)).any()
    ]
    v = est.pivot_table(
        index="method", columns=["target", "news"], values="gap", aggfunc="mean"
    )
    v = v.reindex(index=[m for m in METHOD_NAMES if m in v.index], columns=combos)
    a = v.to_numpy()
    lim = np.nanmax(np.abs(a))
    fig, ax = plt.subplots(figsize=(1.3 * len(combos) + 3.0, 4.6))
    im = ax.imshow(a, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for (i, j), x in np.ndenumerate(a):
        if np.isfinite(x):
            ax.text(
                j,
                i,
                f"{round(x, 3) + 0.0:+.3f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if abs(x) > 0.6 * lim else "black",
            )
    short_t = {"beat_spy": "Beat SPY", "return": "Return", "resid": "Style-neutral", "rresid": "v4"}
    short_n = {
        "none": "price only",
        "k8": "+ 8-K",
        "compact": "+ top 8",
        "steady": "+ steady news",
        "all": "+ all news",
        "allnew": "+ all new inputs",
    }
    ax.set_yticks(range(len(v.index)), [METHOD_NAMES[m] for m in v.index], fontsize=8)
    ax.set_xticks(
        range(len(combos)), [f"{short_t[t]}\n{short_n[n]}" for t, n in combos], fontsize=7.5
    )
    fig.colorbar(im, ax=ax, label="Estimated minus actual IC")
    ax.set_title("v3: IC gap per split method, mean over models", fontsize=9.5)
    fig.tight_layout()
    _save(fig, "fig_v3_gap_heatmap")


def main():
    global OUT, PATTERN
    if "--target" in sys.argv and sys.argv[sys.argv.index("--target") + 1] == "beat_spy":
        OUT, PATTERN = pathlib.Path("results/v3_beat_spy"), "*_v3b_beat_spy_*"
    if "--target" in sys.argv and sys.argv[sys.argv.index("--target") + 1] == "resid":
        OUT, PATTERN = pathlib.Path("results/v4_withdrawn"), "*_v3_resid_*"
    if "--target" in sys.argv and sys.argv[sys.argv.index("--target") + 1] == "rresid":
        OUT, PATTERN = pathlib.Path("results/v4"), "*_v4_rresid_*"
    OUT.mkdir(parents=True, exist_ok=True)
    r = load()
    r.to_csv(OUT / "v3_study.csv", index=False)
    act = r[r.method == "actual"]
    est = r[r.method != "actual"].merge(
        act[["window", "target", "news", "base", "ic_per_date"]],
        on=["window", "target", "news", "base"],
        suffixes=("", "_actual"),
    )
    est["gap"] = est.ic_per_date - est.ic_per_date_actual
    # Keep each model once (seed-averaged when present) and only those with every split method.
    keys = ["window", "target", "news", "base"]
    est = est[est.groupby(keys).method.transform("count") == len(METHOD_NAMES)]
    have = set(zip(est.target, est.news, est.base))
    drop = _single_where_seeded(have)
    est = est[[k not in drop for k in zip(est.target, est.news, est.base)]]
    # The same models in every input set, so the columns compare.
    common = set.intersection(*[set(g.base) for _, g in est.groupby(["target", "news"])])
    est = est[est.base.isin(common)]
    est.to_csv(OUT / "v3_gaps.csv", index=False)  # Read by scripts/final_comparison.py.
    title = "# v3: news and 8-K inputs, 63-day horizon"
    if PATTERN == "*_v3_resid_*":
        title = "# Withdrawn: OLS style-neutral target (its IC rewards a low-volatility tilt)"
    if PATTERN == "*_v4_rresid_*":
        title = "# v4: rank style-neutral target (v3 rows, inputs and splits)"
    lines = [
        title,
        "",
        "Generated by `splitstudy/report_v3.py`. Training rows from April 2021 on (when"
        " news coverage starts); split methods use v2's 6-month total tests; final"
        " test: Mar-Nov 2026."
        " IC = mean over test dates of the Spearman correlation between the prediction"
        " and the 63-day return; beat-SPY runs are scored by both AUC and IC.",
        "",
        "Runs: "
        + ", ".join(
            f"{t}/{n}: {g.window.nunique()} windows, {g.base.nunique()} models"
            for (t, n), g in act.groupby(["target", "news"])
        ),
        "",
        "## 1. Actual performance on the final tests (mean of windows)",
        "",
    ]
    for target, g in act.groupby("target"):
        lines += [f"### {TARGET_NAMES[target]}", ""]
        cols = ["ic_per_date"] + (["auc_per_date"] if target == "beat_spy" else [])
        cols += ["ic_raw"] if target == "resid" and "ic_raw" in g else []
        cols += ["ic_beyond"] if "ic_beyond" in g and g.ic_beyond.notna().any() else []
        for c in cols:
            t = g.pivot_table(index="news", columns="base", values=c, aggfunc="mean")
            t = t.reindex([n for n in NEWS_NAMES if n in t.index])
            t.index = [NEWS_NAMES[n] for n in t.index]
            t.columns = [MODEL_NAMES.get(m, m) for m in t.columns]
            what = {
                "ic_raw": "IC on the plain 63-day return",
                "ic_beyond": "skill beyond styles (style-neutralized prediction vs the return)",
            }.get(c, c.split("_")[0].upper())
            if target == "resid" and c == "ic_per_date":
                what = "stock-specific IC (vs the style-neutral return)"
            lines += [
                f"Mean actual {what}:",
                "",
                t.round(4).to_markdown(),
                "",
            ]
        t = g.pivot_table(
            index=["news", "base"], columns="window", values="ic_per_date"
        )
        lines += ["Actual IC by final test:", "", t.round(4).to_markdown(), ""]
    pdd = per_date()
    if pdd is not None and "ic" in pdd:
        eff = news_effect(pdd)
        if not eff.empty:
            lines += [
                "## 2. Change in actual IC from adding news (95% block-bootstrap interval)",
                "",
                eff.round(4).to_markdown(index=False),
                "",
            ]
    lines += [
        "## 3. Split methods: estimated minus actual IC",
        "",
        "Models with all ten split methods done; LightGBM and the MLP as 5-seed averages"
        " where available. Models per input set: "
        + ", ".join(
            f"{n}: {', '.join(sorted(g.base.unique()))}" for n, g in est.groupby("news")
        ),
        "",
    ]
    for target, g in est.groupby("target"):
        gap = g.pivot_table(
            index="method", columns="news", values="gap", aggfunc="mean"
        )
        absgap = g.assign(a=g.gap.abs()).pivot_table(
            index="method", columns="news", values="a", aggfunc="mean"
        )
        rank = absgap.rank()
        for t in (gap, absgap, rank):
            t.index = [METHOD_NAMES.get(m, m) for m in t.index]
        order = [n for n in NEWS_NAMES if n in gap.columns]
        lines += [
            f"### {TARGET_NAMES[target]}",
            "",
            "Mean gap (positive = the split method was too optimistic):",
            "",
            gap[order].round(4).to_markdown(),
            "",
            "Mean absolute gap, and rank (1 = closest to the real result):",
            "",
            absgap[order]
            .round(4)
            .join(rank[order].astype(int), rsuffix=" rank")
            .to_markdown(),
            "",
        ]
    have = set(zip(act.target, act.news, act.base))
    single = _single_where_seeded(have)
    fig_actual(act[[k not in single for k in zip(act.target, act.news, act.base)]])

    fig_gaps(est)
    lines += [
        "## Figures",
        "",
        "![Actual IC with and without news](fig_v3_actual_ic.png)",
        "",
        "![IC gap per split method](fig_v3_gap_heatmap.png)",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
