"""Figures for the final report: split timeline, gaps, draws, three final tests, heatmap, IC by year, tenths, versions.
Set LOGISTIC = True to use the yes/no logistic-regression runs as the first model.
Run: .venv/bin/python scripts/report_figures.py -> results/figures/*.png and .pdf
"""

import functools
import glob
import json
import pathlib
import re
import sys

sys.path.insert(0, ".")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from splitstudy import data
from splitstudy.report_v2 import METHOD_NAMES
from splitstudy.report_v3 import _base
from splitstudy.splits import METHODS_V2

OUT = pathlib.Path("results/figures")
LOGISTIC = False  # True: the first model is yes/no logistic regression.
FIRST = "logit" if LOGISTIC else "linear"
FOUR = [FIRST, "mlp_s5", "transformer_s3", "peers"]
RUN = re.compile(
    r"w(\d+)_63d_(v3|v3b|v4|v4b)_(beat_spy|beat_styles|return|rresid)_(none|k8|compact|steady|allnew|all)(?:_|\.)"
)


@functools.cache
def runs():
    """One row per (version, window, news, draw, model, method) for the four models."""
    files = glob.glob("results/runs/w*_63d_v[34]*.jsonl") + glob.glob(
        "results/runs_splitseeds/w*_63d_v[34]*_split*.jsonl"
    )
    rows = []
    for f in files:
        m = RUN.search(f)
        if not m:
            continue
        window, ver, target, news = m.groups()
        # Early yes/no runs carry the v3 tag, so keep only each version's own target.
        if target not in (("beat_spy", "beat_styles") if ver.endswith("b") else ("return", "rresid")):
            continue
        s = re.search(r"_split(\d+)", f)
        for line in open(f):
            r = json.loads(line)
            base = _base(r["model"])
            if ver in ("v3b", "v4b"):
                if not LOGISTIC or base != "logreg":
                    continue
                base = "logit"
            elif base == "logreg":
                if LOGISTIC:
                    continue
                base = "linear"
            elif base not in FOUR:
                continue
            rows.append(dict(version=ver[:2], window=window, news=news, draw=int(s.group(1)) if s else 0,
                             base=base, method=r["method"], ic=r["ic_per_date"]))
    d = pd.DataFrame(rows).drop_duplicates(["version", "window", "news", "draw", "base", "method"], keep="last")
    key = ["version", "window", "news", "base"]
    act = d[(d.method == "actual") & (d.draw == 0)].set_index(key).ic
    e = d[d.method != "actual"].copy()
    e["actual"] = [act.get(k, np.nan) for k in zip(*(e[c] for c in key))]
    e["gap"] = e.ic - e.actual
    return d[d.method == "actual"], e.dropna(subset=["gap"])
COL = {
    "train": "#4C72B0",
    "dev": "#DD8452",
    "test": "#55A868",
    "unused": "#E5E5E5",
    "final": "#C44E52",
}
ORDER = [
    "random_rows",
    "random_months",
    "by_stock",
    "by_half_year",
    "purged_kfold",
    "cutoff_no_gap",
    "cutoff_gap",
    "expanding",
    "rolling_no_gap",
    "rolling_gap",
]
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
)


def save(fig, name):
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(OUT / f"{name}.{ext}", dpi=170, bbox_inches="tight", metadata=meta)
    plt.close(fig)


def split_timeline():
    panel = data.load_panel(extra=["fwd_ret_63d"])
    start = pd.Timestamp("2026-03-01")
    pool = data.pool_and_final(data.rows_for(panel, "63d", daily=False), "63d", start)[
        0
    ]
    pool = pool[pool.date >= "2021-04-01"].reset_index(drop=True)
    months = pd.period_range(pool.date.min(), "2026-08", freq="M")
    rows = []
    for name in ORDER:
        fn, kw = METHODS_V2[name]
        folds = fn(pool, "63d", start, **kw)
        folds = [folds] if isinstance(folds, tuple) else list(folds)
        for k, (tr, dv, te) in enumerate(folds):
            label = METHOD_NAMES[name] + (f", fold {k + 1}" if len(folds) > 1 else "")
            m = pool.date.dt.to_period("M")
            share = pd.DataFrame(
                {
                    "train": pd.Series(tr).groupby(m).mean(),
                    "dev": pd.Series(dv).groupby(m).mean(),
                    "test": pd.Series(te).groupby(m).mean(),
                }
            ).reindex(months)
            rows.append((label, share))
    fig, ax = plt.subplots(figsize=(11, 0.42 * (len(rows) + 2) + 1.2))
    for i, (label, share) in enumerate(rows):
        y = len(rows) - i
        for j, mo in enumerate(months):
            x = j
            if mo >= pd.Period("2026-03", "M"):
                ax.add_patch(
                    plt.Rectangle(
                        (x, y - 0.4), 1, 0.8, color=COL["final"], alpha=0.85, lw=0
                    )
                )
                continue
            s = share.loc[mo].fillna(0)
            bottom = y - 0.4
            for part in ("train", "dev", "test"):
                h = 0.8 * s[part]
                if h > 0:
                    ax.add_patch(
                        plt.Rectangle((x, bottom), 1, h, color=COL[part], lw=0)
                    )
                    bottom += h
            rest = y + 0.4 - bottom
            if rest > 1e-9:
                ax.add_patch(
                    plt.Rectangle((x, bottom), 1, rest, color=COL["unused"], lw=0)
                )
        ax.text(-1, y, label, ha="right", va="center", fontsize=9)
    years = [j for j, mo in enumerate(months) if mo.month == 1]
    ax.set_xticks([j + 0.5 for j in years], [str(months[j].year) for j in years])
    ax.set_xlim(0, len(months))
    ax.set_ylim(0.3, len(rows) + 0.9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    handles = [
        Patch(color=COL[k], label=v)
        for k, v in [
            ("train", "Training rows"),
            ("dev", "Dev (tuning) rows"),
            ("test", "Test rows (the estimate)"),
            ("unused", "Not used (gap / purge)"),
            ("final", "Final test: the real future (Mar-Aug 2026)"),
        ]
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.06),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    ax.set_title(
        "Which months each split method uses (v3; one example draw for the random methods)",
        fontsize=10.5,
    )
    save(fig, "fig_split_timeline")


def gap_table(version, news, window="2026"):
    """Mean gap per method over the four models, original draw (draw 0)."""
    e = runs()[1]
    e = e[(e.version == version) & (e.news == news) & (e.window == window) & (e.draw == 0)]
    return e.groupby("method").gap.mean()


def gaps():
    v3 = gap_table("v3", "all")
    v4 = gap_table("v4", "all")
    order = [m for m in ORDER if m in v3.index][::-1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    y = np.arange(len(order))
    ax.barh(
        y + 0.2,
        [v3[m] for m in order],
        0.38,
        label="v3 (63-day % return)",
        color="#4C72B0",
    )
    ax.barh(
        y - 0.2,
        [v4[m] for m in order],
        0.38,
        label="v4 (style-neutral target)",
        color="#8172B3",
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, [METHOD_NAMES[m] for m in order])
    ax.set_xlabel("Estimated IC minus real IC  (0 = perfect estimate)")
    lim = max(abs(v3).max(), abs(v4).max()) * 1.15
    ax.set_xlim(-lim, lim)
    ax.text(
        lim * 0.97,
        len(order) - 0.3,
        "too optimistic \u2192",
        ha="right",
        fontsize=9,
        color="#555",
    )
    ax.text(
        -lim * 0.97,
        len(order) - 0.3,
        "\u2190 too pessimistic",
        ha="left",
        fontsize=9,
        color="#555",
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title(
        "How far each split method's estimate landed from the real 2026 result\n(mean over four models; 8-K + all news inputs)",
        fontsize=10.5,
    )
    save(fig, "fig_gaps")


def draws():
    e = runs()[1]
    e = e[(e.version == "v3") & (e.window == "2026") & e.news.isin(["none", "all"])
          & e.base.isin([FIRST, "mlp_s5"])  # The models run with 20 draws.
          & e.method.isin(["random_rows", "random_months", "by_stock", "by_half_year", "purged_kfold"])]
    per = e.groupby(["method", "draw"]).gap.mean().reset_index()
    order = ["purged_kfold", "by_half_year", "by_stock", "random_months", "random_rows"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = per[per.method == m].gap.to_numpy()
        ax.scatter(
            i + rng.uniform(-0.12, 0.12, len(v)), v, s=28, alpha=0.8, color="#4C72B0"
        )
        ax.hlines(v.mean(), i - 0.25, i + 0.25, color="black", lw=2)
        # Bootstrap 95% interval of the mean over draws.
        boot = rng.choice(v, (20000, len(v))).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ax.errorbar(
            i + 0.3,
            v.mean(),
            yerr=[[v.mean() - lo], [hi - v.mean()]],
            fmt="none",
            ecolor="black",
            capsize=4,
            lw=1.5,
        )
    ax.axhline(0, color="#C44E52", lw=1, ls="--")
    ax.set_xticks(range(len(order)), [METHOD_NAMES[m] for m in order], fontsize=9)
    ax.set_ylabel("Estimated minus real IC")
    n = per.draw.nunique()
    ax.set_title(
        f"Each random draw gives a different estimate ({n} draws; dots = draws, bar = mean,\n"
        f"whisker = 95% interval of the mean). v3, 2026 test, {'logistic' if LOGISTIC else 'linear'} regression and MLP; price only and all news",
        fontsize=10,
    )
    save(fig, "fig_draws")
    return per


def three_tests_table():
    """Gaps on the three final tests, averaged over draws. Also written to three_tests_gaps.csv."""
    e = runs()[1]
    e = e[(e.version == "v3") & e.news.isin(["none", "all"])]
    per = e.groupby(["method", "window", "news", "base"]).gap.mean().reset_index()
    t = per.groupby(["method", "window"]).gap.mean().unstack().add_prefix("gap_")
    a = per.assign(a=per.gap.abs()).groupby(["method", "window"]).a.mean().unstack()
    t = t.join(a.add_prefix("absgap_"))
    t.to_csv("results/v3/three_tests_gaps.csv")
    return t


def gap_heatmap():
    """2026 gap per split method and input set, mean over the four models."""
    g = runs()[1]
    g = g[(g.version == "v3") & (g.window == "2026") & (g.draw == 0)]
    cols = ["none", "k8", "compact", "steady", "all"]
    names = ["price\nonly", "+ 8-K", "+ top 8", "+ steady\nnews", "+ all\nnews"]
    order = ["random_rows", "random_months", "by_stock", "by_half_year", "cutoff_no_gap",
             "cutoff_gap", "expanding", "rolling_no_gap", "rolling_gap", "purged_kfold"]
    a = g.pivot_table(index="method", columns="news", values="gap").reindex(index=order, columns=cols).to_numpy()
    lim = np.nanmax(np.abs(a))
    fig, ax = plt.subplots(figsize=(4.3, 2.8))  # Printed at about 0.6 of the text width.
    im = ax.imshow(a, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), x in np.ndenumerate(a):
        ax.text(j, i, f"{round(x, 3) + 0.0:+.3f}", ha="center", va="center", fontsize=8.5,
                color="white" if abs(x) > 0.6 * lim else "black")
    ax.set_yticks(range(len(order)), [METHOD_NAMES[m].replace(" (2 blocks)", "").replace(" (2 folds)", "") for m in order], fontsize=9)
    ax.set_xticks(range(len(cols)), names, fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(True)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=8)
    save(fig, "fig_gap_heatmap")


def three_tests():
    t = three_tests_table()
    order = t[[c for c in t if c.startswith("absgap_")]].mean(axis=1).sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors = {"2024": "#DD8452", "2025": "#C44E52", "2026": "#4C72B0"}
    for k, w in enumerate(("2024", "2025", "2026")):
        ax.scatter(t.loc[order, f"gap_{w}"], np.arange(len(order)) + (k - 1) * 0.18, s=46,
                   color=colors[w], label=f"Final test {w}" + (" (Mar-Aug)" if w == "2026" else f" (Mar {w}-Feb {int(w) + 1})"))
    ax.axvline(0, color="black", lw=0.8)
    labels = [f"{METHOD_NAMES[m]}  ({t.loc[m, [c for c in t if c.startswith('absgap_')]].mean():.3f})" for m in order]
    ax.set_yticks(np.arange(len(order)), labels, fontsize=9)
    ax.set_xlabel("Estimated minus real IC  (0 = perfect; random methods averaged over their draws)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title(f"Split methods on three different futures (v3; {'logistic' if LOGISTIC else 'linear'} regression, MLP, Transformer, peer model)\n"
                 "in brackets: average distance from the truth over the three tests (smaller is better)", fontsize=10.5)
    save(fig, "fig_three_tests")


def ic_by_year():
    fs = pd.DataFrame(
        [
            json.loads(l)
            for f in glob.glob("results/v3/feature_sweep/w*.jsonl")
            for l in open(f)
        ]
    )
    fs["target"] = fs.target.fillna("return")
    b = fs[(fs.inputs == "price") & (fs.target == "return")].drop_duplicates(
        ["window", "model"], keep="first"
    )
    t = b.pivot_table(index="window", columns="model", values="ic").sort_index()
    # The first model, from the second sweep, without recency weighting.
    lg = pd.DataFrame([json.loads(l) for f in glob.glob("results/v3/feature_sweep_v2/w*.jsonl") for l in open(f)])
    lg = lg[(lg.model == "logreg") & (lg.target == ("beat_spy" if LOGISTIC else "return"))
            & (lg.inputs == "price") & lg.halflife.isna()]
    t["first"] = lg.drop_duplicates("window", keep="last").set_index("window").ic
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t["first"], 0.4, label="Logistic regression" if LOGISTIC else "Linear regression", color="#4C72B0")
    ax.bar(x + 0.2, t["mlp"], 0.4, label="MLP", color="#DD8452")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, [f"{w}-{str(w + 1)[2:]}" if w < 2026 else "2026" for w in t.index])
    ax.set_ylabel("Real IC on that year's test")
    ax.legend(frameon=False)
    ax.set_title(
        "The same kind of model, tested on nine different years (March to March)\n"
        "trained on all earlier data from 2014; price and accounting inputs",
        fontsize=10.5,
    )
    save(fig, "fig_ic_by_year")
    return t


def tenths():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, w, title in zip(
        axes, ("2026", "2025"), ("Mar-Aug 2026 (the final test)", "Mar 2025-Feb 2026")
    ):
        d = pd.read_csv(f"results/v3/deciles_w{w}.csv").set_index("model")
        r = (
            d.loc[
                "Transformer, 8-K + all news", [f"tenth_{k}" for k in range(1, 11)]
            ].to_numpy()
            * 100
        )
        colors = [
            "#C44E52" if k == 0 else "#55A868" if k == 9 else "#8C8C8C"
            for k in range(10)
        ]
        ax.bar(range(1, 11), r, color=colors)
        ax.axhline(
            d.loc["Transformer, 8-K + all news", "all_stocks"] * 100,
            color="black",
            ls="--",
            lw=1,
            label="average stock",
        )
        ax.set_xticks(range(1, 11))
        ax.set_title(title, fontsize=10)
    fig.supxlabel(
        "Tenth of stocks by the model's prediction (1 = lowest, 10 = highest)",
        fontsize=10,
    )
    axes[0].set_ylabel("Average real 63-day return (%)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        "v3 Transformer (8-K + all news): did the stocks it liked actually do better?",
        fontsize=11,
    )
    save(fig, "fig_tenths")


def versions():
    """Transformer of each study version on the three final tests."""
    rows = [  # (label, 2024, 2025, 2026), NaN where a version has no run
        ("v2\n63-day return", 0.047, -0.050, 0.081),
        ("v3\n+ 8-K, all news", 0.107, -0.037, 0.121),
        ("v4\nstyle-neutral target", np.nan, -0.072, 0.082),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    x = np.arange(len(rows))
    for k, (w, color) in enumerate((("Mar 2024-Feb 2025", "#DD8452"), ("Mar 2025-Feb 2026", "#C44E52"), ("Mar-Aug 2026", "#4C72B0"))):
        ax.bar(x + (k - 1) * 0.27, [r[k + 1] for r in rows], 0.27, label=w, color=color)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylabel("Real IC of the Transformer")
    ax.legend(frameon=False, fontsize=9, title="Final test", title_fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title("The same model in each version, on three final tests\n"
                 "(v3, v4: 3 seeds averaged; v2: one run; v1 recorded only AUC; v4 not run on 2024)", fontsize=10.5)
    save(fig, "fig_versions")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split_timeline()
    gaps()
    per = draws()
    print(per.groupby("method").gap.agg(["mean", "min", "max", "count"]).round(3))
    print(ic_by_year().round(3))
    tenths()
    versions()
    three_tests()
    gap_heatmap()
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
