"""v2 report: does predicting the 63-day return work, and how do split methods' estimates compare?

  .venv/bin/python -m splitstudy.report_v2
Reads results/runs/*_ret*.jsonl and writes tables, bootstrap intervals and a gap heatmap to results/v2/.
"""

import glob
import json
import pathlib
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from splitstudy import data
from splitstudy.report import _block_means, _save
from splitstudy.run_study import WINDOWS

RUNS = pathlib.Path("results/runs")
OUT = pathlib.Path("results/v2")
H = "63d"
METHOD_NAMES = {
    "random_rows": "Random rows",
    "random_months": "Random months",
    "by_stock": "By stock",
    "by_half_year": "By half-year",
    "cutoff_no_gap": "Cutoff, no gap",
    "cutoff_gap": "Cutoff, gap",
    "expanding": "Expanding (2 folds)",
    "rolling_no_gap": "Rolling, no gap",
    "rolling_gap": "Rolling, gap",
    "purged_kfold": "Purged k-fold (2 blocks)",
}
MODEL_NAMES = {
    "logreg": "Ridge",
    "logreg_pavg": "Ridge + peer avg",
    "lgbm": "LightGBM",
    "lgbm_pavg": "LightGBM + peer avg",
    "mlp": "MLP",
    "mlp_pavg": "MLP + peer avg",
    "transformer_pavg": "Transformer + peer avg",
    "peers": "Transformer + peers",
    "logreg_huber": "Huber linear",
    "lgbm_huber": "LightGBM, Huber",
    "mlp_huber": "MLP, Huber",
    "transformer_pavg_huber": "Transformer + peer avg, Huber",
    "peers_huber": "Transformer + peers, Huber",
    "logreg_l1": "Linear, abs. error",
    "lgbm_l1": "LightGBM, abs. error",
    "mlp_l1": "MLP, abs. error",
    "transformer_pavg_l1": "Transformer + peer avg, abs. error",
    "peers_l1": "Transformer + peers, abs. error",
    "logreg_mcfixed": "Linear, multi-class %",
    "lgbm_mcfixed": "LightGBM, multi-class %",
    "mlp_mcfixed": "MLP, multi-class %",
    "transformer_pavg_mcfixed": "Transformer + peer avg, multi-class %",
    "peers_mcfixed": "Transformer + peers, multi-class %",
    "logreg_mcdecile": "Linear, multi-class tenths",
    "lgbm_mcdecile": "LightGBM, multi-class tenths",
    "mlp_mcdecile": "MLP, multi-class tenths",
    "transformer_pavg_mcdecile": "Transformer + peer avg, multi-class tenths",
    "peers_mcdecile": "Transformer + peers, multi-class tenths",
}


def load():
    rows = [
        json.loads(line)
        for f in glob.glob(str(RUNS / "*_ret*.jsonl"))
        if "_v3_" not in f
        for line in open(f)
    ]
    r = pd.DataFrame(rows).drop_duplicates(["window", "model", "method"], keep="last")
    r["window"] = r.window.astype(str)
    return r


def constant_baseline():
    """MAE of predicting the pool's mean return for every final-test row."""
    panel = data.load_panel(extra=[f"fwd_ret_{H}"])
    y = f"fwd_ret_{H}"
    out = {}
    for w, (start, end) in WINDOWS.items():
        s = pd.Timestamp(start)
        pool = data.pool_and_final(data.rows_for(panel, H, daily=False), H, s)[0]
        final = data.pool_and_final(
            data.rows_for(panel, H, daily=True),
            H,
            s,
            pd.Timestamp(end) if end else None,
        )[1]
        out[w] = dict(
            mae_constant=float(np.abs(final[y] - pool[y].mean()).mean()),
            mae_zero=float(np.abs(final[y]).mean()),
            final_sd=float(final[y].std()),
            n_final_dates=int(final.date.nunique()),
        )
    return pd.DataFrame(out).T.rename_axis("window").reset_index()


def intervals(r, n_boot=10000):
    files = [f for f in glob.glob(str(RUNS / "*_ret*_per_date.parquet")) if "_v3_" not in f]
    if not files:  # Written when a run finishes.
        return pd.DataFrame(columns=["window", "model", "method", "gap", "lo", "hi"])
    per_date = pd.concat(pd.read_parquet(f) for f in files)
    per_date["window"] = per_date.window.astype(str)
    series = {
        k: g.sort_values("date").ic.to_numpy()
        for k, g in per_date.groupby(["window", "model", "method"])
    }
    rows = []
    for key, est in series.items():
        w, m, method = key
        act = series.get((w, m, "actual"))
        if method == "actual" or act is None:
            continue
        rng = np.random.default_rng([0, zlib.crc32("/".join(key).encode())])
        diff = _block_means(est, 3, n_boot, rng) - _block_means(act, 63, n_boot, rng)
        rows.append(
            dict(
                window=w,
                model=m,
                method=method,
                gap=est.mean() - act.mean(),
                lo=np.percentile(diff, 2.5),
                hi=np.percentile(diff, 97.5),
            )
        )
    return pd.DataFrame(rows)


def heatmap(gaps, models):
    v = gaps.loc[list(METHOD_NAMES), models].to_numpy()
    lim = np.nanmax(np.abs(v))
    fig, ax = plt.subplots(figsize=(1.3 * len(models) + 2.6, 4.6))
    im = ax.imshow(v, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for (i, j), x in np.ndenumerate(v):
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
    ax.set_yticks(range(len(METHOD_NAMES)), list(METHOD_NAMES.values()), fontsize=8)
    ax.set_xticks(range(len(models)), [MODEL_NAMES[m] for m in models], fontsize=7.5)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    fig.colorbar(im, ax=ax, label="Estimated minus actual IC")
    ax.set_title(
        "v2 (63-day return): IC gap, mean over the three final tests", fontsize=9.5
    )
    fig.tight_layout()
    _save(fig, "v2/fig_ic_gap_heatmap")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = load()
    models = [m for m in MODEL_NAMES if m in set(r.model)]
    # Complete: the actual model and every split method in all three windows.
    done = [m for m in models if (r.model == m).sum() == 3 * (1 + len(METHOD_NAMES))]
    act = r[r.method == "actual"]

    base = constant_baseline()
    a = act.pivot(index="model", columns="window", values=["ic_per_date", "mae"])
    a = a.loc[[m for m in models if m in a.index]]
    lines = ["# v2: predicting the 63-day return\n"]
    lines.append("## Does it work? Actual final-test scores\n")
    lines.append(
        "IC: per-date rank correlation between predicted and realized return "
        "(0 = no skill). MAE: mean absolute error of the predicted return.\n"
    )
    t = pd.DataFrame(index=[MODEL_NAMES[m] for m in a.index])
    for w in WINDOWS:
        if ("ic_per_date", w) in a:
            t[f"IC {w}"] = a[("ic_per_date", w)].to_numpy()
            t[f"MAE {w}"] = a[("mae", w)].to_numpy()
    b = base.set_index("window")
    t.loc["Constant (pool mean)"] = [
        np.nan if c.startswith("IC") else b.loc[c.split()[1], "mae_constant"] for c in t
    ]
    lines.append(t.round(4).to_markdown() + "\n")
    lines.append(
        "Final-test return SD: "
        + ", ".join(
            f"{w} {b.loc[w, 'final_sd']:.3f} ({int(b.loc[w, 'n_final_dates'])} dates)"
            for w in b.index
        )
        + "\n"
    )
    pred = act.pivot(index="model", columns="window", values="pred_sd").reindex(a.index)
    pred.index = [MODEL_NAMES[m] for m in pred.index]
    lines.append(
        "SD of the predicted returns on the final test (spread of predictions):\n"
    )
    lines.append(pred.round(4).to_markdown() + "\n")

    est = r[r.method != "actual"].merge(
        act[["window", "model", "ic_per_date", "mae"]],
        on=["window", "model"],
        suffixes=("", "_actual"),
    )
    est["ic_gap"] = est.ic_per_date - est.ic_per_date_actual
    est["mae_gap"] = est.mae - est.mae_actual
    gaps = (
        est[est.model.isin(done)].groupby(["method", "model"]).ic_gap.mean().unstack()
    )
    absg = (
        est[est.model.isin(done)]
        .assign(a=est.ic_gap.abs())
        .groupby(["method", "model"])
        .a.mean()
        .unstack()
    )
    for title, tab in [
        ("IC gap (estimated minus actual), mean over the three final tests", gaps),
        ("Mean absolute IC gap over the three final tests", absg),
    ]:
        tab = tab.reindex(list(METHOD_NAMES))[done]
        tab.index = list(METHOD_NAMES.values())
        tab.columns = [MODEL_NAMES[m] for m in tab.columns]
        lines.append(f"## {title}\n")
        lines.append(tab.round(3).to_markdown() + "\n")
    mg = est[est.model.isin(done)].groupby(["method", "model"]).mae_gap.mean().unstack()
    mg = mg.reindex(list(METHOD_NAMES))[done]
    mg.index, mg.columns = (
        list(METHOD_NAMES.values()),
        [MODEL_NAMES[m] for m in mg.columns],
    )
    lines.append(
        "## MAE gap (estimated minus actual; negative = method promised a smaller error)\n"
    )
    lines.append(mg.round(3).to_markdown() + "\n")

    ci = intervals(r)
    ci.round(4).to_csv(OUT / "ic_gap_ci.csv", index=False)
    ci = ci[ci.model.isin(done)]
    if ci.empty:
        (OUT / "summary.md").write_text("\n".join(lines))
        r.to_csv(OUT / "v2_study.csv", index=False)
        print(f"{len(r)} rows; complete {done}; no per-date files yet")
        return
    above = (
        (ci.lo > 0)
        .groupby([ci.method, ci.model])
        .sum()
        .unstack()
        .reindex(list(METHOD_NAMES))[done]
    )
    below = (
        (ci.hi < 0)
        .groupby([ci.method, ci.model])
        .sum()
        .unstack()
        .reindex(list(METHOD_NAMES))[done]
    )
    cnt = above.fillna(0).astype(int).astype(str) + " / " + below.fillna(0).astype(int).astype(str)
    cnt.index, cnt.columns = (
        list(METHOD_NAMES.values()),
        [MODEL_NAMES[m] for m in cnt.columns],
    )
    lines.append(
        "## 95% intervals of the IC gap: windows wholly above / below zero (of 3)\n"
    )
    lines.append(
        "Method tests have only ~6 month-end dates, so these intervals are rough.\n"
    )
    lines.append(cnt.to_markdown() + "\n")
    if done:
        heatmap(gaps.reindex(list(METHOD_NAMES)), done)
        lines.append("![IC gap heatmap](fig_ic_gap_heatmap.png)\n")
    r.to_csv(OUT / "v2_study.csv", index=False)
    (OUT / "summary.md").write_text("\n".join(lines))
    print(f"{len(r)} rows; complete {done}")


if __name__ == "__main__":
    main()
