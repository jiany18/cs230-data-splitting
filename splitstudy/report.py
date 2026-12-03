"""Tables and figures from results/runs: estimated vs actual AUC per split method."""

import glob
import pathlib
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from splitstudy.splits import METHODS

OUT = pathlib.Path("results")
NAMES = {
    "random_rows": "Random rows",
    "random_months": "Random months",
    "by_stock": "By stock",
    "by_year": "By year",
    "cutoff_no_gap": "Cutoff, no gap",
    "cutoff_gap": "Cutoff, gap",
    "yearly_cutoffs": "Yearly cutoffs",
    "rolling_no_gap": "Rolling, no gap",
    "rolling_gap": "Rolling, gap",
    "purged_kfold": "Purged k-fold",
}
MODELS = {
    "logreg": "Logistic regression",
    "lgbm": "LightGBM",
    "mlp": "MLP",
    "transformer": "Transformer",
    "peers": "Transformer + peers",
}
MODELS |= {f"{m}_tuned": f"{name}, tuned" for m, name in MODELS.items()}
HORIZONS = {"1d": "1 day", "63d": "63 days", "126d": "126 days"}
H_DAYS = {"1d": 1, "63d": 63, "126d": 126}
WINDOWS = ["2024", "2025", "2026"]
ROWS_PER_RUN = len(HORIZONS) * (len(METHODS) + 1)  # Per model and window.


def load() -> pd.DataFrame:
    """Finished runs only: a run writes its per-date file when it ends."""
    files = [
        f
        for f in sorted(glob.glob(str(OUT / "runs" / "*.jsonl")))
        if pathlib.Path(f.removesuffix(".jsonl") + "_per_date.parquet").exists()
    ]
    r = pd.concat(pd.read_json(f, lines=True, dtype={"window": str}) for f in files)
    actual = r[r.method == "actual"].set_index(["window", "horizon", "model"])[
        "auc_per_date"
    ]
    r["actual"] = r.set_index(["window", "horizon", "model"]).index.map(actual)
    r["gap"] = r.auc_per_date - r.actual
    r.loc[r.method == "actual", "gap"] = np.nan
    order = {m: i for i, m in enumerate(["actual"] + list(METHODS))}
    return r.sort_values(
        ["window", "horizon", "model", "method"],
        key=lambda s: s.map(order) if s.name == "method" else s,
    )


def complete(r, windows, tuned=False) -> list[str]:
    """Default (or tuned) models whose runs finished for every given window."""
    return [
        m
        for m in MODELS
        if m.endswith("_tuned") == tuned
        and all(
            len(r[(r.model == m) & (r.window == w)]) == ROWS_PER_RUN for w in windows
        )
    ]


def table_estimates(r, window, model) -> pd.DataFrame:
    d = r[(r.window == window) & (r.model == model)]
    t = d.pivot(index="method", columns="horizon", values="auc_per_date")
    t = t.reindex(index=["actual"] + list(METHODS), columns=list(HORIZONS))
    t.index = ["Actual (final test)"] + [NAMES[m] for m in METHODS]
    t.columns = list(HORIZONS.values())
    return t


def table_gaps(r, models, windows) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and spread over the given final-test windows of estimated minus actual."""
    d = r[(r.method != "actual") & r.window.isin(windows) & r.model.isin(models)]
    g = d.groupby(["method", "model", "horizon"]).gap
    mean = g.mean().unstack(["model", "horizon"])
    spread = (g.max() - g.min()).unstack(["model", "horizon"])
    cols = pd.MultiIndex.from_product([models, list(HORIZONS)])
    return tuple(x.reindex(index=list(METHODS), columns=cols) for x in (mean, spread))


def _flat(t):
    t = t.copy()
    t.index = [NAMES[m] for m in t.index]
    t.columns = [f"{MODELS[m]} {HORIZONS[h]}" for m, h in t.columns]
    return t


def write_tables(r) -> None:
    for window in sorted(r.window.unique()):
        for model in MODELS:
            if len(r[(r.window == window) & (r.model == model)]) != ROWS_PER_RUN:
                continue
            t = table_estimates(r, window, model)
            (OUT / f"table_{model}_{window}.md").write_text(
                t.round(3).to_markdown() + "\n"
            )
            (OUT / f"table_{model}_{window}.tex").write_text(
                t.to_latex(float_format="%.3f", column_format="lrrr") + "\n"
            )
    for tuned, suffix in ((False, ""), (True, "_tuned")):
        models = complete(r, WINDOWS, tuned)
        if not models:
            continue
        mean, spread = table_gaps(r, models, WINDOWS)
        (OUT / f"table_gap_mean{suffix}.md").write_text(
            _flat(mean).round(3).to_markdown() + "\n"
        )
        (OUT / f"table_gap_mean{suffix}.tex").write_text(
            _flat(mean).to_latex(
                float_format="%+.3f", column_format="l" + "r" * mean.shape[1]
            )
            + "\n"
        )
        (OUT / f"table_gap_spread{suffix}.md").write_text(
            _flat(spread).round(3).to_markdown() + "\n"
        )
    models_2026 = complete(r, ["2026"])
    gap_2026, _ = table_gaps(r, models_2026, ["2026"])
    (OUT / "table_gap_2026.md").write_text(
        _flat(gap_2026).round(3).to_markdown() + "\n"
    )
    write_tuned_vs_default(r)


def write_tuned_vs_default(r) -> None:
    """Final-test AUC of each tuned model next to its default settings."""
    actual = r[r.method == "actual"].set_index(["model", "window", "horizon"])
    rows = {}
    for tuned in complete(r, WINDOWS, tuned=True):
        for m in (tuned.removesuffix("_tuned"), tuned):
            rows[MODELS[m]] = actual.loc[m].auc_per_date
    if not rows:
        return
    t = pd.DataFrame(rows).T[[(w, h) for w in WINDOWS for h in HORIZONS]]
    t.columns = [f"{w} {HORIZONS[h]}" for w, h in t.columns]
    (OUT / "table_tuned_actual.md").write_text(
        "Actual (final-test) AUC with default and tuned settings\n\n"
        + t.round(3).to_markdown()
        + "\n"
    )


def fig_estimates(r, window, model) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (h, label) in zip(axes, HORIZONS.items()):
        d = r[(r.window == window) & (r.model == model) & (r.horizon == h)].set_index(
            "method"
        )
        est = d.loc[list(METHODS), "auc_per_date"]
        actual = d.loc["actual", "auc_per_date"]
        colors = ["#c0392b" if v > actual + 0.01 else "#2c7fb8" for v in est]
        ax.bar([NAMES[m] for m in METHODS], est, color=colors)
        ax.axhline(actual, color="black", ls="--", lw=1.2, label="Actual (final test)")
        ax.axhline(0.5, color="gray", lw=0.8)
        ax.set_title(label)
        plt.setp(
            ax.get_xticklabels(),
            rotation=60,
            ha="right",
            rotation_mode="anchor",
            fontsize=8.5,
        )
    top = r[(r.window == window) & (r.model == model)].auc_per_date.max()
    axes[0].set_ylabel("Per-date AUC")
    axes[0].set_ylim(0.45, max(0.62, top + 0.01))
    handles, _ = axes[0].get_legend_handles_labels()
    handles.append(
        plt.Rectangle(
            (0, 0), 1, 1, color="#c0392b", label="More than 0.01 above actual"
        )
    )
    axes[0].legend(handles=handles, loc="upper right", fontsize=8.5)
    fig.suptitle(
        f"{MODELS[model]}: each method's estimated AUC vs the actual AUC "
        f"(final test from March {window})",
        fontsize=11,
    )
    fig.tight_layout()
    _save(fig, f"fig_estimated_vs_actual_{model}_{window}")


def fig_gap_heatmap(r, models, windows, name, title) -> None:
    mean, _ = table_gaps(r, models, windows)
    v = mean.to_numpy()
    lim = np.nanmax(np.abs(v))
    fig, ax = plt.subplots(figsize=(3.3 * len(models) + 0.9, 4.8))
    im = ax.imshow(v, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for (i, j), x in np.ndenumerate(v):
        ax.text(
            j,
            i,
            f"{round(x, 3) + 0.0:+.3f}",  # No "-0.000".
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(x) > 0.6 * lim else "black",
        )
    ax.set_yticks(range(len(mean)), [NAMES[m] for m in mean.index])
    ax.set_xticks(
        range(v.shape[1]), [HORIZONS[h] for _, h in mean.columns], fontsize=8.5
    )
    for k, m in enumerate(models):
        ax.text(3 * k + 1, -0.9, MODELS[m], ha="center", fontsize=9.5, weight="bold")
        if k:
            ax.axvline(3 * k - 0.5, color="white", lw=3)
    fig.colorbar(im, ax=ax, label="Estimated minus actual AUC")
    ax.set_title(title, fontsize=10.5, pad=24)
    fig.tight_layout()
    _save(fig, name)


def fig_gap_heatmap_paper(r, models, windows, name) -> None:
    """The mean gaps sized for a 6.5-inch text width: methods across, models down."""
    mean, _ = table_gaps(r, models, windows)
    v = mean.to_numpy().T  # Rows: (model, horizon). Columns: methods.
    lim = np.nanmax(np.abs(v))
    fig, ax = plt.subplots(figsize=(6.5, 0.24 * v.shape[0] + 1.3))
    im = ax.imshow(v, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for (i, j), x in np.ndenumerate(v):
        ax.text(
            j,
            i,
            f"{round(x, 3) + 0.0:+.3f}",
            ha="center",
            va="center",
            fontsize=6.5,
            color="white" if abs(x) > 0.6 * lim else "black",
        )
    ax.set_yticks(
        range(v.shape[0]),
        [f"{MODELS[m]}, {HORIZONS[h]}" for m, h in mean.columns],
        fontsize=7,
    )
    ax.set_xticks(range(v.shape[1]), [NAMES[m] for m in mean.index], fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for k in range(1, len(models)):
        ax.axhline(3 * k - 0.5, color="white", lw=2.5)
    bar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    bar.ax.tick_params(labelsize=6.5)
    bar.set_label("Estimated minus actual AUC", fontsize=7)
    fig.tight_layout()
    _save(fig, name)


def _save(fig, name) -> None:
    """Saves PNG and PDF, leaving the creation date out of the PDF so reruns match."""
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(OUT / f"{name}.{ext}", dpi=170, metadata=meta)
    plt.close(fig)


def _block_means(x, block, n_boot, rng):
    """Circular block bootstrap means. Blocks keep overlapping labels together."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    block = max(1, min(block, n // 3))  # At least three blocks per resample.
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, k))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    return x[idx].mean(axis=1)


def gap_intervals(r, n_boot=10000, seed=0) -> pd.DataFrame:
    """95% intervals for every gap. Final tests use daily dates, method tests month-ends."""
    per_date = pd.concat(
        pd.read_parquet(f) for f in glob.glob(str(OUT / "runs" / "*_per_date.parquet"))
    )
    per_date["window"] = per_date.window.astype(str)
    series = {
        k: g.sort_values("date").auc.to_numpy()
        for k, g in per_date.groupby(["window", "horizon", "model", "method"])
    }
    rows = []
    for key, est in series.items():
        w, h, m, method = key
        act = series.get((w, h, m, "actual"))
        if method == "actual" or act is None:
            continue
        # Seeded per gap, so adding a model doesn't change the other intervals.
        rng = np.random.default_rng([seed, zlib.crc32("/".join(key).encode())])
        b_est = _block_means(
            est, int(np.ceil(H_DAYS[h] / 21)), n_boot, rng
        )  # Month-ends.
        b_act = _block_means(act, H_DAYS[h], n_boot, rng)  # Trading days.
        diff = b_est - b_act
        rows.append(
            dict(
                window=w,
                horizon=h,
                model=m,
                method=method,
                gap=est.mean() - act.mean(),
                lo=np.percentile(diff, 2.5),
                hi=np.percentile(diff, 97.5),
            )
        )
    return pd.DataFrame(rows)


def write_intervals(ci) -> None:
    ci.round(4).to_csv(OUT / "gap_ci.csv", index=False)
    cell = ci.assign(
        text=[
            f"{g:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            for g, lo, hi in zip(ci.gap, ci.lo, ci.hi)
        ]
    )
    for model in ci.model.unique():
        t = cell[cell.model == model].pivot(
            index="method", columns=["window", "horizon"], values="text"
        )
        t = t.reindex(index=list(METHODS))
        t = t[
            [c for c in [(w, h) for w in WINDOWS for h in HORIZONS] if c in t.columns]
        ]
        t.index = [NAMES[m] for m in t.index]
        t.columns = [f"{w} {HORIZONS[h]}" for w, h in t.columns]
        (OUT / f"table_gap_ci_{model}.md").write_text(t.to_markdown() + "\n")
    for tuned, suffix in ((False, ""), (True, "_tuned")):
        sub = ci[ci.model.str.endswith("_tuned") == tuned]
        if sub.empty:
            continue
        above = (
            sub.assign(above=sub.lo > 0)
            .groupby(["method", "model"])
            .above.agg(["sum", "count"])
        )
        s = (above["sum"].astype(str) + " of " + above["count"].astype(str)).unstack(
            "model"
        )
        s = s.reindex(
            index=list(METHODS), columns=[m for m in MODELS if m in s.columns]
        )
        s.index = [NAMES[m] for m in s.index]
        s.columns = [MODELS[m] for m in s.columns]
        (OUT / f"table_gap_ci_summary{suffix}.md").write_text(
            "Window and horizon cells where the whole 95% interval is above zero\n\n"
            + s.to_markdown()
            + "\n"
        )
        (OUT / f"table_gap_ci_summary{suffix}.tex").write_text(
            s.to_latex(column_format="l" + "r" * s.shape[1]) + "\n"
        )


def main() -> None:
    r = load()
    r.to_csv(OUT / "split_study.csv", index=False)
    write_tables(r)
    for window in sorted(r.window.unique()):
        for model in MODELS:
            if len(r[(r.window == window) & (r.model == model)]) == ROWS_PER_RUN:
                fig_estimates(r, window, model)
    models = complete(r, WINDOWS)
    fig_gap_heatmap(
        r,
        models,
        WINDOWS,
        "fig_gap_heatmap",
        "Overestimate by split method (mean over final tests from March 2024, "
        "2025 and 2026)",
    )
    fig_gap_heatmap_paper(r, models, WINDOWS, "fig_gap_heatmap_paper")
    tuned = complete(r, WINDOWS, tuned=True)
    if tuned:
        fig_gap_heatmap(
            r,
            tuned,
            WINDOWS,
            "fig_gap_heatmap_tuned",
            "Overestimate by split method with tuned settings (mean over final "
            "tests from March 2024, 2025 and 2026)",
        )
    models_2026 = complete(r, ["2026"])
    fig_gap_heatmap(
        r,
        models_2026,
        ["2026"],
        "fig_gap_heatmap_2026",
        "Overestimate by split method (final test from March 2026)",
    )
    write_intervals(gap_intervals(r))
    print(f"{len(r)} rows; complete {models}, tuned {tuned}, 2026 {models_2026}")


if __name__ == "__main__":
    main()
