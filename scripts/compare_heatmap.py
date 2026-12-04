"""Fig 1: gap (estimate - actual IC) per method and test year, mean over the 4 cases, plus per-model and |gap| versions.
Random methods use the mean over their 5 draws.
Run: .venv/bin/python scripts/compare_heatmap.py
"""

import numpy as np

import compare_common as c

plt = c.plt


def grid(est, value="gap"):
    e = est.assign(a=est.gap.abs())
    col = "a" if value == "abs" else "gap"
    # Mean over draws per case, then over the cases of the year (equal weight per case).
    per_case = e.groupby(["method"] + c.KEYS)[col].mean().reset_index()
    g = per_case.pivot_table(index="method", columns="window", values=col).loc[c.ORDER]
    return g


def draw(ax, g, actual_row, vmax, cmap, fmt, title, fs=6.5, short=False):
    im = ax.imshow(g.to_numpy(), cmap=cmap, vmin=-vmax if cmap == "RdBu_r" else 0, vmax=vmax,
                   aspect="auto")
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.iat[i, j]
            dark = abs(v) > 0.6 * vmax
            ax.text(j, i, fmt.format(v).replace("-", "\u2212"), ha="center", va="center",
                    fontsize=fs, color="white" if dark else "black")
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels([c.NAMES[m] for m in g.index])
    ax.set_xticks(range(g.shape[1]))
    lab = "'{:02d}\n{:+.2f}" if short else "{}\n{:+.3f}"
    ax.set_xticklabels([lab.format(w % 100 if short else w, a).replace("-", "\u2212")
                        for w, a in zip(g.columns, actual_row)], fontsize=fs)
    ax.set_xlabel("test year (second line: actual IC, mean of the cases)")
    ax.set_title(title)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def main():
    est, actual = c.load()
    act = actual.groupby("window").mean()
    g = grid(est)
    vmax = 0.2
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    im = draw(ax, g, act.loc[g.columns], vmax, "RdBu_r", "{:+.3f}",
              "Gap = estimated \u2212 actual IC (red: too optimistic), mean of 4 cases")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("gap")
    fig.tight_layout()
    c.save(fig, "fig1_gap_heatmap")

    ga = grid(est, "abs")
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    im = draw(ax, ga, act.loc[ga.columns], 0.2, "Reds", "{:.3f}",
              "|gap| per test year, mean of 4 cases (random methods: mean |gap| of one draw)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("|gap|")
    fig.tight_layout()
    c.save(fig, "fig1b_absgap_heatmap")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    for ax, model, name in zip(axes, ("logreg", "mlp"), ("Linear (abs-error)", "MLP")):
        e = est[est.base == model]
        gm = grid(e)
        am = actual[actual.index.get_level_values("base") == model].groupby("window").mean()
        im = draw(ax, gm, am.loc[gm.columns], vmax, "RdBu_r", "{:+.2f}", f"{name}: gap, mean of 2 input sets",
                  fs=5.5, short=True)
        ax.set_xlabel("test year / actual IC", fontsize=7)
        print(model, "\n", gm.round(3))
    axes[1].set_ylabel("")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02).set_label("gap")
    c.save(fig, "fig1c_gap_heatmap_by_model")

    print(g.round(3))
    print("actual", act.round(3).to_dict())
    print("abs\n", ga.round(3))
    print("row mean |gap| check", ga.mean(axis=1).round(3).to_dict())
    print("col mean abs", ga.mean().round(3).to_dict())
    g.to_csv(f"{c.OUT}/fig1_gap_by_year.csv")
    # Mean |gap| of one run without the three regime years, and the floor on the same cases.
    a = c.one_draw_abs(est).reset_index()
    keep = ~a.window.isin([2020, 2021, 2025])
    ex = a[keep].groupby("method").a.mean().loc[c.ORDER]
    loo, _ = c.floors(actual)
    ex["floor_other_years"] = loo[~loo.index.get_level_values("window").isin([2020, 2021, 2025])].abs().mean()
    ex.rename("mean_abs_gap_excl_2020_2021_2025").to_csv(f"{c.OUT}/fig1_absgap_excl_regime_years.csv")
    print("excluding 2020/2021/2025:", ex.round(3).to_dict())
    ga.to_csv(f"{c.OUT}/fig1_absgap_by_year.csv")
    report_figure(est, actual)


def report_figure(est, actual):
    """Report version: gap per method and year plus the floor, with each method's mean |gap| and bias."""
    g = grid(est)
    loo, _ = c.floors(actual)
    floor_gap = (-loo).groupby(level="window").mean()
    g.loc["floor"] = floor_gap.loc[g.columns].to_numpy()
    mag = c.one_draw_abs(est).groupby("method").mean()
    bias = est.groupby(["method"] + c.KEYS).gap.mean().groupby("method").mean()
    mag["floor"], bias["floor"] = loo.abs().mean(), (-loo).mean()
    act = actual.groupby("window").mean().loc[g.columns]
    names = {**c.NAMES, "floor": "Constant guess"}
    fig, ax = plt.subplots(figsize=(5.5, 1.72))  # printed size: full text width
    im = ax.imshow(g.to_numpy(), cmap="RdBu_r", vmin=-0.2, vmax=0.2, aspect="auto")
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.iat[i, j]
            ax.text(j, i, f"{v:+.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.12 else "black")
        for x, v, f in ((9.55, mag[g.index[i]], "{:.3f}"), (10.55, bias[g.index[i]], "{:+.3f}")):
            bold = g.index[i] == "multi_period_gap"
            ax.text(x, i, f.format(v).replace("-", "\u2212"), ha="center", va="center", fontsize=7,
                    fontweight="bold" if bold else "normal")
    ax.axhline(len(g) - 1.5, color="0.3", lw=0.6, zorder=3)
    ax.set_xlim(-0.5, 11.0)
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels([names[m] for m in g.index], fontsize=7)
    ax.set_xticks(list(range(g.shape[1])) + [9.55, 10.55])
    ax.set_xticklabels([f"{w}\n{a:+.3f}".replace("-", "\u2212") for w, a in zip(g.columns, act)]
                       + ["Mean\n|error|", "Mean\nerror"], fontsize=7)
    ax.set_xlabel("test year (second line: actual IC)", fontsize=7, labelpad=1.5)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.008, aspect=22, ticks=[-0.2, -0.1, 0, 0.1, 0.2])
    cb.ax.set_yticklabels(["\u22120.2", "\u22120.1", "0", "+0.1", "+0.2"])
    cb.ax.tick_params(labelsize=6.5, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    fig.tight_layout(pad=0.2)
    c.save(fig, "fig_report_heatmap")
    print("report figure: mean |gap|", mag.round(3).to_dict(), "bias", bias.round(3).to_dict())


if __name__ == "__main__":
    main()
