"""Plots estimated vs actual IC, one panel per method, 36 cases colored by test year.
Random methods show the 5-draw mean as a large point and single draws as small faint points.
Usage: .venv/bin/python scripts/compare_scatter.py -> fig2_est_vs_actual.{png,pdf}
"""

import numpy as np

import compare_common as c

plt = c.plt


def main():
    est, _ = c.load()
    pc = c.na.per_case(est)
    one = c.one_draw_abs(est)
    lim = (-0.2, 0.25)
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.8), sharex=True, sharey=True)
    rows = []
    for ax, m in zip(axes.flat, c.ORDER):
        g = pc[pc.method == m]
        if m in c.RANDOM:
            d = est[est.method == m]
            ax.scatter(d.actual, d.ic, c=[c.YEAR_CMAP(c.YEARS.index(w)) for w in d.window], s=4,
                       alpha=0.3, lw=0)
        ax.scatter(g.actual, g.est, c=[c.YEAR_CMAP(c.YEARS.index(w)) for w in g.window], s=14,
                   edgecolor="k", lw=0.3, zorder=3)
        ax.plot(lim, lim, color="#7f7f7f", lw=0.7, ls="--")
        ax.axhline(0, color="#d9d9d9", lw=0.5, zorder=0)
        ax.axvline(0, color="#d9d9d9", lw=0.5, zorder=0)
        r = np.corrcoef(g.actual, g.est)[0, 1]
        mag = one.loc[m].mean()
        ax.set_title(NAME(m), color=c.COLOR[m], fontsize=7.5)
        ax.text(0.03, 0.97, f"r = {r:+.2f}\nmean |error| {mag:.3f}".replace("-", "\u2212"),
                transform=ax.transAxes, va="top", fontsize=6.5)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        c.clean(ax)
        rows.append((m, r, mag, g.est.std(ddof=0), g.actual.std(ddof=0)))
    ax = axes.flat[-1]
    ax.axis("off")
    for i, y in enumerate(c.YEARS):
        ax.scatter([], [], color=c.YEAR_CMAP(i), s=14, edgecolor="k", lw=0.3, label=str(y))
    ax.legend(loc="center", ncol=2, frameon=False, title="test year", fontsize=6.5,
              title_fontsize=7)
    fig.supxlabel("actual IC of the deployed model (final test)", fontsize=8)
    fig.supylabel("estimated IC (from the pool)", fontsize=8)
    fig.tight_layout()
    c.save(fig, "fig2_est_vs_actual")
    for m, r, mag, sde, sda in rows:
        print(f"{m:18s} r={r:+.2f} mean|gap|={mag:.3f} SD(est)={sde:.3f} SD(actual)={sda:.3f}")


def NAME(m):
    return c.NAMES[m]


if __name__ == "__main__":
    main()
