"""Fig 6: two-sided Wilcoxon p-values for each method pair on the difference in |gap|, over 36 cases and 9 yearly means.
Methods are ordered by mean |gap|, so in every lower-triangle cell the column method is closer on average.
Run: .venv/bin/python scripts/compare_pairwise.py
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import compare_common as c

plt = c.plt


def matrix(wide):
    n = len(c.ORDER)
    p = pd.DataFrame(np.nan, c.ORDER, c.ORDER)
    d = pd.DataFrame(np.nan, c.ORDER, c.ORDER)
    for i, a in enumerate(c.ORDER):
        for j, b in enumerate(c.ORDER):
            if i == j:
                continue
            diff = wide[a] - wide[b]
            p.loc[a, b] = wilcoxon(diff).pvalue
            d.loc[a, b] = diff.mean()
    return p, d


def panel(ax, p, d, title):
    """Lower triangle only: the row method has the larger mean |gap| in every cell (asserted)."""
    n = len(p)
    lower = np.tril(np.ones((n, n), bool), -1)
    assert (d.to_numpy()[lower] > 0).all()
    show = np.where(lower, -np.log10(p.to_numpy()), np.nan)[1:, :-1]
    im = ax.imshow(show, cmap="Reds", vmin=0, vmax=3, aspect="equal")
    for i in range(1, n):
        for j in range(i):
            v = p.iat[i, j]
            txt = "<.001" if v < 0.001 else (f"{v:.3f}" if v < 0.01 else f"{v:.2f}")
            txt = "1" if v >= 0.995 else txt.replace("0.", ".")
            ax.text(j, i - 1, txt, ha="center", va="center", fontsize=5,
                    color="white" if v < 0.01 else "black",
                    fontweight="bold" if v < 0.05 else "normal")
    ax.set_xticks(range(n - 1))
    ax.set_xticklabels([c.NAMES[m] for m in p.columns[:-1]], rotation=55, ha="right", fontsize=6)
    ax.set_yticks(range(n - 1))
    ax.set_yticklabels([c.NAMES[m] for m in p.index[1:]], fontsize=6)
    for lab, m in zip(ax.get_xticklabels(), p.columns[:-1]):
        lab.set_color(c.COLOR[m])
    for lab, m in zip(ax.get_yticklabels(), p.index[1:]):
        lab.set_color(c.COLOR[m])
    ax.set_title(title)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def main():
    est, _ = c.load()
    wide = c.one_draw_abs(est).unstack("method")[c.ORDER]
    p36, d36 = matrix(wide)
    wy = wide.groupby(level="window").mean()
    p9, d9 = matrix(wy)
    for name, p, d in (("cases", p36, d36), ("years", p9, d9)):
        p.to_csv(f"{c.OUT}/fig6_pvalues_{name}.csv")
        d.to_csv(f"{c.OUT}/fig6_meandiff_{name}.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.0), gridspec_kw=dict(wspace=0.45))
    panel(axes[0], p36, d36, "36 cases")
    im = panel(axes[1], p9, d9, "9 test years (year means)")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_ticks([0, 1, 1.3, 2, 3])
    cb.set_ticklabels(["1", ".1", ".05", ".01", ".001"])
    cb.ax.tick_params(labelsize=6)
    cb.set_label("p-value (row method has the larger mean |error| in every cell)", fontsize=6)
    fig.suptitle("Wilcoxon signed-rank p-values, paired difference in |error| (two-sided; bold: p < 0.05)",
                 fontsize=7.5)
    c.save(fig, "fig6_pairwise_wilcoxon")
    for name, p, d in (("cases", p36, d36), ("years", p9, d9)):
        low = [(a, b, round(p.loc[a, b], 4), round(d.loc[a, b], 4))
               for i, a in enumerate(c.ORDER) for b in c.ORDER[:i] if p.loc[a, b] < 0.05]
        print(name, "pairs p<0.05:", len(low), "of 55")
        for x in low:
            print("  ", x)
    print("multi vs others (years):", p9.loc["multi_period_gap"].round(3).to_dict())
    print("multi vs others (cases):", p36.loc["multi_period_gap"].round(3).to_dict())
    closer = {m: int((wide["multi_period_gap"] < wide[m]).sum()) for m in c.ORDER[1:]}
    print("multi closer in (of 36):", closer)


if __name__ == "__main__":
    main()
