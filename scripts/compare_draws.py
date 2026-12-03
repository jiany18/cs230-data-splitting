"""Plots the draw-to-draw noise of random methods against their bias (SD of the 5 draws' estimates per case).

Run: .venv/bin/python scripts/compare_draws.py
"""

import numpy as np
import pandas as pd

import compare_common as c

plt = c.plt
RANDOM_ORDER = [m for m in c.ORDER if m in c.RANDOM]


def main():
    est, _ = c.load()
    rows, boxes = [], []
    for m in RANDOM_ORDER:
        e = est[est.method == m]
        sd = e.groupby(c.KEYS).ic.std(ddof=1)
        case_gap = e.groupby(c.KEYS).gap.mean()
        boxes.append(sd.to_numpy())
        rows.append(dict(method=m, median_draw_sd=sd.median(), mean_draw_sd=sd.mean(),
                         rms_draw_sd=np.sqrt((sd**2).mean()), q90_draw_sd=sd.quantile(0.9),
                         max_draw_sd=sd.max(), bias=e.gap.mean(),
                         sd_case_gap=case_gap.std(ddof=0),
                         share_cases_draw_range_crosses_actual=float(
                             e.groupby(c.KEYS).apply(lambda g: (g.ic.min() <= g.actual.iloc[0])
                                                     & (g.ic.max() >= g.actual.iloc[0])).mean())))
    t = pd.DataFrame(rows).set_index("method")
    t["abs_bias_over_rms_draw_sd"] = t.bias.abs() / t.rms_draw_sd
    t.to_csv(f"{c.OUT}/fig8_draw_spread.csv")
    print(t.round(4).to_string())

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    x = np.arange(len(RANDOM_ORDER))
    bp = ax.boxplot(boxes, positions=x, widths=0.45, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", ms=3, mec="#555555"),
                    medianprops=dict(color="k", lw=1))
    for patch, m in zip(bp["boxes"], RANDOM_ORDER):
        patch.set_facecolor(c.COLOR[m])
        patch.set_alpha(0.35)
    ax.scatter(x + 0.33, t.bias.abs(), marker="D", color="k", s=22, zorder=3,
               label="|bias| (mean gap)")
    ax.scatter(x + 0.33, t.sd_case_gap, marker="_", color="#7f7f7f", s=120, lw=2, zorder=3,
               label="SD across cases of the draw-averaged gap")
    for xi, (m, r) in zip(x, t.iterrows()):
        ax.text(xi + 0.42, abs(r.bias), f"{r.bias:+.3f}".replace("-", "\u2212"), va="center",
                fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([c.NAMES[m] for m in RANDOM_ORDER])
    for lab, m in zip(ax.get_xticklabels(), RANDOM_ORDER):
        lab.set_color(c.COLOR[m])
    ax.set_ylabel("IC")
    ax.set_xlim(-0.5, len(x) - 0.2)
    ax.set_ylim(0, 0.145)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5,
              title="box: SD of the 5 draws' estimates within a case (36 cases)", title_fontsize=6.5)
    c.clean(ax)
    fig.tight_layout()
    c.save(fig, "fig8_draw_spread")


if __name__ == "__main__":
    main()
