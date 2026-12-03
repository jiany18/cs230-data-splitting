"""Ranks the 11 methods by |gap| in each case (1 = closest to the actual IC), averaged over 5 draw indices.
  .venv/bin/python scripts/compare_ranks.py
Writes fig5_win_rank.{png,pdf} and fig5_win_rank.csv to the directory c.OUT.
"""

import numpy as np
import pandas as pd

import compare_common as c

plt = c.plt


def main():
    est, _ = c.load()
    fixed = [m for m in c.ORDER if m not in c.RANDOM]
    wins, rank_sum = [], []
    # Draw index s: random methods use draw s, fixed methods their single run.
    for s in range(5):
        e = est[(est.method.isin(fixed)) | (est.seed == s)]
        wide = e.pivot_table(index=c.KEYS, columns="method", values="gap").abs()[c.ORDER]
        assert wide.shape == (36, 11)
        r = wide.rank(axis=1)
        wins.append((r == 1).sum())
        rank_sum.append(r.mean())
    win = pd.concat(wins, axis=1).mean(axis=1)
    rank = pd.concat(rank_sum, axis=1).mean(axis=1)
    rank_draws = pd.concat(rank_sum, axis=1)
    exp = c.one_draw_abs(est).unstack("method")[c.ORDER].rank(axis=1)
    t = pd.DataFrame({"wins_per_36": win, "mean_rank": rank,
                      "mean_rank_min_over_draw_idx": rank_draws.min(axis=1),
                      "mean_rank_max_over_draw_idx": rank_draws.max(axis=1),
                      "wins_expected_abs": (exp == 1).sum(), "mean_rank_expected_abs": exp.mean(),
                      "worst_per_36": None})
    worst = []
    for s in range(5):
        e = est[(est.method.isin(fixed)) | (est.seed == s)]
        wide = e.pivot_table(index=c.KEYS, columns="method", values="gap").abs()[c.ORDER]
        worst.append((wide.rank(axis=1) == 11).sum())
    t["worst_per_36"] = pd.concat(worst, axis=1).mean(axis=1)
    t = t.loc[c.ORDER]
    t.to_csv(f"{c.OUT}/fig5_win_rank.csv")
    print(t.round(2))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 3.4), sharey=True)
    y = np.arange(len(t))[::-1]
    cols = [c.COLOR[m] for m in t.index]
    a1.barh(y, t.wins_per_36, color=cols)
    a1.barh(y, -t.worst_per_36, color=cols, alpha=0.35)
    for yi, (w, l) in zip(y, zip(t.wins_per_36, t.worst_per_36)):
        a1.text(w + 0.2, yi, f"{w:.1f}", va="center", fontsize=6)
        a1.text(-l - 0.2, yi, f"{l:.1f}", va="center", ha="right", fontsize=6, color="#555555")
    a1.axvline(0, color="k", lw=0.6)
    a1.axvline(36 / 11, color="#7f7f7f", ls=":", lw=0.7)
    a1.set_xlim(-11, 11)
    a1.set_xticks([-10, -5, 0, 5, 10])
    a1.set_xticklabels(["10", "5", "0", "5", "10"])
    a1.set_xlabel("cases (of 36) where farthest  |  closest")
    a2.errorbar(t.mean_rank, y, xerr=[t.mean_rank - t.mean_rank_min_over_draw_idx,
                                      t.mean_rank_max_over_draw_idx - t.mean_rank],
                fmt="none", ecolor="#bbbbbb", lw=1, capsize=2)
    a2.scatter(t.mean_rank, y, c=cols, s=22, zorder=3)
    for yi, v in zip(y, t.mean_rank):
        a2.text(v, yi + 0.3, f"{v:.1f}", ha="center", fontsize=6)
    a2.axvline(6, color="#7f7f7f", ls=":", lw=0.7)
    a2.set_xlim(3, 9)
    a2.set_xlabel("mean rank by |gap| (1 = closest; bar: range over draws)")
    a1.set_yticks(y)
    a1.set_yticklabels([c.NAMES[m] for m in t.index])
    for lab, m in zip(a1.get_yticklabels(), t.index):
        lab.set_color(c.COLOR[m])
    for ax in (a1, a2):
        c.clean(ax)
    fig.suptitle("Ranking the 11 methods within each case (each run once; averaged over 5 draws)",
                 fontsize=7.5)
    fig.tight_layout()
    c.save(fig, "fig5_win_rank")


if __name__ == "__main__":
    main()
