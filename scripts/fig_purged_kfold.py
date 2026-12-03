"""Toy timeline of the leak rule for purged k-fold: one row per month, 3-month labels, test rows 5-8.

A training row is deleted if the span from its date to its label's end overlaps the test rows and their labels
(months 5-11), on either side of the test block.

  .venv/bin/python scripts/fig_purged_kfold.py   ->  results/design/fig_purged_kfold.{pdf,png}
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"train": "#6C8EBF", "purged": "#C0504D", "test": "#6A9F58"}
fig, ax = plt.subplots(figsize=(3.96, 2.05))
ax.axvspan(5, 11, color="#6A9F58", alpha=0.12, lw=0)
ax.text(8, 0.25, "test rows and their labels: months 5-11", ha="center", va="center", fontsize=6, color="#4F7A40")
for row in range(1, 15):
    kind = "test" if 5 <= row <= 8 else "purged" if (2 <= row <= 4 or 9 <= row <= 11) else "train"
    label = {"purged": "purged (before)" if row < 5 else "purged (after)"}.get(kind, kind)
    ax.plot([row, row + 3], [row, row], color=COLORS[kind], lw=3.2, solid_capstyle="butt")
    ax.plot(row, row, "o", color="#222222", ms=2.2)
    ax.text(row + 3.25, row, label, va="center", fontsize=6, color=COLORS[kind], fontweight="bold")
ax.set_ylim(14.8, -0.3)
ax.set_xlim(0.3, 19.6)
ax.set_yticks([1, 5, 10, 14])
ax.set_yticklabels(["row 1", "row 5", "row 10", "row 14"], fontsize=6.3)
ax.set_xticks(range(1, 18))
ax.set_xticklabels([str(m) for m in range(1, 18)], fontsize=6.3)
ax.tick_params(length=2, pad=1.5)
ax.set_xlabel("month (dot = row's date; bar = the 3 months its label covers)", fontsize=6.3, labelpad=1.5)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(f"results/design/fig_purged_kfold.{ext}", dpi=220)
