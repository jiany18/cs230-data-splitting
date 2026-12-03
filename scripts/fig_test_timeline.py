"""The nine test years on one timeline: each year's pool (split by every method), the gap, and its final test period.

Drawn at its printed size (full text width) so the text prints at 6-7 pt.

  .venv/bin/python scripts/fig_test_timeline.py   ->  results/design/fig_test_timeline.{pdf,png}
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

fig, ax = plt.subplots(figsize=(5.5, 1.0))
years = list(range(2018, 2027))
for k, y in enumerate(years):
    row = len(years) - 1 - k
    pool_end = y - 1 + 10 / 12  # last month-end row (October) whose 63-day label ends before March 1 of y
    test_start = y + 2 / 12
    test_end = 2026 + 7.15 / 12 if y == 2026 else y + 1 + 2 / 12
    ax.barh(row, pool_end - 2014, left=2014, height=0.64, color="#9DB4D3")
    ax.barh(row, test_start - pool_end, left=pool_end, height=0.64, color="white", edgecolor="#999999", lw=0.5)
    ax.barh(row, test_end - test_start, left=test_start, height=0.64, color="#D9824A")
    ax.text(2013.9, row, str(y), ha="right", va="center", fontsize=6.2)
top = len(years) - 1
handles = [Patch(color="#9DB4D3", label="pool, split by each method"),
           Patch(facecolor="white", edgecolor="#999999", lw=0.5, label="gap"),
           Patch(color="#D9824A", label="final test period (every trading day)")]
ax.legend(handles=handles, loc="upper right", fontsize=6.2, frameon=False, handlelength=1.4, handletextpad=0.4,
          labelspacing=0.25, borderaxespad=0.0)
ax.set_xlim(2014, 2028.2)
ax.set_ylim(-0.6, top + 0.6)
ax.set_xticks(range(2014, 2028))
ax.set_xticklabels([str(t) for t in range(2014, 2028)], fontsize=6.2)
ax.tick_params(axis="x", length=2, pad=1.5)
ax.set_yticks([])
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
fig.subplots_adjust(left=0.06, right=0.995, top=0.995, bottom=0.15)
for ext in ("pdf", "png"):
    fig.savefig(f"results/design/fig_test_timeline.{ext}", dpi=220)
