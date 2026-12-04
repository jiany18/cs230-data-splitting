"""Five models side by side: the shuffled split's estimate, multi-period's estimate and the actual IC, nine-test means.

  .venv/bin/python scripts/fig_model_leak.py   ->  results/design/fig_model_leak.{pdf,png}
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "scripts")
import seq_nine_tables as s  # noqa: E402

ests, acts = s.load()
models = list(acts.columns)
rows = []
for m in models:
    e = ests[m]
    per = e.groupby(["method", "window"]).ic.mean().unstack()
    rows.append((per.loc["random_rows"].mean(), per.loc["multi_period_gap"].mean(), acts[m].mean()))
rows = np.array(rows)
fig, ax = plt.subplots(figsize=(2.67, 1.62))  # printed size: half the text width
x = np.arange(len(models))
w = 0.26
bars = [("random rows: estimate", "#C44E52"), ("multi-period: estimate", "#55A868"),
        ("actual IC (final test)", "#4C4C4C")]
for k, (label, color) in enumerate(bars):
    ax.bar(x + (k - 1) * w, rows[:, k], w, label=label, color=color)
for i, v in enumerate(rows[:, 0]):
    ax.text(x[i] - w, v + 0.004, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color="#C44E52")
ax.set_xticks(x)
ax.set_xticklabels([{"Transformer": "Transf."}.get(m, m) for m in models], fontsize=7)
ax.set_ylabel("IC, mean of the 9 test years", fontsize=7)
ax.tick_params(axis="both", labelsize=7, length=2, pad=1.5)
ax.set_ylim(0, rows.max() * 1.32)
ax.legend(fontsize=6.5, frameon=False, loc="upper left", handlelength=1.0, borderaxespad=0.1, labelspacing=0.3)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(f"results/design/fig_model_leak.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.02)
print({m: tuple(np.round(r, 3)) for m, r in zip(models, rows)})
