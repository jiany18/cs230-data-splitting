"""Why the gap: each month-end row's label covers the next 63 trading days (about 3 months),
so training rows from the 3 months before a test period have labels that run into it.

Run: .venv/bin/python scripts/fig_label_overlap.py  ->  results/figures/fig_label_overlap.{png,pdf}
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov"]
TEST = 6.15  # The test period starts just after the end-of-June row.


def main():
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    rows = (
        [(k, "train") for k in range(1, 4)]
        + [(k, "gap") for k in range(4, 7)]
        + [(7, "test"), (8, "test")]
    )
    style = {
        "train": dict(facecolor="#4C72B0"),
        "gap": dict(facecolor="#d9d9d9", hatch="////", edgecolor="#8c8c8c"),
        "test": dict(facecolor="#55A868"),
    }
    for y, (k, kind) in enumerate(reversed(rows)):
        start = k - 1 + 1.0  # Row dated at the end of month k.
        ax.barh(y, 3, left=start, height=0.6, **style[kind])
        ax.plot(start, y, "ko", ms=3)
    ax.axvline(TEST, color="k", ls="--", lw=1)
    ax.text(TEST - 0.08, len(rows) - 0.4, "test period starts", fontsize=7, va="top", ha="right")
    ax.set_yticks([])
    ax.set_xticks(range(1, len(MONTHS) + 1))
    ax.set_xticklabels([f"end\n{m}" for m in MONTHS], fontsize=7)
    ax.set_xlim(0.8, 11.2)
    handles = [
        plt.Rectangle((0, 0), 1, 1, **style[k]) for k in ("train", "gap", "test")
    ]
    ax.legend(
        handles,
        [
            "training row: label ends before the test",
            "label runs into the test: dropped with the gap",
            "test row",
        ],
        fontsize=7,
        loc="upper right",
        frameon=False,
    )
    ax.set_title(
        "Each dot is a month-end row; its bar is the 63 trading days its label covers",
        fontsize=8,
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = Path("results/figures")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_label_overlap.{ext}", dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    main()
