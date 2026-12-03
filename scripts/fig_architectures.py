"""Architecture diagrams of the MLP and the Transformer, for the report.

  .venv/bin/python scripts/fig_architectures.py
Writes results/figures/fig_mlp_architecture.{png,pdf} and fig_transformer_architecture.{png,pdf}.
"""

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = pathlib.Path("results/figures")


def save(fig, name):
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None} if ext == "pdf" else {}
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight", metadata=meta)
    plt.close(fig)


def mlp():
    """Layers d -> 64 -> 32 -> 1, with dots for neurons not drawn."""
    layers = [
        ("Input", "d ranked inputs\n(27, up to 66)", 6),
        ("Hidden 1", "64 units\nReLU, dropout 0.2", 5),
        ("Hidden 2", "32 units\nReLU, dropout 0.2", 4),
        ("Output", "1 unit (linear)\npredicted 63-day\n% return", 1),
    ]
    xs = [0, 2.2, 4.4, 6.6]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    pos = []
    for x, (_, _, n) in zip(xs, layers):
        ys = [(k - (n - 1) / 2) * 0.62 for k in range(n)]
        pos.append([(x, y) for y in ys])
    for a, b in zip(pos[:-1], pos[1:]):
        for xa, ya in a:
            for xb, yb in b:
                ax.plot([xa, xb], [ya, yb], color="#B0B0B0", lw=0.6, zorder=1)
    colors = ["#DD8452", "#4C72B0", "#4C72B0", "#55A868"]
    for (title, sub, n), pts, c in zip(layers, pos, colors):
        for x, y in pts:
            ax.add_patch(plt.Circle((x, y), 0.17, color=c, zorder=2))
        if n > 1:  # More neurons than drawn.
            top = max(y for _, y in pts)
            ax.text(
                pts[0][0], top + 0.42, "\u22ee", ha="center", va="center", fontsize=13
            )
        ax.text(pts[0][0], -2.25, title, ha="center", fontsize=10, weight="bold")
        ax.text(pts[0][0], -2.55, sub, ha="center", va="top", fontsize=8.5)
    ax.set_xlim(-0.8, 7.4)
    ax.set_ylim(-3.6, 2.4)
    ax.axis("off")
    ax.set_title("MLP: fully connected 64-32 network (5 seeds averaged)", fontsize=10.5)
    save(fig, "fig_mlp_architecture")


def box(ax, x, y, w, h, text, color, fontsize=8.5):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=color,
            ec="#333333",
            lw=0.8,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate(
        "", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1, color="#333333")
    )


def transformer():
    """Monthly input vectors -> projection + positions -> 2 encoder layers -> last step -> output."""
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    steps = ["$t-23$", "$t-22$", "\u2026", "$t-1$", "$t$"]
    for k, s in enumerate(steps):
        x = 0.7 + 1.2 * k
        box(ax, x, 0.35, 0.95, 0.5, f"inputs\n{s}", "#F6D7C3", 7.5)
        if s != "\u2026":
            arrow(ax, x, 0.62, x, 1.05)
    box(ax, 3.1, 1.32, 5.9, 0.45, "linear projection to 32 dimensions + learned position embedding", "#DDE6F3")
    arrow(ax, 3.1, 1.56, 3.1, 1.88)
    box(ax, 3.1, 2.35, 5.9, 0.85,
        "Transformer encoder (2 layers): 4-head self-attention\n"
        "softmax$(QK^\\top/\\sqrt{d_k})V$, feed-forward 64, dropout 0.1", "#B9CBE6")
    arrow(ax, 5.5, 2.79, 5.5, 3.2)
    box(ax, 5.5, 3.45, 1.4, 0.45, "last step $h_t$", "#DDE6F3")
    arrow(ax, 6.22, 3.45, 6.7, 3.45)
    box(ax, 7.55, 3.45, 1.6, 0.6, "linear head:\n63-day % return", "#CFE8D3")
    ax.text(3.1, -0.2, "each step: the stock's ranked inputs at a month-end, plus the averages of its 20 related "
            "stocks\n(23 past month-ends, then the prediction day $t$; missing months are masked)",
            ha="center", va="top", fontsize=8)
    ax.set_xlim(-0.1, 8.5)
    ax.set_ylim(-0.9, 4.0)
    ax.axis("off")
    ax.set_title("Transformer over the stock's last 24 monthly input vectors (3 seeds averaged)", fontsize=10.5)
    save(fig, "fig_transformer_architecture")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mlp()
    transformer()
    print("figures ->", OUT)
