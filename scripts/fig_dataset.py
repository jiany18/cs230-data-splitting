"""Dataset figure: stocks per month end, the 63-day return distribution, and news and 8-K counts per month.

  .venv/bin/python scripts/fig_dataset.py  ->  results/figures/fig_dataset.{png,pdf}
"""

import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.stats import skew  # noqa: E402

OUT = Path("results/figures")


def month_end_rows():
    p = pd.read_parquet(
        "data/processed/panel.parquet", columns=["date", "ticker", "fwd_ret_63d"]
    )
    last = p.groupby(p.date.dt.to_period("M")).date.transform("max")
    return p, p[p.date == last]


def text_counts():
    files = [f for f in sorted(glob.glob("data/raw/massive_news/*.parquet"))
             if "id" in pq.read_schema(f).names]  # Empty months have no columns.
    news = pd.concat(pd.read_parquet(f, columns=["id", "published_utc"]) for f in files)
    news = news.drop_duplicates("id")
    n = (
        pd.to_datetime(news.published_utc, utc=True)
        .dt.tz_localize(None)
        .dt.to_period("M")
        .value_counts()
    )
    k8 = pd.read_parquet("data/raw/edgar/8k_index.parquet")
    col = next(
        c for c in ("filingDate", "filed", "date") if c in k8.columns
    )
    f = pd.to_datetime(k8[col]).dt.to_period("M").value_counts()
    return n.sort_index(), f.sort_index(), len(news), len(k8)


def main():
    panel, me = month_end_rows()
    news, k8, n_news, n_k8 = text_counts()
    fig, ax = plt.subplots(1, 3, figsize=(11, 2.8))

    q = me.groupby("date").fwd_ret_63d.quantile([0.1, 0.5, 0.9]).unstack()
    ax[0].fill_between(q.index, q[0.1], q[0.9], color="#9dc3e6", lw=0, label="10th-90th percentile")
    ax[0].plot(q.index, q[0.5], color="#1f4e79", lw=1, label="median")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_title("(a) 63-day return across stocks")
    ax[0].legend(fontsize=7, loc="upper left", frameon=False)
    ax[0].text(0.03, 0.04, f"2,000 largest stocks each day; {panel.ticker.nunique():,} in all",
               transform=ax[0].transAxes, fontsize=7)

    r = me.fwd_ret_63d.dropna()
    ax[1].hist(r.clip(-1, 2), bins=120, color="#1f4e79")
    ax[1].set_yscale("log")
    ax[1].set_title("(b) 63-day return (month ends)")
    ax[1].set_xlabel("return (clipped to -100%, +200%)")
    ax[1].text(
        0.62,
        0.50,
        f"mean {r.mean():+.1%}\nmedian {r.median():+.1%}\nSD {r.std():.1%}\n"
        f"skew {skew(r):.1f}",
        transform=ax[1].transAxes,
        fontsize=8,
    )

    idx = pd.period_range("2013-01", news.index.max(), freq="M")
    t = idx.to_timestamp()
    ax[2].plot(
        t,
        k8.reindex(idx, fill_value=0).to_numpy(),
        color="#7f7f7f",
        label=f"8-K filings ({n_k8:,})",
    )
    ax[2].plot(
        t,
        news.reindex(idx, fill_value=0).to_numpy(),
        color="#c55a11",
        label=f"news articles ({n_news:,})",
    )
    ax[2].axvspan(pd.Timestamp("2024-07-01"), pd.Timestamp("2026-07-01"), color="#f2f2f2", lw=0)
    ax[2].text(pd.Timestamp("2024-08-01"), ax[2].get_ylim()[1] * 0.80, "no Zacks\narticles", fontsize=7)
    ax[2].set_title("(c) Text per month")
    ax[2].legend(fontsize=7, loc="upper left", frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_dataset.{ext}", dpi=170, bbox_inches="tight")
    print(
        f"stocks {panel.ticker.nunique()}, stock-days {len(panel)}, month-end rows {len(me)}, "
        f"dates {panel.date.min().date()} to {panel.date.max().date()}"
    )
    print(
        f"63-day return: mean {r.mean():.4f}, median {r.median():.4f}, SD {r.std():.4f}, skew {skew(r):.2f}, "
        f"share > +50% {np.mean(r > 0.5):.4f}, share < -50% {np.mean(r < -0.5):.4f}"
    )
    print(
        f"news {n_news} (first month {news.index.min()}), 8-K {n_k8} (first month {k8.index.min()})"
    )


if __name__ == "__main__":
    main()
