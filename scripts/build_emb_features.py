"""Builds 16 news-embedding inputs: PCA of FinBERT [CLS] vectors, averaged per stock over 63 days, then ranked.
The PCA is fitted only on articles published before March 2025, so the 2025-2026 tests play no part.
  .venv/bin/python scripts/build_emb_features.py  # writes data/processed/emb_features.parquet
"""

import glob
import pathlib
import sys

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from build_news_features import load_news

SCORES = pathlib.Path("data/processed/news_scores/massive_news")
OUT = pathlib.Path("data/processed/emb_features.parquet")
N_PC, WINDOW = 16, 63
FIT_END = pd.Timestamp("2025-03-01")


def embeddings():
    ids, vecs = [], []
    for f in sorted(glob.glob(str(SCORES / "*.parquet"))):
        s = pd.read_parquet(f)  # Empty months have no id column.
        if len(s) and "id" in s:
            ids.append(s.id.to_numpy())
            vecs.append(np.load(f.replace(".parquet", "_emb.npy")))
    return pd.Index(np.concatenate(ids)), np.concatenate(vecs)


def main():
    panel = pd.read_parquet("data/processed/panel.parquet", columns=["ticker", "date"])
    calendar = pd.DatetimeIndex(np.sort(panel.date.unique()))
    tickers = np.sort(panel.ticker.unique())
    news = load_news(calendar, set(tickers))[["id", "ticker", "day"]]
    ids, emb = embeddings()
    print(
        f"{len(ids):,} article embeddings; {len(news):,} article-stock pairs",
        flush=True,
    )
    first_day = news.groupby("id").day.min()
    fit_ids = first_day[first_day < FIT_END].index
    rows = ids.get_indexer(fit_ids)
    rng = np.random.default_rng(0)
    sample = rng.choice(
        rows[rows >= 0], size=min(200_000, int((rows >= 0).sum())), replace=False
    )
    pca = PCA(N_PC, random_state=0).fit(emb[sample].astype(np.float32))
    print(
        f"PCA on {len(sample):,} pre-2025 articles: {pca.explained_variance_ratio_.sum():.1%} of variance",
        flush=True,
    )
    z = pca.transform(emb.astype(np.float32)).astype(np.float32)
    zp = z[ids.get_indexer(news.id)]
    ok = ids.get_indexer(news.id) >= 0
    news, zp = news[ok], zp[ok]

    t_pos = pd.Index(tickers).get_indexer(news.ticker)
    d_pos = calendar.get_indexer(pd.to_datetime(news.day))
    keep = (t_pos >= 0) & (d_pos >= 0)
    t_pos, d_pos, zp = t_pos[keep], d_pos[keep], zp[keep]
    count = np.zeros((len(calendar), len(tickers)), np.float32)
    np.add.at(count, (d_pos, t_pos), 1)
    n_roll = pd.DataFrame(count).rolling(WINDOW, min_periods=1).sum().to_numpy()
    cols = {}
    for k in range(N_PC):
        s = np.zeros((len(calendar), len(tickers)), np.float32)
        np.add.at(s, (d_pos, t_pos), zp[:, k])
        s_roll = pd.DataFrame(s).rolling(WINDOW, min_periods=1).sum().to_numpy()
        mean = np.where(n_roll > 0, s_roll / np.maximum(n_roll, 1), np.nan)
        cols[f"emb_pc{k + 1}"] = mean.ravel()
    f = pd.DataFrame(cols)
    f["date"] = np.repeat(calendar.values, len(tickers))
    f["ticker"] = np.tile(tickers, len(calendar))
    f = panel.merge(f, on=["date", "ticker"], how="left")
    f.loc[f.date < pd.Timestamp("2021-04-01"), list(cols)] = np.nan  # Before the feed.
    ranks = f.groupby("date")[list(cols)].rank(pct=True)
    ranks.columns = [f"r_{c}" for c in cols]
    f = pd.concat([f, ranks.astype("float32")], axis=1)
    f.to_parquet(OUT, index=False)
    cover = f.loc[f.date >= "2021-04-01", "emb_pc1"].notna().mean()
    print(
        f"{len(f):,} rows -> {OUT}; coverage since April 2021 {cover:.1%}", flush=True
    )


if __name__ == "__main__":
    main()
