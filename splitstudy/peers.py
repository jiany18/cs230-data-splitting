"""Builds each stock's 20 peers per date: 10 most return-correlated, 10 from its industry.

Uses the trailing 252 trading days of market-adjusted returns, up to that date's close.
Run once (about 15 minutes): .venv/bin/python -m splitstudy.peers
"""

import os
import time
import warnings

import numpy as np
import pandas as pd

PEERS = os.environ.get("PEERS_PATH", "data/processed/peers.parquet")
N_PEERS = 20
WINDOW = 252
MIN_OBS = 63
FIRST_DAILY = "2018-03-01"  # Final tests (yearly from 2018) are scored on every day.
COLS = [f"p{k}" for k in range(N_PEERS)]


def _date_peers(r, industry, size_rank):
    """(n, N_PEERS) positions of each stock's peers among the day's n stocks, -1 if none."""
    n, half = r.shape[1], N_PEERS // 2
    seen = np.isfinite(r)
    with warnings.catch_warnings():  # Stocks with no returns yet in the window.
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, sd = np.nanmean(r, 0), np.nanstd(r, 0)
    z = np.where(seen, (r - mu) / np.where(sd > 0, sd, 1.0), 0.0).astype(np.float32)
    common = seen.T.astype(np.float32) @ seen.astype(np.float32)
    corr = (z.T @ z) / np.maximum(common, 1.0)
    corr[common < MIN_OBS] = -np.inf
    np.fill_diagonal(corr, -np.inf)
    same = industry[:, None] == industry[None, :]
    np.fill_diagonal(same, False)
    # Same-industry candidates: correlated ones first, then the largest by market cap.
    ind = np.where(np.isfinite(corr), corr, -2.0 + 1e-3 * size_rank[None, :])
    ind = np.where(same, ind, -np.inf)

    def best(score, k):
        top = np.argpartition(-score, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(score, top, 1), axis=1)
        return np.take_along_axis(top, order, 1)

    k = min(N_PEERS + half, n - 1)
    by_corr, by_ind = best(corr, k), best(ind, k)
    out = np.full((n, N_PEERS), -1, np.int32)
    for i in range(n):
        picks = [j for j in by_corr[i, :half] if np.isfinite(corr[i, j])]
        for j in by_ind[i]:
            if len(picks) == N_PEERS or not np.isfinite(ind[i, j]):
                break
            if j not in picks:
                picks.append(j)
        for j in by_corr[i]:
            if len(picks) == N_PEERS or not np.isfinite(corr[i, j]):
                break
            if j not in picks:
                picks.append(j)
        out[i, : len(picks)] = picks
    return out


def build(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per (date, ticker) on the needed dates, with peer tickers p0..p19."""
    ret = panel.pivot(index="date", columns="ticker", values="ret_1d")
    ret = ret.sub(ret.mean(axis=1), axis=0)  # Net of the day's average return.
    dates = ret.index
    needed = np.sort(
        panel.loc[panel.is_month_end | (panel.date >= FIRST_DAILY), "date"].unique()
    )
    cols = {t: i for i, t in enumerate(ret.columns)}
    values = ret.to_numpy(np.float32)
    by_date = {d: g for d, g in panel.groupby("date")}
    out = []
    for d in needed:
        g = by_date[d].sort_values("ticker")
        tickers = g.ticker.to_numpy()
        end = dates.get_loc(d) + 1
        r = values[max(0, end - WINDOW) : end][:, [cols[t] for t in tickers]]
        industry = pd.factorize(g.famaindustry.fillna("none"))[0]
        size_rank = g.marketcap.rank(pct=True).fillna(0).to_numpy()
        pos = _date_peers(r, industry, size_rank)
        names = np.where(pos >= 0, tickers[pos.clip(0)], None)
        out.append(pd.DataFrame(names, columns=COLS).assign(date=d, ticker=tickers))
    return pd.concat(out, ignore_index=True)[["date", "ticker"] + COLS]


def positions(ctx: pd.DataFrame, peers: pd.DataFrame) -> np.ndarray:
    """(len(ctx), N_PEERS) positions of each row's peers within its date's rows, -1 if absent.

    ctx must be sorted by date, then ticker.
    """
    m = ctx[["date", "ticker"]].merge(peers, on=["date", "ticker"], how="left")
    cats = pd.Index(np.sort(ctx.ticker.unique()))
    codes = np.stack(
        [pd.Categorical(m[c], categories=cats).codes for c in COLS], 1
    ).astype(np.int64)
    own = pd.Categorical(ctx.ticker, categories=cats).codes.astype(np.int64)
    out = np.full(codes.shape, -1, np.int32)
    dates = ctx.date.to_numpy()
    starts = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    for s, e in zip(starts, np.r_[starts[1:], len(ctx)]):
        block, want = own[s:e], codes[s:e]
        pos = np.searchsorted(block, want).clip(0, e - s - 1)
        out[s:e] = np.where((want >= 0) & (block[pos] == want), pos, -1)
    return out


def load(path=PEERS) -> pd.DataFrame:
    return pd.read_parquet(path)


def with_peer_averages(panel: pd.DataFrame, features: list[str]):
    """Adds pavg_<input>, the peer mean of each input. Other dates stay NaN. Returns (panel, names)."""
    table = load()
    rows = panel[["date", "ticker"]].reset_index().merge(table, on=["date", "ticker"])
    vals = panel.set_index(["date", "ticker"])[features]
    sums = np.zeros((len(rows), len(features)))
    counts = np.zeros((len(rows), len(features)))
    for c in COLS:
        keys = pd.MultiIndex.from_arrays([rows.date, rows[c]])
        v = vals.reindex(keys).to_numpy(np.float64)
        ok = np.isfinite(v)
        sums += np.where(ok, v, 0.0)
        counts += ok
    names = [f"pavg_{f}" for f in features]
    avg = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan).astype(np.float32)
    out = panel.copy()
    out[names] = np.nan
    out.loc[rows["index"].to_numpy(), names] = avg
    return out, names


def main() -> None:
    t = time.time()
    panel = pd.read_parquet(
        "data/processed/panel.parquet",
        columns=[
            "ticker",
            "date",
            "ret_1d",
            "marketcap",
            "famaindustry",
            "is_month_end",
        ],
    )
    peers = build(panel)
    peers.to_parquet(PEERS, index=False)
    filled = peers[COLS].notna().sum(axis=1)
    print(
        f"{len(peers)} rows, {peers.date.nunique()} dates; "
        f"full lists {np.mean(filled == N_PEERS):.4f}; {time.time() - t:.0f} s"
    )


if __name__ == "__main__":
    main()
