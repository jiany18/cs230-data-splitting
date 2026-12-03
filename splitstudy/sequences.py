"""Monthly history for each row: the stock's inputs at its 23 previous month-ends."""

import os

import numpy as np
import pandas as pd

# Past month-ends per example. The row's own day makes 24 steps. CS230_HISTORY=47 gives 4 years.
HISTORY = int(os.environ.get("CS230_HISTORY", 23))


class MonthlyHistory:
    """Indexes every month-end row so any (ticker, date) row can look up its history."""

    def __init__(self, panel: pd.DataFrame, features: list[str]):
        me = panel[panel.is_month_end].sort_values(["ticker", "date"])
        x = me[features].fillna(0.5).to_numpy(np.float32)
        self.x = np.vstack([x, np.zeros((1, x.shape[1]), np.float32)])  # Last row pads.
        self.pad = len(x)
        tickers, dates = me.ticker.to_numpy(), me.date.to_numpy()
        starts = np.flatnonzero(np.r_[True, tickers[1:] != tickers[:-1]])
        ends = np.r_[starts[1:], len(me)]
        self._dates = {tickers[s]: dates[s:e] for s, e in zip(starts, ends)}
        self._rows = {tickers[s]: np.arange(s, e) for s, e in zip(starts, ends)}

    def history(self, df: pd.DataFrame) -> np.ndarray:
        """(len(df), HISTORY) row indices into self.x, oldest first, for month-ends before each date."""
        out = np.full((len(df), HISTORY), self.pad, dtype=np.int64)
        tickers, dates = df.ticker.to_numpy(), df.date.to_numpy()
        order = np.argsort(tickers, kind="stable")
        ts = tickers[order]
        starts = np.flatnonzero(np.r_[True, ts[1:] != ts[:-1]])
        for s, e in zip(starts, np.r_[starts[1:], len(ts)]):
            t, idx = ts[s], order[s:e]
            if t not in self._dates:
                continue
            pos = np.searchsorted(
                self._dates[t], dates[idx], side="left"
            )  # Strictly before.
            for k in range(1, HISTORY + 1):
                ok = pos - k >= 0
                out[idx[ok], HISTORY - k] = self._rows[t][pos[ok] - k]
        return out
