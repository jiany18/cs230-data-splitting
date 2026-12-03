"""Builds point-in-time earnings-surprise and market-condition inputs per stock and trading day.

A quarter counts for day d only if Sharadar's filing date is before d. Market inputs use the previous trading day's value.
Run: .venv/bin/python scripts/build_extra_features.py -> data/processed/extra_features.parquet
"""

import io
import pathlib

import numpy as np
import pandas as pd
import requests

RAW = pathlib.Path("data/raw")
OUT = pathlib.Path("data/processed/extra_features.parquet")
FRED = {"vix": "VIXCLS", "term": "T10Y2Y", "credit": "BAA10Y"}


def quarterly(tickers):
    q = pd.read_parquet(
        "data/parquet/fundamentals.parquet",
        columns=[
            "ticker",
            "dimension",
            "calendardate",
            "date",
            "eps",
            "revenue",
            "price",
        ],
        filters=[("dimension", "==", "ARQ")],
    )
    q = q[q.ticker.isin(tickers)].drop(columns="dimension")
    for c in ("calendardate", "date"):
        q[c] = pd.to_datetime(q[c]).astype("datetime64[ns]")
    q = q.sort_values(["ticker", "calendardate", "date"]).drop_duplicates(
        ["ticker", "calendardate"], keep="first"
    )
    g = q.groupby("ticker")
    lag4 = g[["calendardate", "eps", "revenue"]].shift(4)
    year = (q.calendardate - lag4.calendardate).dt.days.between(350, 380)
    q["eps_chg"] = (q.eps - lag4.eps).where(year)
    q["rev_chg"] = (q.revenue - lag4.revenue).where(year)
    for c, out in (("eps_chg", "sue_eps"), ("rev_chg", "sue_rev")):
        sd = g[c].transform(lambda s: s.shift(1).rolling(8, min_periods=4).std())
        q[out] = q[c] / sd.where(sd > 0)
    q["eps_chg_px"] = q.eps_chg / q.price.where(q.price > 0)
    lag1 = g[["calendardate", "eps_chg_px"]].shift(1)
    quarter = (q.calendardate - lag1.calendardate).dt.days.between(80, 100)
    q["eps_accel"] = (q.eps_chg_px - lag1.eps_chg_px).where(quarter)
    q["rev_growth_q"] = (q.revenue / lag4.revenue.where(lag4.revenue > 0) - 1).where(
        year
    )
    keep = ["sue_eps", "sue_rev", "eps_chg_px", "eps_accel", "rev_growth_q"]
    return q[["ticker", "date"] + keep].rename(columns={"date": "filed"}), keep


def fred(series):
    path = RAW / "fred" / f"{series}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
        path.write_bytes(requests.get(url, timeout=60).content)
    d = pd.read_csv(path)
    d.columns = ["date", "value"]
    d["date"] = pd.to_datetime(d.date)
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    return d.dropna().set_index("date").value


def percentile_vs_past(x, window=1260):
    """Share of the previous `window` days with a value at or below today's."""
    v = x.to_numpy()
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        past = v[max(0, i - window) : i]
        past = past[~np.isnan(past)]
        if len(past) >= 252 and not np.isnan(v[i]):
            out[i] = (past <= v[i]).mean()
    return pd.Series(out, index=x.index)


def market(calendar):
    spy = pd.read_parquet(
        "data/parquet/funds.parquet",
        columns=["ticker", "date", "closeadj"],
        filters=[("ticker", "==", "SPY")],
    )
    spy["date"] = pd.to_datetime(spy.date)
    px = spy.set_index("date").closeadj.sort_index().reindex(calendar).ffill()
    r = px.pct_change()
    raw = {
        "spy_ret63": px / px.shift(63) - 1,
        "spy_vol63": r.rolling(63).std() * np.sqrt(252),
    }
    for name, series in FRED.items():
        raw[name] = fred(series).reindex(calendar, method="ffill")
    m = pd.DataFrame(raw).shift(1)  # The previous trading day's value.
    pct = m.apply(percentile_vs_past)
    pct.columns = [f"r_mac_{c}" for c in pct.columns]
    return pd.concat([m.add_prefix("mac_"), pct], axis=1).rename_axis("date")


def main():
    panel = pd.read_parquet("data/processed/panel.parquet", columns=["ticker", "date"])
    calendar = pd.DatetimeIndex(np.sort(panel.date.unique()))
    q, cols = quarterly(set(panel.ticker))
    rows = panel.sort_values("date").reset_index(drop=True)
    q = q.dropna(subset=["filed"]).sort_values("filed")
    f = pd.merge_asof(
        rows,
        q,
        left_on="date",
        right_on="filed",
        by="ticker",
        allow_exact_matches=False,
    )
    pos = np.searchsorted(calendar.values, f.filed.values)
    days = np.searchsorted(calendar.values, f.date.values) - pos
    f["days_since_q"] = np.log1p(np.where(f.filed.notna(), days, np.nan))
    cols = cols + ["days_since_q"]
    print(
        f"quarterly inputs joined to {f.filed.notna().mean():.1%} of stock-days",
        flush=True,
    )
    ranks = f.groupby("date")[cols].rank(pct=True)
    ranks.columns = [f"r_sue_{c}" for c in cols]
    f = pd.concat([f[["ticker", "date"] + cols], ranks], axis=1)
    f = f.merge(market(calendar), left_on="date", right_index=True, how="left")
    f.to_parquet(OUT, index=False)
    print(
        f"{len(f):,} rows -> {OUT}; columns: {[c for c in f.columns if c.startswith('r_')]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
