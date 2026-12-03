"""Build the (stock, day) panel: top-2,000 universe, inputs, and beat-SPY labels."""

import json
import os
import pathlib
import time

import numpy as np
import pandas as pd

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "parquet"
OUT = DATA / "processed"

START = pd.Timestamp("2014-01-01")  # First example date.
HISTORY = pd.Timestamp("2012-01-01")  # Earliest data the inputs need.
UNIVERSE_SIZE = int(os.environ.get("UNIVERSE_SIZE", 2000))
UNIVERSE_SKIP = int(os.environ.get("UNIVERSE_SKIP", 0))  # 2000 with size 1000: stocks ranked 2,001-3,000.
NAME = os.environ.get("PANEL_NAME", "panel")  # Output data/processed/<NAME>.parquet.
HORIZONS = {"1d": 1, "63d": 63, "126d": 126}  # Trading days.
CATEGORIES = ["Domestic Common Stock", "Domestic Common Stock Primary Class"]

PRICE_FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "ret_126d",
    "ret_252d",
    "mom_12_1",
    "vol_21d",
    "vol_63d",
    "hi52",
    "log_dollar_vol",
    "beta_252d",
]
VALUE_FEATURES = [
    "log_mcap",
    "earnings_yield",
    "book_to_price",
    "sales_to_price",
    "ebitda_to_ev",
]
FUND_FEATURES = [
    "roe",
    "roa",
    "grossmargin",
    "netmargin",
    "de",
    "currentratio",
    "assetturnover",
    "rev_growth",
    "asset_growth",
    "fcf_yield",
]
FEATURES = PRICE_FEATURES + VALUE_FEATURES + FUND_FEATURES


def log(msg: str, t0: float = time.time()) -> None:
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def read(table: str, columns: list[str], filters=None) -> pd.DataFrame:
    df = pd.read_parquet(RAW / f"{table}.parquet", columns=columns, filters=filters)
    for c in ("date", "calendardate"):
        if c in df:
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    return df


def spy_prices() -> pd.Series:
    """SPY adjusted close, whose dates are the trading calendar."""
    spy = read(
        "funds",
        ["date", "closeadj"],
        [("ticker", "==", "SPY"), ("date", ">=", HISTORY.date())],
    )
    return spy.set_index("date")["closeadj"].sort_index()


def universe(cal: pd.DatetimeIndex, eligible: pd.Index) -> pd.DataFrame:
    """Each day's largest eligible stocks by market cap, with that day's valuation ratios."""
    d = read(
        "daily",
        ["ticker", "date", "marketcap", "pe", "pb", "ps", "evebitda"],
        [("date", ">=", START.date())],
    )
    d = d[d.ticker.isin(eligible) & d.date.isin(cal) & d.marketcap.notna()]
    rank = d.groupby("date")["marketcap"].rank(ascending=False, method="first")
    u = d[(rank > UNIVERSE_SKIP) & (rank <= UNIVERSE_SKIP + UNIVERSE_SIZE)].reset_index(drop=True)
    u["log_mcap"] = np.log(u.marketcap)
    # Inverting P/E-style ratios keeps them monotone when earnings are negative.
    for src, dst in [
        ("pe", "earnings_yield"),
        ("pb", "book_to_price"),
        ("ps", "sales_to_price"),
        ("evebitda", "ebitda_to_ev"),
    ]:
        u[dst] = (1 / u[src]).replace([np.inf, -np.inf], np.nan)
    return u.drop(columns=["pe", "pb", "ps", "evebitda"])


def price_matrices(tickers: list[str], cal: pd.DatetimeIndex, delisted: np.ndarray):
    """Dates x tickers adjusted close (held as cash after delisting) and dollar volume."""
    s = read(
        "stocks",
        ["ticker", "date", "closeadj", "close", "volume"],
        [("ticker", "in", tickers), ("date", ">=", HISTORY.date())],
    )
    px = s.pivot(index="date", columns="ticker", values="closeadj")
    px = px.reindex(index=cal, columns=tickers)
    s["dollar_vol"] = s.close * s.volume
    dv = s.pivot(index="date", columns="ticker", values="dollar_vol")
    dv = dv.reindex(index=cal, columns=tickers)
    # A delisted stock holds its last price as cash. A listed stock stops at its last price.
    last = pd.to_datetime(px.apply(pd.Series.last_valid_index)).to_numpy()
    after_last = cal.to_numpy()[:, None] > last[None, :]
    ff = px.ffill().mask(after_last & ~delisted[None, :])
    return ff, dv


def price_features(ff: pd.DataFrame, dv: pd.DataFrame, spy: pd.Series) -> dict:
    # Ratios of adjusted closes are point-in-time, adjusted price levels are not.
    ret = ff / ff.shift(1) - 1
    feats = {f"ret_{k}d": ff / ff.shift(k) - 1 for k in (1, 5, 21, 63, 126, 252)}
    feats["mom_12_1"] = ff.shift(21) / ff.shift(252) - 1
    feats["vol_21d"] = ret.rolling(21).std()
    feats["vol_63d"] = ret.rolling(63).std()
    feats["hi52"] = ff / ff.rolling(252).max()
    with np.errstate(divide="ignore"):  # Zero volume becomes -inf, then NaN.
        feats["log_dollar_vol"] = np.log(dv.rolling(21, min_periods=10).mean())
    m = spy / spy.shift(1) - 1
    cov = ret.mul(m, axis=0).rolling(252).mean() - ret.rolling(252).mean().mul(
        m.rolling(252).mean(), axis=0
    )
    feats["beta_252d"] = cov.div(m.rolling(252).var(ddof=0), axis=0)
    return feats


def labels(ff: pd.DataFrame, spy: pd.Series) -> tuple[dict, dict]:
    """1 if the stock's forward return beats SPY's over the horizon, else 0."""
    out, ends = {}, {}
    for name, h in HORIZONS.items():
        fwd = ff.shift(-h) / ff - 1
        spy_fwd = spy.shift(-h) / spy - 1
        y = fwd.gt(spy_fwd, axis=0).astype("float32").where(fwd.notna())
        y[spy_fwd.isna().to_numpy()] = np.nan  # Window runs past the data end.
        out[f"y_{name}"], out[f"fwd_ret_{name}"] = y, fwd
        ends[f"end_{name}"] = pd.Series(ff.index).shift(-h).to_numpy()
    return out, ends


def fundamentals(tickers: list[str]) -> pd.DataFrame:
    """As-reported trailing-twelve-month financials, keyed by filing date."""
    cols = [
        "roe",
        "roa",
        "grossmargin",
        "netmargin",
        "de",
        "currentratio",
        "assetturnover",
        "revenue",
        "assets",
        "fcf",
    ]
    f = read(
        "fundamentals",
        ["ticker", "date", "calendardate"] + cols,
        [("dimension", "==", "ART"), ("ticker", "in", tickers)],
    )
    prev = f[["ticker", "calendardate", "revenue", "assets"]].copy()
    prev["calendardate"] += pd.DateOffset(years=1)
    prev = prev.drop_duplicates(["ticker", "calendardate"])
    f = f.merge(prev, on=["ticker", "calendardate"], how="left", suffixes=("", "_prev"))
    with np.errstate(divide="ignore", invalid="ignore"):
        f["rev_growth"] = f.revenue / f.revenue_prev - 1
        f["asset_growth"] = f.assets / f.assets_prev - 1
    f = f.replace([np.inf, -np.inf], np.nan).rename(columns={"date": "filed"})
    keep = ["ticker", "filed", "fcf"] + [c for c in FUND_FEATURES if c in f]
    return f.sort_values(["filed", "calendardate"])[keep]


def build() -> pd.DataFrame:
    spy = spy_prices()
    cal = spy.index
    meta = read(
        "tickers",
        ["table", "ticker", "category", "isdelisted", "famaindustry", "sicsector"],
    )
    meta = meta[(meta.table == "SF1") & meta.category.isin(CATEGORIES)]
    meta = meta.drop(columns="table").set_index("ticker")
    log(f"calendar {cal[0].date()} to {cal[-1].date()}; {len(meta):,} eligible tickers")

    u = universe(cal, meta.index)
    tickers = sorted(u.ticker.unique())
    log(f"universe: {len(u):,} stock-days, {len(tickers):,} tickers")

    delisted = meta.loc[tickers, "isdelisted"].eq("Y").to_numpy()
    ff, dv = price_matrices(tickers, cal, delisted)
    mats = price_features(ff, dv, spy)
    lab, ends = labels(ff, spy)
    mats |= lab
    log("price features and labels computed")

    ri = cal.get_indexer(u.date)
    ci = pd.Index(tickers).get_indexer(u.ticker)
    assert (ri >= 0).all() and (ci >= 0).all()
    for name, mat in mats.items():
        u[name] = mat.to_numpy(dtype="float32")[ri, ci]
    for name, e in ends.items():
        u[name] = e[ri]

    # Strictly earlier filings only: a filing dated t may land after the close.
    f = fundamentals(tickers)
    u = pd.merge_asof(
        u.sort_values("date"),
        f,
        left_on="date",
        right_on="filed",
        by="ticker",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=400),
    )
    u["fcf_yield"] = u.fcf / (u.marketcap * 1e6)  # Market cap is in USD millions.
    u = u.drop(columns="fcf")
    log(f"financials joined to {u.filed.notna().mean():.1%} of rows")

    u["month"] = u.date.dt.month.astype("int8")
    # A month-end is a day whose next trading day is in a new month, so the
    # unfinished current month never counts.
    month_ends = cal[:-1][cal[:-1].month != cal[1:].month]
    u["is_month_end"] = u.date.isin(month_ends)
    u = u.join(meta, on="ticker")
    u[FEATURES] = u[FEATURES].replace([np.inf, -np.inf], np.nan).astype("float32")
    g = u.groupby("date")
    for c in FEATURES:
        u[f"r_{c}"] = g[c].rank(pct=True).astype("float32")
    log("ranks computed")
    return u.sort_values(["date", "ticker"]).reset_index(drop=True)


def check(u: pd.DataFrame) -> dict:
    """Leakage and sanity checks, raising on hard failures."""
    joined = u.filed.notna()
    assert (u.filed[joined] < u.date[joined]).all(), "filing on/after its row date"
    per_day = u.groupby("date").size()
    assert per_day.max() <= UNIVERSE_SIZE

    # Recompute a sample straight from the raw table to catch indexing bugs.
    sample = u[u.end_63d.notna() & (u.isdelisted == "N")].sample(300, random_state=1)
    s = read(
        "stocks",
        ["ticker", "date", "closeadj"],
        [("ticker", "in", sorted(sample.ticker.unique()))],
    )
    by_ticker = {t: g.set_index("date")["closeadj"] for t, g in s.groupby("ticker")}
    spy = spy_prices()
    checked, errs = 0, []
    for row in sample.itertuples():
        p = by_ticker[row.ticker].reindex(spy.index)
        i = spy.index.get_loc(row.date)
        if p.iloc[[i - 21, i, i + 63]].isna().any():
            continue  # Halted on one of these days, so forward-fill would differ.
        ret21 = p.iloc[i] / p.iloc[i - 21] - 1
        y63 = float(p.iloc[i + 63] / p.iloc[i] > spy.iloc[i + 63] / spy.iloc[i])
        errs.append((abs(ret21 - row.ret_21d) > 1e-4, y63 != row.y_63d))
        checked += 1
    bad_ret, bad_y = np.array(errs).sum(axis=0)
    assert bad_ret == 0 and bad_y == 0, (
        f"recompute mismatch: ret {bad_ret}, label {bad_y}"
    )

    year = u.date.dt.year
    summary = {
        "rows": len(u),
        "month_end_rows": int(u.is_month_end.sum()),
        "tickers": int(u.ticker.nunique()),
        "delisted_tickers": int(u.loc[u.isdelisted == "Y", "ticker"].nunique()),
        "dates": [str(u.date.min().date()), str(u.date.max().date())],
        "stocks_per_day": [int(per_day.min()), int(per_day.max())],
        "label_rate_by_year": {
            k: u.groupby(year)[f"y_{k}"]
            .mean()
            .astype(float)
            .round(3)
            .dropna()
            .to_dict()
            for k in HORIZONS
        },
        "last_labeled_date": {
            k: str(u.loc[u[f"y_{k}"].notna(), "date"].max().date()) for k in HORIZONS
        },
        "missing_rate": u[FEATURES].isna().mean().astype(float).round(3).to_dict(),
        "recompute_check": f"{checked} sampled rows match the raw prices",
    }
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    u = build()
    summary = check(u)
    suffix = "" if NAME == "panel" else NAME.removeprefix("panel")
    u.to_parquet(OUT / f"{NAME}.parquet", compression="zstd", index=False)
    (OUT / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    log(f"wrote {OUT / f'{NAME}.parquet'} ({len(u):,} rows x {u.shape[1]} columns)")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "missing_rate"},
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
