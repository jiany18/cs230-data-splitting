"""Build point-in-time news and SEC 8-K inputs per stock and trading day.

A story or filing after 4:00 PM New York time counts for the next trading day.
.venv/bin/python scripts/build_news_features.py  -> data/processed/news_features.parquet
"""

import glob
import pathlib

import numpy as np
import pandas as pd

RAW = pathlib.Path("data/raw")
SCORES = pathlib.Path("data/processed/news_scores/massive_news")
OUT = pathlib.Path("data/processed/news_features.parquet")
NEWS_START = pd.Timestamp("2021-04-01")
STEADY = {"GlobeNewswire Inc.", "The Motley Fool"}
WINDOWS = [21, 63, 126]
ITEMS = {
    "202": "earnings",
    "502": "exec_change",
    "101": "agreement",
    "201": "acquisition",
    "205": "restructuring",
    "206": "impairment",
    "103": "bankruptcy",
    "301": "delisting",
    "401": "auditor_change",
    "402": "non_reliance",
    "701": "reg_fd",
    "801": "other_event",
}


def trading_day(ts_utc, calendar):
    """Trading day each UTC timestamp counts for, under the 4 PM New York cutoff."""
    ny = pd.DatetimeIndex(ts_utc).tz_convert("America/New_York")
    day = ny.tz_localize(None).normalize()
    day = day + pd.to_timedelta((ny.hour >= 16).astype(int), unit="D")
    pos = np.searchsorted(calendar.values, day.values)  # First trading day on or after.
    out = np.full(len(day), np.datetime64("NaT"), "datetime64[ns]")
    ok = pos < len(calendar)
    out[ok] = calendar.values[pos[ok]]
    return out


def ticker_resolver():
    """Maps (ticker at publication, date) to Sharadar's current ticker."""
    a = pd.read_parquet(
        RAW.parent / "parquet/actions.parquet",
        columns=["date", "action", "ticker", "contraticker"],
    )
    ch = a[a.action == "tickerchangefrom"].dropna(subset=["contraticker"])
    ch = ch.assign(date=pd.to_datetime(ch.date)).sort_values("date")
    events = {
        old: list(zip(g.date.values, g.ticker.values))
        for old, g in ch.groupby("contraticker")
    }

    def resolve(ticker, when):
        cur, cutoff = ticker, np.datetime64(when)
        for _ in range(10):  # Follow chains of renames forward in time.
            nxt = [(d, new) for d, new in events.get(cur, []) if d > cutoff]
            if not nxt:
                return cur
            cutoff, cur = nxt[0]
        return cur

    return events, resolve


def load_news(calendar, universe):
    rows = [
        pd.read_parquet(f)
        for f in sorted(glob.glob(str(RAW / "massive_news/*.parquet")))
    ]
    d = pd.concat([r for r in rows if len(r)], ignore_index=True).drop_duplicates("id")
    s = [pd.read_parquet(f) for f in sorted(glob.glob(str(SCORES / "*.parquet")))]
    s = (
        pd.concat([x for x in s if len(x)], ignore_index=True)
        if s
        else pd.DataFrame(columns=["id"])
    )
    d = d.merge(s, on="id", how="left")
    d["day"] = trading_day(pd.to_datetime(d.published_utc, utc=True), calendar)
    d = d.explode("tickers").dropna(subset=["tickers", "day"])
    events, resolve = ticker_resolver()
    need = d.tickers.isin(events.keys())
    pairs = d.loc[need, ["tickers", "day"]].drop_duplicates()
    mapped = {(t, w): resolve(t, w) for t, w in zip(pairs.tickers, pairs.day)}
    d.loc[need, "tickers"] = [
        mapped[(t, w)] for t, w in zip(d.loc[need, "tickers"], d.loc[need, "day"])
    ]
    d = d[d.tickers.isin(universe)].rename(columns={"tickers": "ticker"})
    d["sent"] = d.p_pos - d.p_neg
    d["neg"] = (d.p_neg > 0.5).astype(float).where(d.p_neg.notna())
    return d


def rolling_block(daily, calendar, tickers, prefix):
    """daily: (day, ticker, n, n_scored, sent_sum, neg_sum) -> rolling features (long)."""
    full = pd.MultiIndex.from_product([calendar, tickers], names=["day", "ticker"])
    g = daily.set_index(["day", "ticker"]).reindex(full, fill_value=0.0)
    wide = {c: g[c].unstack("ticker") for c in ["n", "n_scored", "sent_sum", "neg_sum"]}
    out = {}
    for k in WINDOWS:
        roll = {c: w.rolling(k, min_periods=1).sum() for c, w in wide.items()}
        out[f"{prefix}_n_{k}"] = np.log1p(roll["n"])
        out[f"{prefix}_sent_{k}"] = roll["sent_sum"] / roll["n_scored"].where(
            roll["n_scored"] > 0
        )
        out[f"{prefix}_neg_{k}"] = roll["neg_sum"] / roll["n_scored"].where(
            roll["n_scored"] > 0
        )
    out[f"{prefix}_trend"] = out[f"{prefix}_sent_21"] - out[f"{prefix}_sent_63"]
    n21 = wide["n"].rolling(21, min_periods=1).sum()
    # The pace counts only days with coverage, so the first year isn't a copy of n21.
    covered = wide["n"].copy()
    covered[covered.index < NEWS_START] = np.nan
    pace = covered.rolling(252, min_periods=63).mean() * 21
    out[f"{prefix}_abn"] = np.log1p(n21) - np.log1p(pace)
    days = pd.DataFrame(
        np.arange(len(calendar))[:, None].repeat(len(tickers), 1),
        index=calendar,
        columns=wide["n"].columns,
    )
    seen = days.where(wide["n"].gt(0)).ffill()
    start = int(np.searchsorted(calendar, NEWS_START))
    # Never covered: as long a wait as possible, not missing (models fill missing with 0.5).
    out[f"{prefix}_days_since"] = np.log1p(
        (days - seen).fillna(days - start + 1).clip(lower=0)
    )
    f = pd.concat({k: v.stack(future_stack=True) for k, v in out.items()}, axis=1)
    return f.rename_axis(["day", "ticker"])


def news_features(news, calendar, tickers):
    blocks = []
    for name, sub in [("all", news), ("steady", news[news.publisher.isin(STEADY)])]:
        daily = (
            sub.groupby(["day", "ticker"])
            .agg(
                n=("id", "size"),
                n_scored=("sent", "count"),
                sent_sum=("sent", "sum"),
                neg_sum=("neg", "sum"),
            )
            .reset_index()
        )
        b = rolling_block(daily, calendar, tickers, f"news_{name}")
        blocks.append(b)
    f = pd.concat(blocks, axis=1)
    f.loc[f.index.get_level_values("day") < NEWS_START] = np.nan
    return f


def filing_features(calendar, tickers):
    k8 = pd.read_parquet(RAW / "edgar/8k_index.parquet")
    tc = pd.read_parquet(RAW / "edgar/ticker_cik.parquet")
    tc["cik"] = tc.cik.astype(int)
    k8 = k8.merge(tc, on="cik")
    k8 = k8[k8.ticker.isin(tickers)]
    k8["day"] = trading_day(pd.to_datetime(k8.acceptanceDateTime, utc=True), calendar)
    k8 = k8.dropna(subset=["day"])
    codes = k8["items"].fillna("").str.replace(".", "", regex=False)
    cols = {"all": np.ones(len(k8))}
    for code, name in ITEMS.items():
        cols[name] = codes.str.contains(rf"(?:^|,){code}(?:,|$)", regex=True).to_numpy(
            float
        )
    daily = pd.DataFrame(cols).assign(day=k8.day.values, ticker=k8.ticker.values)
    daily = daily.groupby(["day", "ticker"]).sum()
    full = pd.MultiIndex.from_product([calendar, tickers], names=["day", "ticker"])
    daily = daily.reindex(full, fill_value=0.0)
    out = {}
    for c in cols:
        w = daily[c].unstack("ticker")
        for k in [21, 63]:
            out[f"k8_{c}_{k}"] = w.rolling(k, min_periods=1).sum()
    earn = daily["earnings"].unstack("ticker")
    days = pd.DataFrame(
        np.arange(len(calendar))[:, None].repeat(earn.shape[1], 1),
        index=calendar,
        columns=earn.columns,
    )
    out["k8_days_since_earnings"] = np.log1p(days - days.where(earn.gt(0)).ffill())
    f = pd.concat({k: v.stack(future_stack=True) for k, v in out.items()}, axis=1)
    return f.rename_axis(["day", "ticker"])


def main():
    panel = pd.read_parquet("data/processed/panel.parquet", columns=["ticker", "date"])
    calendar = pd.DatetimeIndex(np.sort(panel.date.unique()))
    tickers = np.sort(panel.ticker.unique())
    news = load_news(calendar, set(tickers))
    print(
        f"{len(news):,} (article, stock) pairs; {news.sent.notna().mean():.0%} scored",
        flush=True,
    )
    f = pd.concat(
        [news_features(news, calendar, tickers), filing_features(calendar, tickers)],
        axis=1,
    )
    f.index = f.index.set_names(["date", "ticker"])
    f = f.reset_index().merge(panel, on=["date", "ticker"])  # Panel rows only.
    raw = [c for c in f.columns if c not in ("date", "ticker")]
    ranks = f.groupby("date")[raw].rank(pct=True)
    ranks.columns = [f"r_{c}" for c in raw]
    f = pd.concat([f, ranks], axis=1)
    f.to_parquet(OUT, index=False)
    print(f"{len(f):,} rows, {len(raw)} inputs -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
