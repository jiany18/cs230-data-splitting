"""Builds news-text inputs per stock and day: event flags, provider sentiment, novelty, topics.

Uses the point-in-time rule of scripts/build_news_features.py. PCA and k-means are fitted on articles before March 2025.
Run: .venv/bin/python scripts/build_text_features.py -> data/processed/text_features.parquet
"""

import glob
import json
import pathlib
import sys

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from build_news_features import ticker_resolver, trading_day

RAW = pathlib.Path("data/raw/massive_news")
SCORES = pathlib.Path("data/processed/news_scores/massive_news")
OUT = pathlib.Path("data/processed/text_features.parquet")
FIT_END = pd.Timestamp("2025-03-01")
START = pd.Timestamp("2021-04-01")
W, W_SHORT, K_TOPICS, N_PC = 63, 21, 20, 64
EVENTS = {
    "beat": r"\bbeats?\b.{0,40}\b(estimates?|expectations|consensus|views?)\b|tops? (estimates|expectations)|better[- ]than[- ]expected|earnings beat",
    "miss": r"\bmiss(es|ed)?\b.{0,40}\b(estimates?|expectations|consensus|views?)\b|falls? short|worse[- ]than[- ]expected|earnings miss",
    "guide_up": r"\b(raises?|boosts?|lifts?|ups|hikes?|increases?)\b.{0,30}\b(guidance|outlook|forecast|full[- ]year)\b",
    "guide_down": r"\b(cuts?|lowers?|slashes?|reduces?|trims?|withdraws?)\b.{0,30}\b(guidance|outlook|forecast|full[- ]year)\b",
    "upgrade": r"\bupgrade[sd]?\b",
    "downgrade": r"\bdowngrade[sd]?\b",
    "pt_up": r"\b(raises?|boosts?|lifts?|hikes?)\b.{0,20}\bprice target\b|price target (raised|increased|boosted)",
    "pt_down": r"\b(cuts?|lowers?|slashes?|trims?|reduces?)\b.{0,20}\bprice target\b|price target (cut|lowered|reduced)",
    "mna": r"\b(acquires?|acquisition|merger|merge|takeover|buyout|agrees? to buy|tender offer)\b",
    "buyback": r"\b(buyback|share repurchase|repurchase program|stock repurchase)\b",
    "div_up": r"\b(raises?|boosts?|hikes?|increases?)\b.{0,20}\bdividend\b|dividend (increase|hike|raise)",
    "div_cut": r"\b(cuts?|suspends?|slashes?|eliminates?)\b.{0,20}\bdividend\b|dividend (cut|suspension)",
    "fda": r"\bfda\b|clinical trial|phase (1|2|3|i|ii|iii)\b|approval of|approved for",
    "lawsuit": r"class action|lawsuit|securities fraud|sued\b|investigation|subpoena|settlement",
    "layoffs": r"\blayoffs?\b|job cuts|cut(s|ting)? .{0,10}jobs|workforce reduction|restructuring",
    "ceo": r"\bceo\b.{0,30}\b(steps? down|resign|depart|retire|ousted|fired|replaced|succeed)|names? new ceo|appoints? .{0,30}\bceo\b",
    "offering": r"\b(public offering|secondary offering|stock offering|share offering|convertible notes|at[- ]the[- ]market)\b",
    "bankrupt": r"\bbankrupt|chapter 11|insolven",
    "contract": r"\b(wins?|awarded|secures?|lands?)\b.{0,30}\b(contract|deal|order)\b|partnership|collaboration agreement",
    "ai": r"\bai\b|artificial intelligence|generative|data cent(er|re)s?|\bgpu",
    "tariff": r"\btariffs?\b|trade war",
}


def load_pairs(calendar, universe):
    d = pd.concat(
        [pd.read_parquet(f) for f in sorted(glob.glob(str(RAW / "*.parquet")))],
        ignore_index=True,
    )
    d = d[d.id.notna()].drop_duplicates("id")
    kw = d.keywords.map(lambda k: " ".join(k) if k is not None and len(k) else "")
    text = (
        d.title.fillna("") + " . " + d.description.fillna("") + " . " + kw
    ).str.lower()
    tags = pd.DataFrame(
        {f"evt_{k}": text.str.contains(v, regex=True) for k, v in EVENTS.items()}
    )
    tags["id"] = d.id.to_numpy()
    d["day"] = trading_day(pd.to_datetime(d.published_utc, utc=True), calendar)
    d["ts"] = pd.to_datetime(d.published_utc, utc=True)
    ins = {}  # (article id, ticker at publication) -> provider sentiment
    for i, v in zip(d.id, d.insights):
        if isinstance(v, str):  # The whole list is one JSON string.
            try:
                v = json.loads(v)
            except ValueError:
                v = []
        for e in v if v is not None else []:
            if isinstance(e, dict) and e.get("ticker"):
                ins[(i, e["ticker"])] = e.get("sentiment")
    p = (
        d[["id", "tickers", "day", "ts"]]
        .explode("tickers")
        .dropna(subset=["tickers", "day"])
    )
    p["orig"] = p.tickers
    p["sent"] = [ins.get((i, t)) for i, t in zip(p.id, p.orig)]
    events, resolve = ticker_resolver()
    need = p.tickers.isin(events.keys())
    pairs = p.loc[need, ["tickers", "day"]].drop_duplicates()
    mapped = {(t, w): resolve(t, w) for t, w in zip(pairs.tickers, pairs.day)}
    p.loc[need, "tickers"] = [
        mapped[(t, w)] for t, w in zip(p.loc[need, "tickers"], p.loc[need, "day"])
    ]
    p = p[p.tickers.isin(universe)].rename(columns={"tickers": "ticker"})
    p = p.merge(tags, on="id", how="left")
    p["ins_pos"] = (p.sent == "positive").astype("float32")
    p["ins_neg"] = (p.sent == "negative").astype("float32")
    p["ins_has"] = p.sent.notna().astype("float32")
    return p.reset_index(drop=True)


def embeddings():
    ids, vecs = [], []
    for f in sorted(glob.glob(str(SCORES / "*.parquet"))):
        s = pd.read_parquet(f)
        if len(s) and "id" in s:
            ids.append(s.id.to_numpy())
            vecs.append(np.load(f.replace(".parquet", "_emb.npy")))
    return pd.Index(np.concatenate(ids)), np.concatenate(vecs)


def add_novelty_topics(p):
    ids, emb = embeddings()
    rows = ids.get_indexer(p.id)
    p = p[rows >= 0].reset_index(drop=True)
    rows = rows[rows >= 0]
    first = p.groupby("id").ts.min()
    fit_rows = ids.get_indexer(first[first < pd.Timestamp(FIT_END, tz="UTC")].index)
    rng = np.random.default_rng(0)
    sample = rng.choice(
        fit_rows[fit_rows >= 0], size=min(200_000, len(fit_rows)), replace=False
    )
    pca = PCA(N_PC, random_state=0).fit(emb[sample].astype(np.float32))
    z_all = pca.transform(emb.astype(np.float32)).astype(np.float32)
    km = MiniBatchKMeans(K_TOPICS, random_state=0, n_init=3, batch_size=4096).fit(
        z_all[sample]
    )
    topic_all = km.predict(z_all)
    z = z_all[rows]
    p["topic"] = topic_all[rows]
    zn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    nov = np.full(len(p), np.nan, np.float32)
    order = np.lexsort((p.ts.values, p.ticker.values))
    tick = p.ticker.values[order]
    ts = p.ts.values[order].astype("datetime64[s]").astype(np.int64)
    bounds = np.flatnonzero(np.r_[True, tick[1:] != tick[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        cs = np.vstack([np.zeros((1, N_PC), np.float32), np.cumsum(zn[idx], axis=0)])
        t = ts[a:b]
        lo = np.searchsorted(t, t - 30 * 86400, side="left")
        hi = np.searchsorted(t, t, side="left")  # Strictly earlier articles.
        n = hi - lo
        m = (cs[hi] - cs[lo]) / np.maximum(n, 1)[:, None]
        cos = (m * zn[idx]).sum(1) / np.maximum(np.linalg.norm(m, axis=1), 1e-9)
        nov[idx] = np.where(n > 0, 1 - cos, np.nan)
    p["novelty"] = nov
    return p


def rolling(p, cols, calendar, tickers, window, how):
    """Per stock and day over the past `window` trading days: log1p counts, sums or means."""
    t_pos = pd.Index(tickers).get_indexer(p.ticker)
    d_pos = calendar.get_indexer(pd.to_datetime(p.day))
    ok = (t_pos >= 0) & (d_pos >= 0)
    t_pos, d_pos = t_pos[ok], d_pos[ok]
    shape = (len(calendar), len(tickers))
    count = np.zeros(shape, np.float32)
    np.add.at(count, (d_pos, t_pos), 1)
    n = pd.DataFrame(count).rolling(window, min_periods=1).sum().to_numpy()
    out = {}
    for c in cols:
        v = p[c].to_numpy(np.float32)[ok]
        good = ~np.isnan(v)
        s = np.zeros(shape, np.float32)
        np.add.at(s, (d_pos[good], t_pos[good]), v[good])
        r = pd.DataFrame(s).rolling(window, min_periods=1).sum().to_numpy()
        if how == "log1p":
            out[c] = np.log1p(r).astype(np.float32)
        elif how == "sum":
            out[c] = r.astype(np.float32)
        else:
            k = np.zeros(shape, np.float32)
            np.add.at(k, (d_pos[good], t_pos[good]), 1)
            kk = pd.DataFrame(k).rolling(window, min_periods=1).sum().to_numpy()
            out[c] = np.where(kk > 0, r / np.maximum(kk, 1), np.nan).astype(np.float32)
    return out


def main():
    panel = pd.read_parquet("data/processed/panel.parquet", columns=["ticker", "date"])
    calendar = pd.DatetimeIndex(np.sort(panel.date.unique()))
    tickers = np.sort(panel.ticker.unique())
    p = load_pairs(calendar, set(tickers))
    print(
        f"{len(p):,} article-stock pairs; provider sentiment on {p.ins_has.mean():.0%}",
        flush=True,
    )
    print(
        "event tag rates:",
        p[[c for c in p if c.startswith("evt_")]].mean().round(4).to_dict(),
        flush=True,
    )
    p = add_novelty_topics(p)
    for k in range(K_TOPICS):
        p[f"top_{k}"] = (p.topic == k).astype("float32")
    evt = [c for c in p if c.startswith("evt_")]
    for c in evt:
        p[c] = p[c].astype("float32")
    feats = {}
    feats.update(
        {
            f"{c}_63": v
            for c, v in rolling(p, evt, calendar, tickers, W, "log1p").items()
        }
    )
    feats.update(
        {
            f"{c}_63": v
            for c, v in rolling(
                p, ["ins_pos", "ins_neg"], calendar, tickers, W, "mean"
            ).items()
        }
    )
    feats.update(
        {
            f"{c}_21": v
            for c, v in rolling(
                p, ["ins_pos", "ins_neg"], calendar, tickers, W_SHORT, "mean"
            ).items()
        }
    )
    feats.update(
        {"nov_63": rolling(p, ["novelty"], calendar, tickers, W, "mean")["novelty"]}
    )
    feats.update(
        {
            f"{c}_63": v
            for c, v in rolling(
                p, [f"top_{k}" for k in range(K_TOPICS)], calendar, tickers, W, "mean"
            ).items()
        }
    )
    f = pd.DataFrame({k: v.ravel() for k, v in feats.items()})
    f["date"] = np.repeat(calendar.values, len(tickers))
    f["ticker"] = np.tile(tickers, len(calendar))
    f = panel.merge(f, on=["date", "ticker"], how="left")
    cols = list(feats)
    f.loc[f.date < START, cols] = np.nan
    ranks = f.groupby("date")[cols].rank(pct=True).astype("float32")
    ranks.columns = [f"r_{c}" for c in cols]
    f = pd.concat([f, ranks], axis=1)
    f.to_parquet(OUT, index=False)
    print(f"{len(f):,} rows, {len(cols)} inputs -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
