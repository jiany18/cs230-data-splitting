"""Builds per-stock daily news inputs: Loughran-McDonald word shares, SESTM sentiment (word lists learned from returns), and FinBERT-FLS / ESG scores.

  .venv/bin/python scripts/build_news_extra_features.py --parts lm kkx flsesg
Writes data/processed/{lm,kkx,flsesg}_features.parquet.
"""

import argparse
import glob
import pathlib
import sys

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pysentiment2
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from build_news_features import ticker_resolver, trading_day
from build_text_features import rolling
from score_news import clean

RAW = pathlib.Path("data/raw/massive_news")
FINBERT = pathlib.Path("data/processed/news_scores/massive_news")
FLSESG = pathlib.Path("data/processed/news_scores_flsesg/massive_news")
START = pd.Timestamp("2021-04-01")
W, W_SHORT = 63, 21
N_WORDS, MIN_DOCS, PENALTY = (
    150,
    100,
    0.5,
)  # SESTM: words per side, screening floor, lambda.
GRID = np.linspace(0.01, 0.99, 99)


def articles(calendar):
    files = [
        f for f in sorted(RAW.glob("*.parquet")) if "id" in pq.read_schema(f).names
    ]
    cols = ["id", "published_utc", "tickers", "title", "description"]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    d = d[d.id.notna()].drop_duplicates("id").reset_index(drop=True)
    d["text"] = d.title.map(clean) + ". " + d.description.map(clean)
    d["day"] = trading_day(pd.to_datetime(d.published_utc, utc=True), calendar)
    return d.drop(columns=["title", "description"])


def pairs(d, universe):
    """(article row, ticker, day) for every universe stock an article tags."""
    p = d[["tickers", "day"]].assign(art=np.arange(len(d))).explode("tickers")
    p = p.dropna(subset=["tickers", "day"])
    events, resolve = ticker_resolver()
    need = p.tickers.isin(events.keys())
    keys = p.loc[need, ["tickers", "day"]].drop_duplicates()
    mapped = {(t, w): resolve(t, w) for t, w in zip(keys.tickers, keys.day)}
    p.loc[need, "tickers"] = [
        mapped[k] for k in zip(p.loc[need, "tickers"], p.loc[need, "day"])
    ]
    p = p[p.tickers.isin(universe)].rename(columns={"tickers": "ticker"})
    return p.drop_duplicates(["art", "ticker"]).reset_index(drop=True)


def lm_scores(X, vocab):
    lm = pd.read_csv(pathlib.Path(pysentiment2.__file__).parent / "static/LM.csv")
    lm["Word"] = lm.Word.astype(str).str.lower()
    cats = {
        "neg": lm.Negative != 0,
        "pos": lm.Positive != 0,
        "unc": lm.Uncertainty != 0,
        "lit": lm.Litigious != 0,
        "con": lm.Constraining != 0,
        "mstrong": lm.Modal == 1,
        "mweak": lm.Modal == 3,
    }
    n = np.asarray(X.sum(1)).ravel().astype(np.float32)
    out = {}
    for k, m in cats.items():
        ind = np.isin(vocab, lm.Word[m].to_numpy()).astype(np.float32)
        out[k] = X @ ind
    s = pd.DataFrame({f"lm_{k}": v / np.maximum(n, 1) for k, v in out.items()})
    s["lm_tone"] = (out["pos"] - out["neg"]) / (out["pos"] + out["neg"] + 1)
    s.loc[n == 0, :] = np.nan
    return s.astype(np.float32)


def labels(p):
    """Per article-stock pair: next-day return minus the day's mean, and the 63-day style residual."""
    sys.path.insert(0, ".")
    from splitstudy import data

    px = data.load_panel(extra=["fwd_ret_1d", "fwd_ret_63d"])
    r1 = px.fwd_ret_1d.clip(-0.5, 0.5)
    px["next"] = r1 - r1.groupby(px.date).transform("mean")
    px["resid63"] = data.style_residual(px, "fwd_ret_63d")
    idx = pd.MultiIndex.from_arrays([p.ticker, pd.to_datetime(p.day)])
    px = px.set_index(["ticker", "date"])
    return {k: px[k].reindex(idx).to_numpy() for k in ("next", "resid63")}


def sestm_fit(Xb, y, firm):
    """Sentiment words and their positive / negative distributions (KKX 2019, steps 1-2)."""
    docs = np.asarray(Xb.sum(0)).ravel()
    pos = np.asarray(Xb[y > 0].sum(0)).ravel()
    codes, uniq = pd.factorize(firm)
    T = sparse.csr_matrix((np.ones(len(codes), np.float32), (np.arange(len(codes)), codes)))
    top = (Xb.T @ T).max(axis=1).toarray().ravel()
    # Drop company-specific words: over a quarter of their articles tag the same stock.
    good = (docs >= MIN_DOCS) & (top <= 0.25 * docs)
    f = np.where(good, pos / np.maximum(docs, 1), np.nan)
    ok = np.flatnonzero(np.isfinite(f))
    order = ok[np.argsort(f[ok])]
    words = np.r_[order[:N_WORDS], order[-N_WORDS:]]
    D = Xb[:, words].astype(np.float64)
    tot = np.asarray(D.sum(1)).ravel()
    keep = tot > 0
    H = sparse.diags(1 / tot[keep]) @ D[keep]
    rank = pd.Series(y[keep]).rank(pct=True).to_numpy()
    Wm = np.vstack([rank, 1 - rank])  # 2 x n
    O = (H.T @ Wm.T) @ np.linalg.inv(Wm @ Wm.T)  # words x 2
    O = np.maximum(O, 0) + 1e-6
    return words, O / O.sum(0)


def sestm_score(Xb, words, O):
    """Each article's sentiment p by penalized maximum likelihood on a grid (step 3)."""
    S = Xb[:, words].astype(np.float64)
    tot = np.asarray(S.sum(1)).ravel()
    ll = S @ np.log(np.outer(O[:, 0], GRID) + np.outer(O[:, 1], 1 - GRID))
    ll = ll / np.maximum(tot, 1)[:, None] + PENALTY * np.log(GRID * (1 - GRID))
    return np.where(tot > 0, GRID[ll.argmax(1)], np.nan).astype(np.float32)


def kkx_scores(d, p, Xb):
    """kkx1 learns words from next-day returns, kkx63 from 63-day style-neutral returns."""
    lab = labels(p)
    single = p.groupby("art").ticker.transform("size").to_numpy() == 1
    day = pd.to_datetime(d.day)
    out = {}
    # Refit each quarter on labels already known then: lag is 7 days for kkx1, 100 for kkx63.
    for name, key, lag in (("kkx1", "next", 7), ("kkx63", "resid63", 100)):
        y = lab[key]
        ok = single & np.isfinite(y)
        art, y, firm = p.art.to_numpy()[ok], y[ok], p.ticker.to_numpy()[ok]
        when = day.iloc[art].to_numpy()
        score = np.full(len(d), np.nan, np.float32)
        for q in pd.period_range("2022Q1", "2026Q4", freq="Q"):
            q0, q1 = q.start_time, q.end_time
            tr = (when >= START) & (when < q0 - pd.Timedelta(days=lag))
            if tr.sum() < 20_000:
                continue
            words, O = sestm_fit(Xb[art[tr]], y[tr], firm[tr])
            rows = np.flatnonzero(((day >= q0) & (day <= q1)).to_numpy())
            if len(rows):
                score[rows] = sestm_score(Xb[rows], words, O)
            print(f"{name} {q}: fit on {tr.sum():,} articles; scored {len(rows):,}", flush=True)
        out[name] = score - 0.5
    return pd.DataFrame(out)


def flsesg_scores(d):
    def load(path, cols):
        fs = [
            f
            for f in sorted(glob.glob(str(path / "*.parquet")))
            if "id" in pq.read_schema(f).names
        ]
        return pd.concat(
            [pd.read_parquet(f, columns=["id"] + cols) for f in fs]
        ).drop_duplicates("id")

    s = load(
        FLSESG, ["fls_not", "fls_spec", "esg_none", "esg_env", "esg_soc", "esg_gov"]
    )
    fb = load(FINBERT, ["p_pos", "p_neg"])
    a = d[["id"]].merge(s, on="id", how="left").merge(fb, on="id", how="left")
    tone = (a.p_pos - a.p_neg).to_numpy(np.float32)
    fls, esg = 1 - a.fls_not.to_numpy(np.float32), 1 - a.esg_none.to_numpy(np.float32)
    return pd.DataFrame(
        {
            "fls_any": fls,
            "fls_spec": a.fls_spec,
            "esg_any": esg,
            "esg_env": a.esg_env,
            "esg_soc": a.esg_soc,
            "esg_gov": a.esg_gov,
            # Weighted by the FLS / ESG probability, so the mean is the tone within each.
            "w_fls": fls,
            "fls_tone": tone * fls,
            "w_esg": esg,
            "esg_tone": tone * esg,
        }
    ).astype(np.float32)


def weighted(p, num, den, calendar, tickers, window):
    """Sum of num over sum of den, per stock and day over the past `window` trading days."""
    den = np.where(np.isnan(num), np.nan, den)  # Same articles in both sums.
    s = rolling(
        p.assign(_n=num, _d=den), ["_n", "_d"], calendar, tickers, window, "sum"
    )
    return np.where(s["_d"] > 0.05, s["_n"] / np.maximum(s["_d"], 1e-9), np.nan).astype(
        np.float32
    )


def write(feats, panel, calendar, tickers, out):
    f = pd.DataFrame({k: v.ravel() for k, v in feats.items()})
    f["date"] = np.repeat(calendar.values, len(tickers))
    f["ticker"] = np.tile(tickers, len(calendar))
    f = panel.merge(f, on=["date", "ticker"], how="left")
    cols = list(feats)
    f.loc[f.date < START, cols] = np.nan
    ranks = f.groupby("date")[cols].rank(pct=True).astype("float32")
    ranks.columns = [f"r_{c}" for c in cols]
    pd.concat([f, ranks], axis=1).to_parquet(out, index=False)
    print(f"{len(f):,} rows, {len(cols)} inputs -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["lm", "kkx", "flsesg"])
    args = ap.parse_args()
    panel = pd.read_parquet("data/processed/panel.parquet", columns=["ticker", "date"])
    calendar = pd.DatetimeIndex(np.sort(panel.date.unique()))
    tickers = np.sort(panel.ticker.unique())
    d = articles(calendar)
    p = pairs(d, set(tickers))
    print(f"{len(d):,} articles, {len(p):,} article-stock pairs", flush=True)
    if {"lm", "kkx"} & set(args.parts):
        cv = CountVectorizer(
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
            lowercase=True,
            min_df=5,
            dtype=np.float32,
        )
        X = cv.fit_transform(d.text).tocsr()
        vocab = cv.get_feature_names_out()
    if "lm" in args.parts:
        s = lm_scores(X, vocab).iloc[p.art.to_numpy()].reset_index(drop=True)
        pp = pd.concat([p, s], axis=1)
        feats = {
            f"{c}_63": v
            for c, v in rolling(pp, list(s), calendar, tickers, W, "mean").items()
        }
        short = ["lm_tone", "lm_neg", "lm_pos"]
        feats.update(
            {
                f"{c}_21": v
                for c, v in rolling(
                    pp, short, calendar, tickers, W_SHORT, "mean"
                ).items()
            }
        )
        write(feats, panel, calendar, tickers, "data/processed/lm_features.parquet")
    if "kkx" in args.parts:
        Xb = (X > 0).astype(np.float32).tocsr()
        s = kkx_scores(d, p, Xb).iloc[p.art.to_numpy()].reset_index(drop=True)
        pp = pd.concat([p, s], axis=1)
        feats = {f"{c}_63": v for c, v in rolling(pp, list(s), calendar, tickers, W, "mean").items()}
        feats.update({f"{c}_21": v for c, v in rolling(pp, list(s), calendar, tickers, W_SHORT, "mean").items()})
        write(feats, panel, calendar, tickers, "data/processed/kkx_features.parquet")
    if "flsesg" in args.parts:
        s = flsesg_scores(d).iloc[p.art.to_numpy()].reset_index(drop=True)
        pp = pd.concat([p, s], axis=1)
        plain = ["fls_any", "fls_spec", "esg_any", "esg_env", "esg_soc", "esg_gov"]
        feats = {
            f"{c}_63": v
            for c, v in rolling(pp, plain, calendar, tickers, W, "mean").items()
        }
        for c, w in (("fls_tone", "w_fls"), ("esg_tone", "w_esg")):
            feats[f"{c}_63"] = weighted(
                pp, pp[c].to_numpy(), pp[w].to_numpy(), calendar, tickers, W
            )
        write(feats, panel, calendar, tickers, "data/processed/flsesg_features.parquet")


if __name__ == "__main__":
    main()
