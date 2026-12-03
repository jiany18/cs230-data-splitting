"""Builds per-stock, per-day insider trading inputs from Form 4 open-market purchases and sales.
  .venv/bin/python scripts/build_insider_features.py
Writes data/processed/insider_features.parquet, with each input also ranked within each day.
"""

import pathlib
import sys
import zipfile

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd

from build_text_features import rolling

RAW = pathlib.Path("data/raw/form345")
OUT = pathlib.Path("data/processed/insider_features.parquet")


def read(z, table, cols):
    with z.open(f"{table}.tsv") as f:
        return pd.read_csv(
            f, sep="\t", usecols=cols, dtype=str, quoting=3, on_bad_lines="skip"
        )


def filings():
    """One row per Form 4 filing: issuer, owner, dates, purchase and sale value."""
    out = []
    for path in sorted(RAW.glob("*_form345.zip")):
        with zipfile.ZipFile(path) as z:
            sub = read(
                z,
                "SUBMISSION",
                ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"],
            )
            own = read(
                z,
                "REPORTINGOWNER",
                ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"],
            )
            tr = read(
                z,
                "NONDERIV_TRANS",
                [
                    "ACCESSION_NUMBER",
                    "TRANS_DATE",
                    "TRANS_CODE",
                    "TRANS_SHARES",
                    "TRANS_PRICEPERSHARE",
                ],
            )
        sub = sub[sub.DOCUMENT_TYPE == "4"]
        tr = tr[
            tr.TRANS_CODE.isin(["P", "S"])
            & tr.ACCESSION_NUMBER.isin(sub.ACCESSION_NUMBER)
        ]
        val = pd.to_numeric(tr.TRANS_SHARES, errors="coerce") * pd.to_numeric(
            tr.TRANS_PRICEPERSHARE, errors="coerce"
        )
        tr = tr.assign(
            buy=(tr.TRANS_CODE == "P").astype(float),
            sell=(tr.TRANS_CODE == "S").astype(float),
            buy_val=val.where(tr.TRANS_CODE == "P", 0).fillna(0),
            sell_val=val.where(tr.TRANS_CODE == "S", 0).fillna(0),
            trans_date=pd.to_datetime(
                tr.TRANS_DATE, format="%d-%b-%Y", errors="coerce"
            ),
        )
        f = tr.groupby("ACCESSION_NUMBER").agg(
            buy=("buy", "max"),
            sell=("sell", "max"),
            buy_val=("buy_val", "sum"),
            sell_val=("sell_val", "sum"),
            trans_date=("trans_date", "min"),
        )
        own = own.sort_values("RPTOWNERCIK").drop_duplicates("ACCESSION_NUMBER")
        f = f.join(sub.set_index("ACCESSION_NUMBER")).join(
            own.set_index("ACCESSION_NUMBER")
        )
        out.append(f.reset_index())
        print(f"{path.name}: {len(f):,} filings with open-market trades", flush=True)
    f = pd.concat(out, ignore_index=True).drop_duplicates("ACCESSION_NUMBER")
    f["filed"] = pd.to_datetime(f.FILING_DATE, format="%d-%b-%Y", errors="coerce")
    f["officer"] = (
        f.RPTOWNER_RELATIONSHIP.fillna("").str.contains("Officer").astype(float)
    )
    f["cik"] = pd.to_numeric(f.ISSUERCIK, errors="coerce")
    return f.dropna(subset=["filed", "cik"])


def opportunistic(f):
    """1 if the insider is not routine, nan with under 3 years of history (CMP 2012)."""
    when = f.trans_date.fillna(f.filed)
    key = f.RPTOWNERCIK.astype(str) + "/" + f.cik.astype(int).astype(str)
    traded = set(zip(key, when.dt.year, when.dt.month))
    first = when.groupby(key).transform("min")
    routine = np.array(
        [
            all((k, y - j, m) in traded for j in (1, 2, 3))
            for k, y, m in zip(key, when.dt.year, when.dt.month)
        ]
    )
    known = (when - first) >= pd.Timedelta(days=3 * 365)
    return np.where(known, (~routine).astype(float), np.nan)


def ratio(a, b):
    return np.where(a + b > 0, (a - b) / np.maximum(a + b, 1e-9), np.nan).astype(
        np.float32
    )


def main():
    panel = pd.read_parquet("data/processed/panel.parquet", columns=["ticker", "date"])
    calendar = pd.DatetimeIndex(np.sort(panel.date.unique()))
    tickers = np.sort(panel.ticker.unique())
    f = filings()
    f["opp"] = opportunistic(f)
    tc = pd.read_parquet("data/raw/edgar/ticker_cik.parquet").assign(
        cik=lambda t: t.cik.astype(int)
    )
    p = f.merge(tc, on="cik")  # Every share class of the issuer.
    pos = np.searchsorted(
        calendar.values, p.filed.values, side="right"
    )  # Next trading day: filings have dates but no times.
    p = p[pos < len(calendar)].copy()
    p["day"] = calendar.values[pos[pos < len(calendar)]]
    p["officer_buy"] = p.buy * p.officer
    for c in ("buy_val", "sell_val"):
        p[f"opp_{c}"] = np.where(p.opp == 1, p[c], np.where(p.opp == 0, 0.0, np.nan))
    print(
        f"{len(f):,} filings, {len(p):,} filing-ticker rows on {p.ticker.nunique():,} tickers; "
        f"opportunistic share {np.nanmean(p.opp):.2f}",
        flush=True,
    )
    cols = [
        "buy",
        "sell",
        "buy_val",
        "sell_val",
        "officer_buy",
        "opp_buy_val",
        "opp_sell_val",
    ]
    s = {w: rolling(p, cols, calendar, tickers, w, "sum") for w in (63, 126)}
    feats = {}
    for w in (63, 126):
        feats[f"insider_buys_{w}"] = np.log1p(s[w]["buy"])
        feats[f"insider_sells_{w}"] = np.log1p(s[w]["sell"])
        feats[f"insider_npr_{w}"] = ratio(s[w]["buy_val"], s[w]["sell_val"])
    feats["insider_npr_cnt_126"] = ratio(s[126]["buy"], s[126]["sell"])
    feats["insider_officer_buys_126"] = np.log1p(s[126]["officer_buy"])
    feats["insider_opp_npr_126"] = ratio(s[126]["opp_buy_val"], s[126]["opp_sell_val"])
    # The opportunistic sums are 0 rather than missing where every trade was unclassified.
    feats["insider_opp_npr_126"][calendar < pd.Timestamp("2016-01-01")] = np.nan
    g = pd.DataFrame({k: np.asarray(v, np.float32).ravel() for k, v in feats.items()})
    g["date"] = np.repeat(calendar.values, len(tickers))
    g["ticker"] = np.tile(tickers, len(calendar))
    g = panel.merge(g, on=["date", "ticker"], how="left")
    cols = list(feats)
    ranks = g.groupby("date")[cols].rank(pct=True).astype("float32")
    ranks.columns = [f"r_{c}" for c in cols]
    pd.concat([g, ranks], axis=1).to_parquet(OUT, index=False)
    print(f"{len(g):,} rows, {len(cols)} inputs -> {OUT}", flush=True)
    print(g[cols].describe().T.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
