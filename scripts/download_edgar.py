"""Downloads the SEC EDGAR 8-K filing index (8-K and 8-K/A from 2013 on) for every stock in the universe.
  .venv/bin/python scripts/download_edgar.py
Writes data/raw/edgar/8k_index.parquet, resuming from data/raw/edgar/done.txt.
"""

import json
import pathlib
import re
import time
import urllib.request

import pandas as pd

OUT = pathlib.Path("data/raw/edgar")
UA = "Yumeng Jiang jiany18@stanford.edu"
MIN_GAP = 0.13  # Seconds between requests (under 8 per second).
_last = [0.0]


def get(url, tries=5):
    for k in range(tries):
        wait = _last[0] + MIN_GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Accept-Encoding": "identity"}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2**k)
        except Exception:  # Timeouts and resets: back off and retry.
            time.sleep(2**k)
    return None


def filings(block, cik):
    df = pd.DataFrame(
        {
            k: block[k]
            for k in [
                "accessionNumber",
                "filingDate",
                "acceptanceDateTime",
                "form",
                "items",
                "primaryDocument",
            ]
        }
    )
    df = df[df.form.isin(["8-K", "8-K/A"]) & (df.filingDate >= "2013-01-01")]
    return df.assign(cik=cik)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet("data/processed/panel.parquet", columns=["ticker"])
    universe = set(panel.ticker.unique())
    t = pd.read_parquet(
        "data/parquet/tickers.parquet", columns=["ticker", "table", "secfilings"]
    )
    t = t[t.table == "SF1"].drop_duplicates("ticker")
    t["cik"] = t.secfilings.str.extract(r"CIK=(\d+)", expand=False)
    t = t[t.ticker.isin(universe) & t.cik.notna()]
    ciks = sorted(set(t.cik.astype(int)))
    print(
        f"{len(universe)} universe tickers, {t.ticker.nunique()} with a CIK, {len(ciks)} CIKs",
        flush=True,
    )
    t[["ticker", "cik"]].to_parquet(OUT / "ticker_cik.parquet", index=False)
    done_file = OUT / "done.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    parts = [pd.read_parquet(p) for p in sorted(OUT.glob("part_*.parquet"))]
    batch, t0 = [], time.time()
    for i, cik in enumerate(ciks):
        if str(cik) in done:
            continue
        d = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
        if d:
            batch.append(filings(d["filings"]["recent"], cik))
            for f in d["filings"].get("files", []):
                if f.get("filingTo", "9999") >= "2013-01-01":
                    older = get(f"https://data.sec.gov/submissions/{f['name']}")
                    if older:
                        batch.append(filings(older, cik))
        done.add(str(cik))
        if len(done) % 200 == 0 or i == len(ciks) - 1:
            if batch:
                pd.concat(batch).to_parquet(
                    OUT / f"part_{len(done):05d}.parquet", index=False
                )
                parts.append(pd.concat(batch))
                batch = []
            done_file.write_text("\n".join(sorted(done)))
            print(f"{len(done)}/{len(ciks)} CIKs, {time.time() - t0:.0f} s", flush=True)
    allf = pd.concat(parts, ignore_index=True).drop_duplicates("accessionNumber")
    allf.to_parquet(OUT / "8k_index.parquet", index=False)
    print(f"{len(allf)} 8-K filings from {allf.cik.nunique()} companies", flush=True)


if __name__ == "__main__":
    main()
