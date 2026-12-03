"""Downloads every Massive news article since June 2016, one month per file.
  .venv/bin/python scripts/download_massive_news.py
Writes data/raw/massive_news/YYYY-MM.parquet, reading the API key from ~/.config/cs230/massive_key.
"""

import json
import pathlib
import time
import urllib.parse
import urllib.request

import pandas as pd

OUT = pathlib.Path("data/raw/massive_news")
KEY = (pathlib.Path.home() / ".config/cs230/massive_key").read_text().strip()
BASE = "https://api.massive.com/v2/reference/news"


def get(url, tries=6):
    sep = "&" if "?" in url else "?"
    for k in range(tries):
        try:
            with urllib.request.urlopen(f"{url}{sep}apiKey={KEY}", timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit(
                    f"HTTP {e.code}: check the plan or the key file"
                ) from None
            time.sleep(2**k)  # 429 and 5xx: back off.
        except Exception:
            time.sleep(2**k)
    raise SystemExit(f"giving up on {url[:80]}")


def month(start, end):
    q = urllib.parse.urlencode(
        {
            "published_utc.gte": start,
            "published_utc.lt": end,
            "sort": "published_utc",
            "order": "asc",
            "limit": 1000,
        }
    )
    url, rows = f"{BASE}?{q}", []
    while url:
        d = get(url)
        for a in d.get("results", []):
            rows.append(
                dict(
                    id=a.get("id"),
                    published_utc=a.get("published_utc"),
                    tickers=a.get("tickers") or [],
                    title=a.get("title"),
                    description=a.get("description"),
                    publisher=(a.get("publisher") or {}).get("name"),
                    keywords=a.get("keywords") or [],
                    insights=json.dumps(a.get("insights") or []),
                )
            )
        url = d.get("next_url")
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    months = pd.date_range("2016-06-01", pd.Timestamp.today().normalize(), freq="MS")
    for m in months:
        f = OUT / f"{m:%Y-%m}.parquet"
        if f.exists():
            continue
        t0 = time.time()
        df = month(f"{m:%Y-%m-%d}", f"{m + pd.DateOffset(months=1):%Y-%m-%d}")
        df.to_parquet(f, index=False)
        print(f"{m:%Y-%m}: {len(df):,} articles, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
