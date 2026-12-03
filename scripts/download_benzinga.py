"""Downloads Benzinga news through Massive's partner API, 2014 to now, one month per file.
Skips the article body to keep files small. Reads the key from ~/.config/cs230/massive_key.
Usage: .venv/bin/python scripts/download_benzinga.py -> data/raw/benzinga/YYYY-MM.parquet
"""

import json
import pathlib
import time
import urllib.parse
import urllib.request

import pandas as pd

OUT = pathlib.Path("data/raw/benzinga")
KEY = (pathlib.Path.home() / ".config/cs230/massive_key").read_text().strip()
BASE = "https://api.massive.com/benzinga/v2/news"
FIELDS = "benzinga_id,published,last_updated,tickers,title,teaser,channels,tags,author"


def get(url, tries=6):
    sep = "&" if "?" in url else "?"
    for k in range(tries):
        try:
            with urllib.request.urlopen(f"{url}{sep}apiKey={KEY}", timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise SystemExit(
                    f"HTTP {e.code}: the plan doesn't include Benzinga News yet"
                ) from None
            time.sleep(2**k)
        except Exception:
            time.sleep(2**k)
    raise SystemExit(f"giving up on {url[:80]}")


def month(start, end):
    q = urllib.parse.urlencode(
        {
            "published.gte": start,
            "published.lt": end,
            "sort": "published.asc",
            "limit": 50000,
            "fields": FIELDS,
        }
    )
    url, rows = f"{BASE}?{q}", []
    while url:
        d = get(url)
        rows += d.get("results", [])
        url = d.get("next_url")
    df = pd.DataFrame(rows)
    for c in ["tickers", "channels", "tags"]:
        if c in df:
            df[c] = df[c].apply(lambda v: list(v) if isinstance(v, list) else [])
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for m in pd.date_range("2014-01-01", pd.Timestamp.today().normalize(), freq="MS"):
        f = OUT / f"{m:%Y-%m}.parquet"
        if f.exists():
            continue
        t0 = time.time()
        df = month(f"{m:%Y-%m-%d}", f"{m + pd.DateOffset(months=1):%Y-%m-%d}")
        df.to_parquet(f, index=False)
        print(f"{m:%Y-%m}: {len(df):,} articles, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
