"""Downloads SEC's quarterly insider-transaction data sets (Forms 3, 4 and 5), from 2013 Q1 on.
  .venv/bin/python scripts/download_form4.py
Writes data/raw/form345/YYYYqN_form345.zip, skipping files already downloaded.
"""

import pathlib
import re
import time
import urllib.request

PAGE = (
    "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"
)
OUT = pathlib.Path("data/raw/form345")
UA = "Yumeng Jiang jiany18@stanford.edu"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    links = set(
        re.findall(r'href="([^"]*/(\d{4})q(\d)_form345\.zip)"', get(PAGE).decode())
    )
    for path, year, q in sorted(links, key=lambda x: (x[1], x[2])):
        dst = OUT / f"{year}q{q}_form345.zip"
        if int(year) < 2013 or dst.exists():
            continue
        data = get("https://www.sec.gov" + path)
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(dst)
        print(f"{dst.name}: {len(data) / 1e6:.1f} MB", flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
