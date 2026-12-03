"""Download Sharadar tables as bulk zips and convert each to Parquet."""

import argparse
import datetime as dt
import json
import os
import pathlib
import re
import sys
import time
import zipfile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import requests

API = "https://api.sharadar.com/v1.0"
DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
# Small tables first, so a bad key or plan fails fast.
DEFAULT_TABLES = [
    "descriptions",
    "tickers",
    "actions",
    "sp500",
    "daily",
    "funds",
    "fundamentals",
    "stocks",
]
PG_TO_ARROW = {
    "text": pa.string(),
    "date": pa.date32(),
    "double precision": pa.float64(),
    "bigint": pa.int64(),
}


def load_api_key() -> str:
    key = os.environ.get("SHARADAR_API_KEY", "").strip()
    path = pathlib.Path.home() / ".config/sharadar/api_key"
    if not key and path.exists():
        key = path.read_text().strip()
    if not key:
        sys.exit("No API key: set SHARADAR_API_KEY or save it to " + str(path))
    return key


def column_types(table: str) -> dict[str, pa.DataType]:
    """Column types from Sharadar's public Postgres schema."""
    resp = requests.get(
        f"{API}/schema/{table}", params={"format": "postgres"}, timeout=30
    )
    resp.raise_for_status()
    types = {}
    for line in resp.text.splitlines():
        m = re.match(r"\s+(\w+) (text|date|double precision|bigint)\b", line)
        if m:
            types[m.group(1)] = PG_TO_ARROW[m.group(2)]
    if not types:
        raise RuntimeError(f"could not parse the schema for {table}")
    return types


def download_zip(table: str, years: str, key: str, dest: pathlib.Path) -> None:
    # The bulk route redirects to a pre-signed URL, which is fetched without the key.
    resp = requests.get(
        f"{API}/data/{table}",
        params={"years": years},
        headers={"x-api-key": key},
        allow_redirects=False,
        timeout=60,
    )
    if resp.status_code != 302:
        raise RuntimeError(
            f"expected HTTP 302, got {resp.status_code}: {resp.text[:200]}"
        )
    part = dest.with_suffix(".part")
    size, start, next_report = 0, time.time(), 500e6
    with requests.get(resp.headers["Location"], stream=True, timeout=(30, 300)) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(chunk_size=8 << 20):
                f.write(chunk)
                size += len(chunk)
                if size >= next_report:
                    print(f"  ... {size / 1e6:,.0f} MB", flush=True)
                    next_report += 500e6
    part.rename(dest)
    print(f"  downloaded {size / 1e6:,.1f} MB in {time.time() - start:,.0f}s")


def _convert(zip_path: pathlib.Path, dest: pathlib.Path, types: dict) -> int:
    part = dest.with_suffix(".part")
    rows, writer = 0, None
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not members:
            raise RuntimeError(f"no CSV inside {zip_path.name}")
        try:
            for member in members:
                with zf.open(member) as f:
                    header = f.readline().decode().strip().split(",")
                # Columns missing from the schema stay strings, never inferred.
                col_types = {c.strip('"'): pa.string() for c in header} | types
                with zf.open(member) as f:
                    reader = pacsv.open_csv(
                        f,
                        read_options=pacsv.ReadOptions(block_size=64 << 20),
                        convert_options=pacsv.ConvertOptions(column_types=col_types),
                    )
                    for batch in reader:
                        if writer is None:
                            writer = pq.ParquetWriter(
                                part, batch.schema, compression="zstd"
                            )
                        writer.write_batch(batch)
                        rows += batch.num_rows
        finally:
            if writer is not None:
                writer.close()
    part.rename(dest)
    return rows


def zip_to_parquet(zip_path: pathlib.Path, dest: pathlib.Path, types: dict) -> int:
    try:
        return _convert(zip_path, dest, types)
    except pa.ArrowInvalid:
        # Integer columns written as decimals: retry them as float64.
        loose = {c: pa.float64() if t == pa.int64() else t for c, t in types.items()}
        return _convert(zip_path, dest, loose)


def date_range(path: pathlib.Path) -> tuple[str, str] | None:
    if "date" not in pq.read_schema(path).names:
        return None
    lo_hi = pc.min_max(pq.read_table(path, columns=["date"])["date"])
    return str(lo_hi["min"]), str(lo_hi["max"])


def update_manifest(table: str, info: dict) -> None:
    path = DATA / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest[table] = info
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def fetch(table: str, years: str, key: str, force: bool) -> None:
    zip_path = DATA / "raw" / f"{table}.zip"
    pq_path = DATA / "parquet" / f"{table}.parquet"
    if force or not zip_path.exists():
        download_zip(table, years, key, zip_path)
    else:
        print("  zip exists, skipping download (use --force to refresh)")
    if (
        force
        or not pq_path.exists()
        or pq_path.stat().st_mtime < zip_path.stat().st_mtime
    ):
        rows = zip_to_parquet(zip_path, pq_path, column_types(table))
    else:
        rows = pq.read_metadata(pq_path).num_rows
    dates = date_range(pq_path)
    print(f"  {rows:,} rows" + (f", dates {dates[0]} to {dates[1]}" if dates else ""))
    downloaded = dt.datetime.fromtimestamp(zip_path.stat().st_mtime, dt.timezone.utc)
    update_manifest(
        table,
        {
            "years": years,
            "downloaded_at": downloaded.isoformat(timespec="seconds"),
            "zip_mb": round(zip_path.stat().st_size / 1e6, 1),
            "rows": rows,
            "date_min": dates[0] if dates else None,
            "date_max": dates[1] if dates else None,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", nargs="+", default=DEFAULT_TABLES)
    parser.add_argument("--years", choices=["5", "10", "full"], default="full")
    parser.add_argument(
        "--force", action="store_true", help="re-download even if the zip exists"
    )
    args = parser.parse_args()

    key = load_api_key()
    os.umask(0o077)  # The license forbids sharing: keep data files owner-only.
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    (DATA / "parquet").mkdir(parents=True, exist_ok=True)
    failed = []
    for table in args.tables:
        print(f"[{table}]", flush=True)
        try:
            fetch(table, args.years, key, args.force)
        except Exception as e:  # Keep going and report every failure at the end.
            print(f"  FAILED: {e}", flush=True)
            failed.append(table)
    if failed:
        sys.exit(f"failed tables: {', '.join(failed)}")


if __name__ == "__main__":
    main()
