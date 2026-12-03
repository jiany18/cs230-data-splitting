"""Adds another label horizon (y_, fwd_ret_ and end_ columns) to the existing panel, using build_dataset.py's label formula.

  .venv/bin/python scripts/add_horizon.py --days 21
Rewrites data/processed/panel.parquet (backup: panel_before_<N>d.parquet).
"""

import argparse
import os
import shutil
import sys

sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd

import build_dataset as b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, required=True)
    args = ap.parse_args()
    name = f"{args.days}d"
    path = b.OUT / "panel.parquet"
    backup = b.OUT / f"panel_before_{name}.parquet"
    if not backup.exists():
        shutil.copy2(path, backup)
    u = pd.read_parquet(path)
    if f"y_{name}" in u:
        sys.exit(f"panel already has y_{name}")
    spy = b.spy_prices()
    cal = spy.index
    meta = b.read("tickers", ["table", "ticker", "category", "isdelisted"])
    meta = (
        meta[(meta.table == "SF1") & meta.category.isin(b.CATEGORIES)]
        .drop_duplicates("ticker")
        .set_index("ticker")
    )
    tickers = sorted(u.ticker.unique())
    delisted = meta.reindex(tickers).isdelisted.eq("Y").to_numpy()
    ff, _ = b.price_matrices(tickers, cal, delisted)
    b.HORIZONS = {name: args.days}
    lab, ends = b.labels(ff, spy)
    ri = cal.get_indexer(u.date)
    ci = pd.Index(tickers).get_indexer(u.ticker)
    assert (ri >= 0).all() and (ci >= 0).all()
    for col, mat in lab.items():
        u[col] = mat.to_numpy(dtype="float32")[ri, ci]
    for col, e in ends.items():
        u[col] = e[ri]
    # The 63-day labels recomputed the same way must match the panel's, or the matrices differ.
    b.HORIZONS = {"63d": 63}
    lab63, _ = b.labels(ff, spy)
    check = lab63["fwd_ret_63d"].to_numpy(dtype="float32")[ri, ci]
    same = np.isclose(check, u.fwd_ret_63d.to_numpy(), equal_nan=True, atol=1e-6).mean()
    assert same > 0.9999, f"63-day recompute matches only {same:.4%}"
    tmp = path.with_suffix(".tmp.parquet")  # Written aside, then renamed: running jobs never see half a file.
    u.to_parquet(tmp, compression="zstd", index=False)
    os.replace(tmp, path)
    print(
        f"added y_{name}, fwd_ret_{name}, end_{name}; 63-day check matches {same:.4%}; "
        f"rows with a {name} label: {u[f'fwd_ret_{name}'].notna().mean():.1%}"
    )


if __name__ == "__main__":
    main()
