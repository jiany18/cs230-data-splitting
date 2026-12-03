"""Write labels for an extra horizon to their own file, reusing build_dataset's price matrices and label rule.

.venv/bin/python scripts/add_labels.py 21  -> data/processed/labels_21d.parquet
It first checks that the 63-day label recomputed this way matches the panel.
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import build_dataset as bd  # noqa: E402


def main():
    days = int(sys.argv[1])
    name = f"{days}d"
    panel = pd.read_parquet(
        bd.OUT / "panel.parquet", columns=["ticker", "date", "fwd_ret_63d", "end_63d"]
    )
    spy = bd.spy_prices()
    cal = spy.index
    meta = bd.read("tickers", ["table", "ticker", "isdelisted"])
    meta = meta[meta.table == "SF1"].drop_duplicates("ticker").set_index("ticker")
    tickers = sorted(panel.ticker.unique())
    delisted = meta.reindex(tickers).isdelisted.eq("Y").to_numpy()
    ff, _ = bd.price_matrices(tickers, cal, delisted)
    bd.HORIZONS = {name: days, "63d": 63}
    lab, ends = bd.labels(ff, spy)
    ri, ci = cal.get_indexer(panel.date), pd.Index(tickers).get_indexer(panel.ticker)
    assert (ri >= 0).all() and (ci >= 0).all()
    check = lab["fwd_ret_63d"].to_numpy(dtype="float32")[ri, ci]
    same = np.isclose(
        check, panel.fwd_ret_63d.to_numpy(), equal_nan=True, rtol=1e-5, atol=1e-7
    )
    end_same = (
        pd.Series(ends["end_63d"][ri]).values == panel.end_63d.values
    ) | panel.end_63d.isna().values
    print(
        f"63-day check: {same.mean():.6f} of returns and {end_same.mean():.6f} of end dates match the panel"
    )
    assert same.mean() > 0.9999 and end_same.mean() > 0.9999, (
        "label rule does not reproduce the panel"
    )
    out = panel[["ticker", "date"]].copy()
    out[f"y_{name}"] = lab[f"y_{name}"].to_numpy(dtype="float32")[ri, ci]
    out[f"fwd_ret_{name}"] = lab[f"fwd_ret_{name}"].to_numpy(dtype="float32")[ri, ci]
    out[f"end_{name}"] = ends[f"end_{name}"][ri]
    path = bd.OUT / f"labels_{name}.parquet"
    out.to_parquet(path, index=False)
    r = out[f"fwd_ret_{name}"]
    print(
        f"wrote {path}: {len(out):,} rows, {r.notna().mean():.4f} labeled; mean {r.mean():.4f}, SD {r.std():.4f}"
    )


if __name__ == "__main__":
    main()
