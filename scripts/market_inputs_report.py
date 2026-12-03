"""Writes tables for scripts/market_inputs.py from its records under results/v3/market_inputs*.
Stock models: IC, MAE and direction accuracy over the nine tests, with Wilcoxon tests against ranked inputs.
Market models: forecasts pooled over the nine tests. Writes results/v3/market_inputs/report.md.
"""

import glob
import json
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from market_inputs import MARKET, market_forecasts

OUT = "results/v3/market_inputs"
ORDER = [
    "ranks",
    "raw",
    "ranks_raw",
    "ranks_mkt",
    "ranks_mkt_x",
    "ranks_raw_mkt",
    "ranks_mktpred",
    "two_stage",
    "two_stage_short",
    "two_stage_no_forecast",
    "two_stage_perfect",
]


def main():
    recs = [
        json.loads(l)
        for d in (
            OUT,
            OUT + "_mlp",
            OUT + "_x",
            OUT + "_raw",
        )  # Separate runs: linear, MLP, 1-seed linear products, raw inputs.
        for f in sorted(glob.glob(f"{d}/w*.jsonl"))
        for l in open(f)
    ]
    df = pd.DataFrame(recs)
    for c in ("model", "variant", "name"):
        if c not in df:
            df[c] = None
    # A rerun repeats the market and constant records: count each once.
    df = df.drop_duplicates(["window", "kind", "model", "variant", "name"]).reset_index(
        drop=True
    )
    st = df[df.kind == "stock"].copy()
    st["period"] = np.where(st.window <= 2023, "2018-23", "2024-26")
    lines = [
        "# Raw inputs, market inputs and a market model (nine tests, 2018-2026)",
        "",
    ]
    lines.append(f"Tests found: {sorted(st.window.unique())}")
    lines.append("")
    const = st[st.model == "none"].set_index("window")
    base_cols = ["window", "model", "variant", "ic", "mae", "dir_acc", "day_corr"]
    for model in ("logreg", "mlp", "both"):
        m = st[st.model != "none"] if model == "both" else st[st.model == model]
        if m.empty:
            continue
        rows = []
        for v in ORDER:
            x = m[m.variant == v]
            if x.empty:
                continue
            ref = m[m.variant == "ranks"].set_index(["window", "model"])
            xi = x.set_index(["window", "model"])
            common = xi.index.intersection(ref.index)
            row = dict(
                variant=v,
                n=len(x),
                ic_18_23=x[x.period == "2018-23"].ic.mean(),
                ic_24_26=x[x.period == "2024-26"].ic.mean(),
                ic_all=x.ic.mean(),
                d_ic=(xi.loc[common, "ic"] - ref.loc[common, "ic"]).mean(),
                mae=x.mae.mean(),
                dir_acc=x.dir_acc.mean(),
                day_corr=x.day_corr.mean(),
            )
            if v != "ranks" and len(common) >= 6:
                d = (xi.loc[common, "ic"] - ref.loc[common, "ic"]).to_numpy()
                row["p_ic"] = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
                e = (xi.loc[common, "mae"] - ref.loc[common, "mae"]).to_numpy()
                row["p_mae"] = wilcoxon(e).pvalue if np.any(e != 0) else np.nan
            rows.append(row)
        t = pd.DataFrame(rows)
        lines.append(f"## Stock models: {model}")
        lines.append("")
        lines.append(t.round(4).to_markdown(index=False))
        lines.append("")
    c = const[["mae", "dir_acc"]]
    lines.append(
        f"Constant forecast (training median): MAE {c.mae.mean():.4f}, direction accuracy "
        f"{c.dir_acc.mean():.4f} (= share of stock-days that went up, when the median is positive)."
    )
    lines.append("")
    per_year = st[
        st.variant.isin(
            [
                "ranks",
                "ranks_mkt",
                "ranks_mkt_x",
                "ranks_raw",
                "two_stage",
                "two_stage_perfect",
            ]
        )
    ]
    lines.append("## By test year (IC / MAE / direction accuracy)")
    lines.append("")
    pv = per_year.pivot_table(index=["model", "variant"], columns="window", values="ic")
    lines.append("IC")
    lines.append("")
    lines.append(pv.round(3).to_markdown())
    lines.append("")
    pv = per_year.pivot_table(
        index=["model", "variant"], columns="window", values="dir_acc"
    )
    lines.append("Direction accuracy")
    lines.append("")
    lines.append(pv.round(3).to_markdown())
    lines.append("")

    # Market models, pooled over all test days.
    mk = pd.read_parquet(MARKET)
    parts = []
    for w in sorted(st.window.unique()):
        start = pd.Timestamp(f"{w}-03-01")
        end = pd.Timestamp(f"{w + 1}-03-01")
        days = mk[
            (mk.date >= start) & (mk.date < end) & mk.univ_fwd63.notna()
        ].date.to_numpy()
        fc, _ = market_forecasts(mk, start, np.array([], dtype="datetime64[ns]"), days)
        by = mk.set_index("date").loc[days]
        parts.append(
            pd.DataFrame(
                {
                    "window": w,
                    "real": by.univ_fwd63.to_numpy(),
                    "long": fc["long"].to_numpy(),
                    "short": fc["short"].to_numpy(),
                    "bench": fc["bench"],
                    "spy_real": by.spy_fwd63.to_numpy(),
                    "spy_fc": fc["spy"].to_numpy(),
                },
                index=days,
            )
        )
    a = pd.concat(parts)
    a.to_parquet(f"{OUT}/market_forecasts.parquet")
    rows = []
    for name, col in (
        ("SPY since 1999, mapped", "long"),
        ("2014+, 10 numbers", "short"),
        ("training average", "bench"),
    ):
        for label, sel in (
            ("all", a.index == a.index),
            ("2018-23", a.window <= 2023),
            ("2024-26", a.window >= 2024),
        ):
            x = a[sel]
            rows.append(
                dict(
                    model=name,
                    tests=label,
                    oos_r2=1
                    - ((x.real - x[col]) ** 2).sum() / ((x.real - x.bench) ** 2).sum(),
                    corr=np.corrcoef(x.real, x[col])[0, 1]
                    if x[col].std() > 0
                    else np.nan,
                    sign_acc=(np.sign(x[col]) == np.sign(x.real)).mean(),
                    share_up=(x.real > 0).mean(),
                    days=len(x),
                )
            )
    lines.append(
        "## Market models: forecasts of the 2,000 stocks' next-63-day average return"
    )
    lines.append("")
    lines.append(
        "Out-of-sample R^2 against each test's training average (Campbell and Thompson 2008); "
        "days overlap, so 9 tests hold about 36 independent 63-day periods."
    )
    lines.append("")
    lines.append(pd.DataFrame(rows).round(4).to_markdown(index=False))
    lines.append("")
    open(f"{OUT}/report.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
