"""Print numbers on why ranks and IC, why month-end rows, and the leak rule.

Uses the deployed linear model's saved predictions for the nine tests, and the panel. Writes results/why_ic.txt.
"""

import glob

import numpy as np
import pandas as pd

PREDS = (
    "results/deployed/preds/w20??_63d_nine_return_none_logreg_logreg_l1_preds.parquet"
)

df = pd.concat(
    [pd.read_parquet(f) for f in sorted(glob.glob(PREDS))], ignore_index=True
)
g = df.groupby("date")
day = pd.DataFrame(
    {
        "pred_mean": g.prediction.mean(),
        "real_mean": g.fwd_ret_63d.mean(),
        "ic": g.apply(lambda x: x.prediction.corr(x.fwd_ret_63d, method="spearman")),
    }
)
print(
    f"== 1. Daily averages, {len(day)} test days {day.index.min().date()}..{day.index.max().date()}"
)
print(
    f"model's daily average prediction: {day.pred_mean.min():+.3f} to {day.pred_mean.max():+.3f}"
)
lo, hi = day.real_mean.idxmin(), day.real_mean.idxmax()
print(
    f"real daily average: {day.real_mean[lo]:+.3f} ({lo.date()}) to {day.real_mean[hi]:+.3f} ({hi.date()})"
)
for d in ["2020-02-19", "2020-03-23", "2021-11-08", "2024-05-31"]:
    r = day.loc[d]
    print(
        f"  {d}: predicted {r.pred_mean:+.3f}, real {r.real_mean:+.3f}, IC {r.ic:+.3f}"
    )
a = df[(df.ticker == "AAPL") & (df.date == "2024-05-31")].iloc[0]
print(f"AAPL 2024-05-31: predicted {a.prediction:+.4f}, real {a.fwd_ret_63d:+.4f}")

print("== 2. Percentage error vs IC")
c, med = df.prediction.mean(), df.fwd_ret_63d.median()
df["shifted"] = (
    df.prediction - g.prediction.transform("mean") + g.fwd_ret_63d.transform("mean")
)
for name, p in [
    ("model", df.prediction),
    (f"constant {c:+.4f}", c),
    (f"constant median {med:+.4f}", med),
    ("model shifted to each day's real average", df.shifted),
]:
    print(f"MAE {name}: {(p - df.fwd_ret_63d).abs().mean():.4f}")
ic_shift = (
    df.groupby("date")
    .apply(lambda x: x.shifted.corr(x.fwd_ret_63d, method="spearman"))
    .mean()
)
print(f"IC model {day.ic.mean():.4f}, IC shifted {ic_shift:.4f}")

p = pd.read_parquet(
    "data/processed/panel.parquet",
    columns=[
        "date",
        "ticker",
        "fwd_ret_63d",
        "end_63d",
        "ret_21d",
        "r_ret_21d",
        "r_mom_12_1",
        "is_month_end",
    ],
)
q = p.dropna(subset=["fwd_ret_63d"])
print("== 3. Share of 63-day return variance that is the day's average (market part)")
for name, y in [
    ("raw", q.fwd_ret_63d),
    ("clipped 1%/99%", q.fwd_ret_63d.clip(*q.fwd_ret_63d.quantile([0.01, 0.99]))),
]:
    m = y.groupby(q.date).transform("mean")
    print(f"{name}: {((m - y.mean()) ** 2).mean() / ((y - y.mean()) ** 2).mean():.3f}")

print("== 4. The same raw input on two days")
for d in ["2020-03-23", "2024-05-31"]:
    x = p[p.date == d]
    print(
        f"{d}: median 21-day return {x.ret_21d.median():+.3f}; rank of -13.7%: {(x.ret_21d < -0.137).mean():.3f};"
        f" rank of +13.7%: {(x.ret_21d < 0.137).mean():.3f}"
    )

print("== 5. One market indicator: last quarter's market return vs the next quarter's")
blocks = q.groupby("date").fwd_ret_63d.mean().iloc[::63].reset_index(drop=True)
r = blocks.iloc[1:].reset_index(drop=True).corr(blocks.iloc[:-1].reset_index(drop=True))
n = len(blocks) - 1
print(
    f"{len(blocks)} non-overlapping 63-day periods; r = {r:.3f} over {n} pairs, t = {r * np.sqrt((n - 2) / (1 - r * r)):.2f}"
)

print("== 6. Month-end rows: Apple's labels on nearby days")
days = np.sort(p.date.unique())
pos = {pd.Timestamp(d): i for i, d in enumerate(days)}
dates = pd.to_datetime(["2024-04-30", "2024-05-31", "2024-06-03", "2024-06-28"])
ap = p[(p.ticker == "AAPL") & p.date.isin(dates)]
for _, row in ap.iterrows():
    shared = max(0, 63 - abs(pos[row.date] - pos[pd.Timestamp("2024-05-31")]))
    print(
        f"  {row.date.date()}: label {row.fwd_ret_63d:+.4f} to {row.end_63d.date()}, shares {shared} of 63 days with"
        f" 2024-05-31; ranks: 21-day return {row.r_ret_21d:.3f}, 12-1 momentum {row.r_mom_12_1:.3f}"
    )

print("== 7. Leak rule before the March 2025 final test")
fs = pd.Timestamp("2025-03-01")
me = q[q.is_month_end]
ok = me[me.end_63d < fs]
last = ok.date.max()
print(
    f"last month-end training row: {last.date()} (label ends {ok[ok.date == last].end_63d.max().date()})"
)
dropped = sorted(me[(me.date < fs) & (me.end_63d >= fs)].date.unique())
print("month ends dropped:", ", ".join(str(pd.Timestamp(d).date()) for d in dropped))
dl = q[(q.date < fs) & (q.end_63d < fs)]
print(
    f"last daily training row: {dl.date.max().date()}; rows: month-end {len(ok):,}, daily {len(dl):,}"
)
