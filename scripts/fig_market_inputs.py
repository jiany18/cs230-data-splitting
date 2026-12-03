"""Plots (a) the 2,000 stocks' real next-63-day average return against the market models' forecasts.
Plots (b) up/down accuracy and MAE of the MLP for each way of using market information.
Usage: .venv/bin/python scripts/fig_market_inputs.py -> results/figures/fig_market_inputs.{pdf,png}
"""

import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = "results/figures/fig_market_inputs"
f = pd.read_parquet("results/v3/market_inputs/market_forecasts.parquet").sort_index()
recs = [
    json.loads(l)
    for p in sorted(glob.glob("results/v3/market_inputs_mlp/w*.jsonl"))
    for l in open(p)
]
st = pd.DataFrame([r for r in recs if r["kind"] == "stock"]).drop_duplicates(
    ["window", "model", "variant"]
)
const = st[st.model == "none"]
mlp = st[st.model == "mlp"].groupby("variant")[["mae", "dir_acc", "ic"]].mean()
bars = [
    ("No model:\nalways +1.9%", const.dir_acc.mean(), const.mae.mean(), None),
    ("Ranks only\n(current)", *mlp.loc["ranks", ["dir_acc", "mae", "ic"]]),
    ("+ market\nnumbers", *mlp.loc["ranks_mkt", ["dir_acc", "mae", "ic"]]),
    ("+ real values\n+ market", *mlp.loc["ranks_raw_mkt", ["dir_acc", "mae", "ic"]]),
    ("Market model\n+ stock model", *mlp.loc["two_stage", ["dir_acc", "mae", "ic"]]),
    (
        "Perfect market\nforecast",
        *mlp.loc["two_stage_perfect", ["dir_acc", "mae", "ic"]],
    ),
]

fig, (a, b) = plt.subplots(
    1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.25, 1]}
)
a.axhline(0, color="0.6", lw=0.6)
a.plot(
    f.index, 100 * f.real, color="black", lw=1.1, label="Real average (2,000 stocks)"
)
a.plot(
    f.index,
    100 * f["long"],
    color="tab:orange",
    lw=1.2,
    label="Market model (SPY since 1999)",
)
a.plot(
    f.index,
    100 * f["short"],
    color="tab:blue",
    lw=0.9,
    ls="--",
    label="Market model (2014+, 10 numbers)",
)
a.plot(f.index, 100 * f.bench, color="0.5", lw=1.0, ls=":", label="Training average")
for d, txt in (("2020-02-19", "Feb 19, 2020"), ("2020-03-23", "Mar 23, 2020")):
    t = pd.Timestamp(d)
    a.annotate(
        f"{txt}\nreal {100 * f.real[t]:+.0f}%",
        (t, 100 * f.real[t]),
        xytext=(22, -6 if f.real[t] < 0 else -10),
        textcoords="offset points",
        fontsize=7.5,
        arrowprops=dict(arrowstyle="-", lw=0.5),
    )
a.set_ylabel("Next 63 trading days, %")
a.set_title("(a) Forecasting the market's next 63 days", fontsize=10, loc="left")
a.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False, ncol=2)
a.set_ylim(-45, 60)

xs = range(len(bars))
colors = ["0.75", "tab:gray", "tab:blue", "tab:purple", "tab:orange", "tab:green"]
b.bar(xs, [100 * x[1] for x in bars], color=colors)
b.axhline(100 * bars[0][1], color="black", lw=0.7, ls="--")
for i, (_, acc, mae, ic) in enumerate(bars):
    extra = "" if ic is None else f"\nIC {ic:.3f}"
    b.text(
        i,
        100 * acc + 0.6,
        f"{100 * acc:.0f}%\nMAE {100 * mae:.1f}{extra}",
        ha="center",
        va="bottom",
        fontsize=7,
    )
b.set_xticks(list(xs), [x[0] for x in bars], fontsize=6.8)
b.set_ylim(40, 78)
b.set_ylabel("Up/down right (% of stock-days)")
b.set_title(
    "(b) MLP, mean of 9 tests: up/down right, MAE (points), IC",
    fontsize=10,
    loc="left",
)
fig.tight_layout()
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=160)
print(OUT, bars)
