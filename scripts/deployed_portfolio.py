"""Long-short portfolio view of the deployed models' IC, plus IC by stock size.

Each month end, buys the top 10% and sells the bottom 10% of 2,000 stocks by prediction, held 63 trading days.
Run: .venv/bin/python scripts/deployed_portfolio.py -> figures and CSVs.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import deployed_common as c  # noqa: E402

PREDS = c.OUT / "preds"
FILE = {
    "none_logreg": "logreg_l1",
    "k8_logreg": "logreg_l1_newsk8",
    "none_mlp": "mlp_s5_l1",
    "k8_mlp": "mlp_s5_l1_newsk8",
}
KEY = ["combo", "window", "date"]


def load_preds():
    rows = []
    for y in c.YEARS:
        for k, label in FILE.items():
            f = PREDS / f"w{y}_63d_nine_return_{k}_{label}_preds.parquet"
            rows.append(pd.read_parquet(f).assign(window=y, combo=k))
    return pd.concat(rows, ignore_index=True)


def per_date_spearman(df, x, y, by):
    """Per-group Spearman correlation of x and y (rank within group, then Pearson)."""
    g = df.groupby(by)
    t = pd.DataFrame({k: df[k] for k in by}).assign(rx=g[x].rank(), ry=g[y].rank())
    t["rx"] -= t.groupby(by).rx.transform("mean")
    t["ry"] -= t.groupby(by).ry.transform("mean")
    t["xy"], t["xx"], t["yy"] = t.rx * t.ry, t.rx**2, t.ry**2
    s = t.groupby(by)[["xy", "xx", "yy"]].sum()
    return s.xy / np.sqrt(s.xx * s.yy)


def spread_tables(m, daily_ic, year_ic):
    """Top-minus-bottom decile per month end (mean and median), by year and overall."""
    port = (
        m.groupby(KEY + ["decile"])
        .agg(
            ret=("fwd_ret_63d", "mean"),
            med=("fwd_ret_63d", "median"),
            excess=("excess", "mean"),
            rank=("ret_pct", "mean"),
            skew=("fwd_ret_63d", "skew"),
        )
        .reset_index()
    )
    wide = port.pivot_table(index=KEY, columns="decile", values=["ret", "med"])
    ls = pd.DataFrame(
        {
            "ls": wide[("ret", 10)] - wide[("ret", 1)],
            "ls_median": wide[("med", 10)] - wide[("med", 1)],
            "top": wide[("ret", 10)],
            "bottom": wide[("ret", 1)],
        }
    ).reset_index()
    ls["universe"] = m.groupby(KEY).fwd_ret_63d.mean().to_numpy()
    ls["non_overlap"] = ls.date.dt.month.isin([3, 6, 9, 12])
    ls = ls.merge(daily_ic.rename("ic_date").reset_index(), on=KEY)

    def pos(s):
        return (s > 0).mean()

    yr = ls.groupby(["combo", "window"]).agg(
        ls_mean=("ls", "mean"),
        hit=("ls", pos),
        ls_median=("ls_median", "mean"),
        hit_median=("ls_median", pos),
        n=("ls", "size"),
        top=("top", "mean"),
        bottom=("bottom", "mean"),
        universe=("universe", "mean"),
    )
    yr = (
        yr.join(
            ls[ls.non_overlap]
            .groupby(["combo", "window"])
            .ls.agg(ls_nonoverlap="mean", n_nonoverlap="size")
        )
        .join(year_ic)
        .reset_index()
    )

    tot = ls.groupby("combo").agg(
        ls_mean=("ls", "mean"),
        ls_sd=("ls", "std"),
        hit=("ls", pos),
        ls_median=("ls_median", "mean"),
        hit_median=("ls_median", pos),
        n=("ls", "size"),
        top=("top", "mean"),
        bottom=("bottom", "mean"),
        universe=("universe", "mean"),
    )
    tot = tot.join(
        ls[ls.non_overlap]
        .groupby("combo")
        .ls.agg(ls_nonoverlap="mean", sd_nonoverlap="std", n_nonoverlap="size")
    )
    tot["ann_spread_approx"] = (
        4 * tot.ls_nonoverlap
    )  # Four 63-day holds a year, not compounded.
    tot["sharpe_approx"] = (
        2 * tot.ls_nonoverlap / tot.sd_nonoverlap
    )  # sqrt(4) holds a year.
    tot["corr_ls_ic_years"] = [
        np.corrcoef(yr[yr.combo == k].ls_mean, yr[yr.combo == k].ic)[0, 1]
        for k in tot.index
    ]
    tot["corr_ls_ic_month_ends"] = [
        np.corrcoef(ls[ls.combo == k].ls, ls[ls.combo == k].ic_date)[0, 1]
        for k in tot.index
    ]
    tot["corr_hit_ic_years"] = [
        np.corrcoef(yr[yr.combo == k].hit, yr[yr.combo == k].ic)[0, 1]
        for k in tot.index
    ]
    tot["ic"] = year_ic.groupby("combo").mean()
    for col in (
        "ls",
        "ls_median",
    ):  # Month ends overlap 3 deep: blocks of 3 month ends.
        ci = [
            c.block_ci(
                ls[ls.combo == k].sort_values("date")[col].to_numpy(), block=3, seed=1
            )[1:]
            for k in tot.index
        ]
        tot[f"{col}_lo"], tot[f"{col}_hi"] = zip(*ci)
    return port, ls, yr, tot


def fig_portfolio(yr):
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.5, 1]}
    )
    off = np.linspace(-0.3, 0.3, 4)
    for j, (k, name, color, ls_) in enumerate(c.COMBOS):
        s = yr[yr.combo == k]
        a1.bar(
            np.arange(len(s)) + off[j],
            100 * s.ls_mean,
            0.19,
            color=color,
            alpha=1 if ls_ == "-" else 0.5,
            label=name,
        )
        a2.scatter(
            s.ic, 100 * s.ls_mean, s=12, color=color, marker="o" if ls_ == "-" else "^"
        )
    a1.axhline(0, color="#7f7f7f", lw=0.5)
    a1.set_xticks(range(len(c.YEARS)))
    a1.set_xticklabels(c.YEARS, fontsize=7)
    a1.set_xlabel("final test year (12 month ends each; 2026: 5)")
    a1.set_ylabel("top 10% minus bottom 10%,\nmean 63-day return (%)")
    a1.legend(fontsize=6, frameon=False, ncol=2, loc="lower left")
    c.style(a1)
    a2.axhline(0, color="#7f7f7f", lw=0.5)
    a2.axvline(0, color="#7f7f7f", lw=0.5)
    b = np.polyfit(yr.ic, 100 * yr.ls_mean, 1)
    xx = np.array([yr.ic.min(), yr.ic.max()])
    a2.plot(xx, np.polyval(b, xx), color="#7f7f7f", lw=0.7, ls=":")
    a2.set_xlabel("year's IC (all days)")
    a2.set_ylabel("year's mean spread (%)")
    a2.text(
        0.03,
        0.97,
        f"r = {np.corrcoef(yr.ic, yr.ls_mean)[0, 1]:.2f} (36 cases)\n"
        f"spread at IC 0: {b[1]:.1f}%\n+{b[0] / 100:.2f}% per +0.01 IC",
        transform=a2.transAxes,
        fontsize=7,
        va="top",
    )
    c.style(a2)
    c.save(fig, "fig_portfolio")


def fig_deciles(port):
    dec = (
        port.groupby(["combo", "decile"])[["excess", "rank", "skew"]].mean().unstack(0)
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for k, name, color, ls_ in c.COMBOS:
        kw = dict(
            color=color,
            ls=ls_,
            marker="o" if ls_ == "-" else "^",
            ms=3,
            lw=1,
            label=name,
        )
        a1.plot(dec.index, 100 * dec[("excess", k)], **kw)
        a2.plot(dec.index, 100 * dec[("rank", k)], **kw)
    a1.axhline(0, color="#7f7f7f", lw=0.5)
    a2.axhline(50, color="#7f7f7f", lw=0.5)
    a1.set_ylabel("mean 63-day return\nminus universe mean (%)")
    a2.set_ylabel("mean percentile of the\n63-day return (50 = middle)")
    a1.set_title("what an equal-weight portfolio earns", fontsize=8)
    a2.set_title("what the IC measures (ranks)", fontsize=8)
    for ax in (a1, a2):
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("prediction decile at the month end (10 = highest)", fontsize=8)
        c.style(ax)
    a2.legend(fontsize=6.5, frameon=False, loc="upper left")
    c.save(fig, "fig_deciles")
    return dec


def size_analysis(p):
    mc = pd.read_parquet(
        "data/processed/panel.parquet",
        columns=["date", "ticker", "marketcap"],
        filters=[("date", ">=", pd.Timestamp("2018-03-01"))],
    )
    mc["size_rank"] = mc.groupby("date").marketcap.rank(ascending=False, method="first")
    p = p.merge(mc[["date", "ticker", "size_rank"]], on=["date", "ticker"], how="left")
    print("rows without a market value rank:", int(p.size_rank.isna().sum()))
    p["size_group"] = np.where(p.size_rank <= 500, "top 500", "501-2,000")
    sz = per_date_spearman(
        p, "prediction", "fwd_ret_63d", ["combo", "window", "size_group", "date"]
    )
    sy = sz.groupby(["combo", "window", "size_group"]).mean().rename("ic").reset_index()
    sy.round(5).to_csv(c.OUT / "size_ic.csv", index=False)
    rows = []
    for (
        k
    ) in FILE:  # Difference of the two groups' daily IC, block-bootstrapped over days.
        a = sz.xs(k, level="combo")
        dd = a.xs("top 500", level="size_group") - a.xs("501-2,000", level="size_group")
        mean, lo, hi = c.block_ci(dd.sort_index(level="date").to_numpy(), seed=2)
        yrs = sy[sy.combo == k].pivot(index="window", columns="size_group", values="ic")
        rows.append(
            dict(
                combo=k,
                top500=a.xs("top 500", level="size_group").mean(),
                rest=a.xs("501-2,000", level="size_group").mean(),
                diff=mean,
                lo=lo,
                hi=hi,
                years_top500_lower=int((yrs["top 500"] < yrs["501-2,000"]).sum()),
            )
        )
    st = pd.DataFrame(rows)
    st.round(5).to_csv(c.OUT / "size_summary.csv", index=False)
    print(st.round(4).to_string(index=False))
    print(sy.pivot_table(index="window", columns="size_group", values="ic").round(4))

    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    g4 = sy.groupby(["window", "size_group"]).ic.mean().unstack()
    x = np.arange(len(g4))
    ax.bar(x - 0.2, g4["top 500"], 0.4, color="#4C72B0", label="500 largest")
    ax.bar(x + 0.2, g4["501-2,000"], 0.4, color="#DD8452", label="stocks 501-2,000")
    for k in FILE:
        s = sy[sy.combo == k].pivot(index="window", columns="size_group", values="ic")
        ax.plot(x - 0.2, s["top 500"], ".", color="#1f3b63", ms=2.5)
        ax.plot(x + 0.2, s["501-2,000"], ".", color="#8a4b1c", ms=2.5)
    ax.axhline(0, color="#7f7f7f", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(g4.index, fontsize=7)
    ax.set_xlabel("final test year (bars: mean of 4 combos; dots: each combo)")
    ax.set_ylabel("IC within the size group")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    c.style(ax)
    c.save(fig, "fig_size")


def main():
    p = load_preds()
    cal = pd.read_parquet(
        "data/processed/panel.parquet",
        columns=["date", "is_month_end"],
        filters=[("date", ">=", pd.Timestamp("2018-03-01"))],
    ).drop_duplicates()
    month_ends = set(cal.loc[cal.is_month_end, "date"])
    daily_ic = per_date_spearman(p, "prediction", "fwd_ret_63d", KEY)
    year_ic = daily_ic.groupby(["combo", "window"]).mean().rename("ic")

    m = p[p.date.isin(month_ends)].copy()
    g = m.groupby(["combo", "date"])
    m["decile"] = np.ceil(g.prediction.rank(pct=True) * 10).clip(1, 10).astype(int)
    m["excess"] = m.fwd_ret_63d - g.fwd_ret_63d.transform("mean")
    m["ret_pct"] = g.fwd_ret_63d.rank(pct=True)
    port, ls, yr, tot = spread_tables(m, daily_ic, year_ic)
    ls.to_csv(c.OUT / "portfolio_month_ends.csv", index=False, float_format="%.5f")
    yr.round(5).to_csv(c.OUT / "portfolio_by_year.csv", index=False)
    tot.round(5).to_csv(c.OUT / "portfolio_summary.csv")

    pd.set_option("display.width", 220)
    print(tot.round(4).T)
    for v in ("ls_mean", "hit", "ls_median", "ic"):
        print(v)
        print(yr.pivot(index="window", columns="combo", values=v).round(4))
    b = np.polyfit(yr.ic, yr.ls_mean, 1)
    print(
        "pooled 36 cases: corr(ls_mean, ic) %.3f, slope %.3f, intercept %.4f"
        % (np.corrcoef(yr.ic, yr.ls_mean)[0, 1], b[0], b[1])
    )
    fig_portfolio(yr)
    dec = fig_deciles(port)
    dec.round(5).to_csv(c.OUT / "portfolio_deciles.csv")
    print((100 * dec[["excess", "rank"]]).round(2))
    print(dec["skew"].round(2))
    size_analysis(p)


if __name__ == "__main__":
    main()
