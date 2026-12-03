"""Figure 4: the deployed models' IC vs their IC beyond styles, per final-test year.
IC beyond styles is the IC after removing seven style exposures from the predictions. The difference is the style part, approximately.
Run: .venv/bin/python scripts/deployed_beyond.py
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
import deployed_common as c  # noqa: E402


def main():
    r = c.nine_records().assign(style=lambda d: d.ic - d.ic_beyond)
    r.round(4).to_csv(c.OUT / "ic_beyond_by_year.csv", index=False)
    m = r.groupby("window")[["ic", "ic_beyond", "style"]].mean()

    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    x = np.arange(len(m))
    a1.bar(x - 0.2, m.ic, 0.4, color="#4C72B0", label="IC")
    a1.bar(x + 0.2, m.ic_beyond, 0.4, color="#55A868", label="IC beyond styles")
    for (
        k,
        name,
        color,
        ls,
    ) in c.COMBOS:  # Each combo as a dot over the 4-combo mean bars.
        s = r[r.combo == k].set_index("window")
        a1.plot(x - 0.2, s.ic, ".", color="#1f3b63", ms=2.5)
        a1.plot(x + 0.2, s.ic_beyond, ".", color="#2b5e35", ms=2.5)
    a1.axhline(0, color="#7f7f7f", lw=0.5)
    a1.set_xticks(x)
    a1.set_xticklabels(m.index, fontsize=7)
    a1.set_xlabel("final test year (bars: mean of 4 combos; dots: each combo)")
    a1.set_ylabel("IC")
    a1.legend(fontsize=7, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    c.style(a1)
    for k, name, color, ls in c.COMBOS:
        s = r[r.combo == k]
        a2.scatter(
            s["style"],
            s.ic,
            s=12,
            color=color,
            marker="o" if ls == "-" else "^",
            label=name,
            alpha=0.85,
        )
    lim = [-0.14, 0.12]
    a2.plot(lim, np.array(lim) + r.ic_beyond.mean(), color="#7f7f7f", lw=0.6, ls=":")
    a2.axhline(0, color="#7f7f7f", lw=0.5)
    a2.axvline(0, color="#7f7f7f", lw=0.5)
    a2.set_xlabel("style part (IC - IC beyond)")
    a2.set_ylabel("IC")
    a2.legend(fontsize=6, frameon=False, loc="upper left")
    c.style(a2)
    c.save(fig, "fig_ic_beyond")

    pd.set_option("display.width", 200)
    print(r.pivot(index="window", columns="combo", values="ic_beyond"))
    print(m.round(4))
    sd = r.groupby("combo")[["ic", "ic_beyond", "style"]].std(ddof=1)
    print("SD across years per combo:\n", sd.round(4))
    print(
        "mean per combo:\n",
        r.groupby("combo")[["ic", "ic_beyond", "style"]].mean().round(4),
    )
    print("SD across years of 4-combo mean:", m.std(ddof=1).round(4).to_dict())
    print(
        "share of across-year IC variance from style part (var(style)+cov)/var(ic):",
        round(
            float(
                (m["style"].var() + np.cov(m["style"], m.ic_beyond)[0, 1]) / m.ic.var()
            ),
            3,
        ),
    )
    print(
        "corr(ic, style) across 36 cases:",
        round(float(np.corrcoef(r.ic, r["style"])[0, 1]), 3),
        " corr(ic, ic_beyond):",
        round(float(np.corrcoef(r.ic, r.ic_beyond)[0, 1]), 3),
    )
    print(
        "years with ic_beyond > 0 per combo:",
        (r.ic_beyond > 0).groupby(r.combo).sum().to_dict(),
    )


if __name__ == "__main__":
    main()
