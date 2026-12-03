"""Plots each method's mean squared gap, pooled over draws and cases, as bias^2 plus variance.
For random methods the variance splits into case-to-case and draw-to-draw parts.
Usage: .venv/bin/python scripts/compare_decomp.py -> fig3_error_decomposition.{png,pdf}
"""

import numpy as np
import pandas as pd

import compare_common as c

plt = c.plt


def main():
    est, actual = c.load()
    rows = []
    for m in c.ORDER:
        e = est[est.method == m]
        bias = e.gap.mean()
        mse = (e.gap**2).mean()
        case_mean = e.groupby(c.KEYS).gap.transform("mean")
        within = ((e.gap - case_mean) ** 2).mean()  # Draw-to-draw, 0 for fixed methods.
        between = ((case_mean - bias) ** 2).mean()
        rows.append(dict(method=m, mse=mse, bias2=bias**2, between=between, within=within,
                         rmse=np.sqrt(mse), bias=bias))
    t = pd.DataFrame(rows).set_index("method")
    assert np.allclose(t.mse, t.bias2 + t.between + t.within)
    loo, allm = c.floors(actual)
    f_loo, f_all = (loo**2).mean(), (allm**2).mean()

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    x = np.arange(len(t))
    k = 1e3  # Plot in units of 10^-3.
    ax.bar(x, t.bias2 * k, color="#C44E52", label="bias\u00b2")
    ax.bar(x, t.between * k, bottom=t.bias2 * k, color="#4C72B0", label="variance across cases")
    ax.bar(x, t.within * k, bottom=(t.bias2 + t.between) * k, color="#9ecae1",
           label="variance across draws (random methods)")
    ax.axhline(f_loo * k, color="k", ls="--", lw=0.9,
               label=f"floor: other years' mean actual IC ({f_loo*k:.1f})")
    ax.axhline(f_all * k, color="#7f7f7f", ls=":", lw=0.9,
               label=f"floor: long-run mean actual IC ({f_all*k:.1f})")
    for i, (m, r) in enumerate(t.iterrows()):
        ax.text(i, r.mse * k + 0.15, f"{r.mse*k:.1f}", ha="center", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([c.NAMES[m] for m in t.index], rotation=40, ha="right")
    for lab, m in zip(ax.get_xticklabels(), t.index):
        lab.set_color(c.COLOR[m])
    ax.set_ylabel("mean squared gap (\u00d710\u207b\u00b3)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    ax.set_ylim(0, 15)
    c.clean(ax)
    fig.tight_layout()
    c.save(fig, "fig3_error_decomposition")
    t["bias2_share"] = t.bias2 / t.mse
    t.to_csv(f"{c.OUT}/fig3_error_decomposition.csv")
    print((t * 1).round(5))
    print(f"floor MSE other-years {f_loo:.5f} (RMSE {np.sqrt(f_loo):.3f}); long-run {f_all:.5f} "
          f"(RMSE {np.sqrt(f_all):.3f})")


if __name__ == "__main__":
    main()
