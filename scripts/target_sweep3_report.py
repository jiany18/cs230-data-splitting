"""Summarize scripts/target_sweep3.py: multi-class via the main code, absolute-error
tuning (picked on 2018-2023, checked on 2024-now), and daily training rows.

  .venv/bin/python scripts/target_sweep3_report.py
"""

import glob
import json
import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path("results/v2/target_sweep3")
R2 = pathlib.Path("results/v2/target_sweep2/target_sweep2.csv")
SELECT = list(range(2018, 2024))
CONFIRM = [2024, 2025, 2026]
MODELS = {"logreg": "Linear", "lgbm": "LightGBM", "mlp": "MLP"}


def split_means(df, metric="ic"):
    s = df[df.window.isin(SELECT)].groupby(["target", "model"])[metric].mean().unstack()
    c = (
        df[df.window.isin(CONFIRM)]
        .groupby(["target", "model"])[metric]
        .mean()
        .unstack()
    )
    return s, c


def main():
    rows = [json.loads(l) for f in glob.glob(str(OUT / "*_w*.jsonl")) for l in open(f)]
    r = pd.DataFrame(rows).drop_duplicates(
        ["window", "part", "model", "target"], keep="last"
    )
    lines = ["# Round 3: multi-class tenths, retuned settings, daily training rows\n"]
    base = pd.read_csv(R2) if R2.exists() else None

    cls = r[r.part == "classes"]
    if not cls.empty:
        lines.append(
            f"## Multi-class through the main code (windows: {sorted(cls.window.unique().tolist())})\n"
        )
        s, c = split_means(cls)
        t = pd.concat({"IC 2018-23": s, "IC 2024-now": c}, axis=1).round(3)
        t.columns = [f"{p} {MODELS.get(m, m)}" for p, m in t.columns]
        lines.append(t.to_markdown() + "\n")

    tun = r[r.part == "tuning"]
    if not tun.empty:
        lines.append("## Absolute-error loss with other settings\n")
        lines.append(
            "Each setting's mean IC on 2018-23 picks the winner; its 2024-now IC is the check. "
            "Setting 0-11 (LightGBM) vary leaves and rows per leaf; MLP settings vary layers, "
            "dropout and learning rate.\n"
        )
        for m in ["lgbm", "mlp"]:
            d = tun[tun.model == m]
            if d.empty:
                continue
            per = (
                d.groupby(["target", "params"])
                .apply(
                    lambda g: pd.Series(
                        {
                            "IC 2018-23": g[g.window.isin(SELECT)].ic.mean(),
                            "windows 2018-23": g.window.isin(SELECT).sum(),
                            "IC 2024-now": g[g.window.isin(CONFIRM)].ic.mean(),
                            "windows 2024-now": g.window.isin(CONFIRM).sum(),
                        }
                    )
                )
                .reset_index()
                .sort_values("IC 2018-23", ascending=False)
            )
            lines.append(f"### {MODELS[m]}\n")
            lines.append(
                per.drop(columns="target").round(4).to_markdown(index=False) + "\n"
            )
            if base is not None:
                b = base[(base.model == m) & (base.target == "l1_raw")]
                lines.append(
                    f"Default settings (round 2): IC 2018-23 {b[b.window.isin(SELECT)].ic.mean():.4f}, "
                    f"2024-now {b[b.window.isin(CONFIRM)].ic.mean():.4f}.\n"
                )

    day = r[r.part == "daily"]
    if not day.empty:
        lines.append("## Training on every trading day (absolute error)\n")
        s, c = split_means(day)
        t = pd.concat({"IC 2018-23": s, "IC 2024-now": c}, axis=1).round(4)
        t.columns = [f"{p} {MODELS.get(m, m)}" for p, m in t.columns]
        lines.append(t.to_markdown() + "\n")
        if base is not None:
            b = base[base.target == "l1_raw"]
            bs, bc = (
                b[b.window.isin(w)].groupby("model").ic.mean()
                for w in (SELECT, CONFIRM)
            )
            lines.append(
                "Month-end rows (round 2) for comparison: "
                + ", ".join(
                    f"{MODELS[m]} {bs.get(m, np.nan):.4f} / {bc.get(m, np.nan):.4f}"
                    for m in MODELS
                )
                + ".\n"
            )
        n = day.groupby("window").n_train_rows.max()
        lines.append(
            "Training rows per window: "
            + ", ".join(f"{w}: {int(v):,}" for w, v in n.items())
            + ".\n"
        )
    (OUT / "summary.md").write_text("\n".join(lines))
    r.to_csv(OUT / "target_sweep3.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
