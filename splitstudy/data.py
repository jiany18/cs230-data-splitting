"""Load the panel and split off a final test window."""

import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PANEL = os.environ.get("PANEL_PATH", "data/processed/panel.parquet")  # Override to use another universe.
EXTRA_LABELS = os.environ.get("EXTRA_LABELS")  # Extra horizons, e.g. data/processed/labels_21d.parquet.
NEWS = "data/processed/news_features.parquet"
EXTRA = "data/processed/extra_features.parquet"  # scripts/build_extra_features.py
MORE_SETS = {
    "sue": ("r_sue_",),
    "mac": ("r_mac_",),
    "sue_mac": ("r_sue_", "r_mac_"),
    "emb": ("r_emb_",),  # News text embeddings (scripts/build_emb_features.py).
    "text": ("r_evt_", "r_ins_", "r_nov_", "r_top_"),
    "lm": ("r_lm_",),
    "kkx": ("r_kkx1_", "r_kkx63_"),
    "flsesg": ("r_fls_", "r_esg_"),
    "insider": ("r_insider_",),
    "smom": ("r_smom_",),  # Style momentum (scripts/build_style_momentum.py).
    "long": ("r_long_",),  # 2-4 year look-back inputs (scripts/build_long_features.py).
    # The union of the text, emb, lm, kkx, flsesg and insider sets.
    "allnew": ("r_evt_", "r_ins_", "r_nov_", "r_top_", "r_emb_", "r_lm_", "r_kkx1_", "r_kkx63_",
               "r_fls_", "r_esg_", "r_insider_"),
}
TEXT = "data/processed/text_features.parquet"
MORE_FILES = {
    "r_sue_": EXTRA,
    "r_mac_": EXTRA,
    "r_emb_": "data/processed/emb_features.parquet",
    **{p: TEXT for p in ("r_evt_", "r_ins_", "r_nov_", "r_top_")},
    "r_lm_": "data/processed/lm_features.parquet",
    "r_kkx1_": "data/processed/kkx_features.parquet",
    "r_kkx63_": "data/processed/kkx_features.parquet",
    "r_fls_": "data/processed/flsesg_features.parquet",
    "r_esg_": "data/processed/flsesg_features.parquet",
    "r_insider_": "data/processed/insider_features.parquet",
    "r_smom_": "data/processed/style_mom_features.parquet",
    "r_long_": "data/processed/long_features.parquet",
}
HORIZONS = ["1d", "63d", "126d"]
# "k8" is the 8-K filings only.
NEWS_SETS = {"k8": ("r_k8_",), "steady": ("r_k8_", "r_news_steady_"), "all": ("r_k8_", "r_news_all_"),
             "every": ("r_k8_", "r_news_steady_", "r_news_all_"),
             # The 8 inputs with the largest |IC| on rows before March 2025 (pick_compact in scripts/news_followup.py).
             "compact": ("r_k8_acquisition_63", "r_k8_agreement_21", "r_k8_agreement_63",
                         "r_k8_exec_change_63", "r_news_all_n_126", "r_k8_auditor_change_63",
                         "r_news_all_sent_126", "r_news_all_days_since")}


def load_panel(extra=(), news=None, more=None) -> pd.DataFrame:
    """Only the columns the study uses: ids, ranked inputs, labels, label end dates.

    news: a NEWS_SETS key to add those ranked news and filing inputs.
    more: a MORE_SETS key to add earnings-surprise and market-condition inputs.
    """
    names = pq.read_schema(PANEL).names
    keep = ["ticker", "date", "is_month_end"]
    keep += [c for c in names if c.startswith(("r_", "y_", "end_"))] + list(extra)
    panel = pd.read_parquet(PANEL, columns=[c for c in keep if c in names])
    if EXTRA_LABELS:  # Labels for horizons the panel doesn't have (y_, fwd_ret_, end_ columns).
        lab = pd.read_parquet(EXTRA_LABELS)
        lab = lab[["ticker", "date"] + [c for c in lab.columns if c not in panel.columns]]
        panel = panel.merge(lab, on=["ticker", "date"], how="left")
    if news:
        cols = [c for c in pq.read_schema(NEWS).names if c.startswith(NEWS_SETS[news])]
        f = pd.read_parquet(NEWS, columns=["ticker", "date"] + cols)
        panel = panel.merge(f, on=["ticker", "date"], how="left")
    for path in {MORE_FILES[p] for p in MORE_SETS[more]} if more else ():
        cols = [c for c in pq.read_schema(path).names if c.startswith(MORE_SETS[more])]
        f = pd.read_parquet(path, columns=["ticker", "date"] + cols)
        panel = panel.merge(f, on=["ticker", "date"], how="left")
    return panel


def features(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns if c.startswith("r_")]


def rows_for(panel: pd.DataFrame, h: str, daily: bool) -> pd.DataFrame:
    df = panel if daily else panel[panel.is_month_end]
    return df[df[f"y_{h}"].notna()].reset_index(drop=True)


def pool_and_final(df: pd.DataFrame, h: str, final_start, final_end=None):
    """Pool: labels that end before final_start. Final: rows in [final_start, final_end)."""
    pool = df[(df.date < final_start) & (df[f"end_{h}"] < final_start)]
    final = df[df.date >= final_start]
    if final_end is not None:
        final = final[final.date < final_end]
    return pool.reset_index(drop=True), final.reset_index(drop=True)


# The part of each day's return that these ranks explain is "style".
STYLES = [
    "r_vol_63d",
    "r_beta_252d",
    "r_log_mcap",
    "r_earnings_yield",
    "r_book_to_price",
    "r_mom_12_1",
    "r_roa",
]


def rank_style_residual(df: pd.DataFrame, y: str) -> np.ndarray:
    """Each day: y's normal scores (from its ranks) minus their fit on the style ranks."""
    from scipy.stats import norm

    r = df.groupby("date")[y].rank(pct=True)
    z = df[[y]].assign(z=norm.ppf(r * 0.998 + 0.001)).z
    return style_residual(df.assign(_z=z), "_z")


def style_residual(df: pd.DataFrame, y: str) -> np.ndarray:
    """Each day: y minus its least-squares fit on the style ranks (missing ranks as 0.5)."""
    out = np.full(len(df), np.nan)
    ok = df[y].notna().to_numpy()
    pos = np.flatnonzero(ok)
    for _, idx in df[ok].groupby("date").indices.items():
        idx = pos[idx]
        X = df[STYLES].iloc[idx].fillna(0.5).to_numpy()
        X = np.column_stack([np.ones(len(X)), X])
        v = df[y].iloc[idx].to_numpy()
        beta, *_ = np.linalg.lstsq(X, v, rcond=None)
        out[idx] = v - X @ beta
    return out


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    """Raw calendar inputs r_cal_*, one row per trading date (run_study --calendar).

    Values are not ranked per day because they are the same for every stock on a date.
    """
    d = pd.Series(np.sort(pd.Series(dates).unique()))
    out = pd.DataFrame({"date": d})
    dow = d.dt.dayofweek.to_numpy()
    for k in range(5):
        out[f"r_cal_dow_{k}"] = (dow == k).astype("float32")
    last = d.iloc[-1]
    for name, per in (("month", d.dt.to_period("M")), ("quarter", d.dt.to_period("Q"))):
        num = d.groupby(per).cumcount().to_numpy() + 1
        total = per.map(per.value_counts()).to_numpy().astype(float)
        cur = per == last.to_period(per.iloc[-1].freqstr)
        if cur.any():  # The data ends inside this period: add its remaining weekdays.
            end = per.iloc[-1].end_time.normalize()
            rest = np.busday_count((last + pd.Timedelta(days=1)).date(), (end + pd.Timedelta(days=1)).date())
            total[cur.to_numpy()] += rest
        out[f"r_cal_{name}_pos"] = (num / total).astype("float32")
    m = d.dt.month.to_numpy() - 1
    out["r_cal_month_sin"] = np.sin(2 * np.pi * m / 12).astype("float32")
    out["r_cal_month_cos"] = np.cos(2 * np.pi * m / 12).astype("float32")
    return out
