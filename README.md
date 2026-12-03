# Comparing Data-Splitting Methods for Stock Return Prediction

CS230 (Fall 2026) final project. Each trading day, models predict the next
63-trading-day return of the 2,000 largest US stocks and are scored by the IC:
the Spearman rank correlation between predicted and real returns within a day,
averaged over days. The question is which train/dev/test split method's test
score best predicts real future performance. For each of 11 split methods, the
study compares the IC a model scores on that method's own test set with the IC
of the deployed model (retrained on all earlier data; the networks hold out its
last year for early stopping) over the following year, for nine test years from
March 2018 to 2026, with linear regression, an MLP,
an LSTM, a CNN and a Transformer.

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The Sharadar API key is read from `$SHARADAR_API_KEY`, or from
`~/.config/sharadar/api_key` if the variable is unset. To replace the saved key
without it appearing on screen or in shell history, run this and paste the key:

```
(umask 077; read -rs k && printf '%s' "$k" > ~/.config/sharadar/api_key)
```

## Data

The Sharadar data is licensed for personal use, so this repository holds none of
it, nor any series computed only from it: download your own copy with a key. The
results here are model scores (ICs and errors), not market data.

```
.venv/bin/python scripts/download_sharadar.py              # all tables, full history
.venv/bin/python scripts/download_sharadar.py --force      # refresh the snapshot
.venv/bin/python scripts/download_sharadar.py --tables sp500 tickers
```

This saves each Sharadar table as `data/raw/<table>.zip`, converts it to
`data/parquet/<table>.parquet`, and records the snapshot date and row counts in
`data/manifest.json`.

| Table          | Used for                                                       |
| -------------- | -------------------------------------------------------------- |
| `stocks`       | Daily prices, including delisted stocks                        |
| `fundamentals` | Financial statements; use the `AR*` dimensions and the `date` (filing date) column so each row only uses data public at the time |
| `daily`        | Daily market cap, for choosing the top 2,000 stocks            |
| `funds`        | SPY, the S&P 500 benchmark                                     |
| `tickers`      | Company metadata and industries                                |
| `actions`      | Delistings, ticker changes, splits                             |
| `sp500`        | S&P 500 membership history                                     |
| `descriptions` | Field dictionary for every table                               |

`data/` is excluded from git. Sharadar's personal license forbids sharing the
data, and it must be deleted within 30 days after the subscription ends.

## Dataset

```
.venv/bin/python scripts/build_dataset.py
```

Writes `data/processed/panel.parquet`, one row per (stock, trading day) from
2014-01-02 on, and `data/processed/summary.json`. It takes about two minutes.

- **Stocks:** each trading day's 2,000 largest domestic common stocks by that
  day's market cap. ADRs, Canadian listings and secondary share classes are
  excluded.
- **Labels:** `y_1d`, `y_63d`, `y_126d` are 1 if the stock's total return beats
  SPY's over the next 1, 63 or 126 trading days. A stock delisted inside the
  window is held as cash from its last price. Labels whose window runs past the
  end of the data are blank. `end_*` is the date each window ends, for dropping
  training labels that overlap a test period; `fwd_ret_*` is the raw return.
- **Inputs:** past returns, volatility, dollar volume, distance from the 52-week
  high and beta (from the price table); market cap and valuation yields (from
  `daily`); profitability, leverage and growth from the latest as-reported
  filing made strictly before the row's date (a filing dated that day may come
  after the close). Each input `x` also has `r_x`, its rank among that day's
  2,000 stocks (0 to 1).
- **Monthly examples:** `is_month_end` marks each month's last trading day.
- **Checks:** the build stops if any filing date is not before its row's date,
  or if randomly sampled rows don't match a recomputation from the raw prices.

## Looking at the data

`scripts/sql.py` runs SQL over every table. Each Parquet file is a view named
after it: `stocks`, `fundamentals`, `daily`, `funds`, `tickers`, `actions`,
`sp500`, `descriptions`, and `panel`.

```
.venv/bin/python scripts/sql.py                    # prompt; end each query with ;
.venv/bin/python scripts/sql.py "DESCRIBE panel"   # one query
```

`notebooks/explore_data.ipynb` shows each raw table and the panel. Open it in
VS Code with the `.venv` interpreter, or run `.venv/bin/jupyter lab` and open
the URL it prints. Notebook outputs contain Sharadar data, so a git filter
(`nbstripout`) strips them on every commit; after a fresh clone, run
`.venv/bin/nbstripout --install` once to turn it on.

## Running the study

`splitstudy/` holds the split methods (`splits.py`), the models (`models.py`
for linear regression, `mlp.py`, and `transformer.py` for the LSTM, CNN and
Transformer), the metrics (`metrics.py`) and the runner (`run_study.py`; see
`--help`). Each run appends one JSON line per split method and model.

```
# One yearly test (the study ran --window 2018 through 2026), every split method.
# Linear regression; for the MLP use --models mlp --mlp-seeds 5; add --news k8 for 8-K inputs.
.venv/bin/python -m splitstudy.run_study --window 2018 --horizons 63d --target return \
  --loss l1 --split-set v2 --models logreg --out results/runs_nine
# Sequence models (build the peer table first: .venv/bin/python -m splitstudy.peers)
.venv/bin/python -m splitstudy.run_study --window 2018 --horizons 63d --target return \
  --loss l1 --split-set v2 --news k8 --models transformer --peer-avg --tf-seeds 3 \
  --out results/runs_nine_seq
# Tables and figures
.venv/bin/python scripts/nine_analysis.py --out results/nine
.venv/bin/python scripts/seq_nine_tables.py
.venv/bin/python scripts/fig_nine_years.py
```

Results: `results/runs_nine/` and `results/runs_nine_seq/` (run records),
`results/nine/` (tables) and `results/figures/` (figures).
