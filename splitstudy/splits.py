"""The split methods.

Each returns (train, dev, test) boolean masks over the pool, or yields one
triple per fold for methods that retrain over time.
"""

import numpy as np
import pandas as pd


def _shuffle_groups(groups: pd.Series, seed: int):
    """Assigns whole groups to train / dev / test, 70 / 15 / 15 by count."""
    keys = (
        pd.Index(groups.unique()).sort_values().to_numpy()
    )  # fixed order, then shuffle
    keys = np.random.default_rng(seed).permutation(
        keys
    )  # a copy: pandas arrays can be read-only
    a, b = int(0.70 * len(keys)), int(0.85 * len(keys))
    part = pd.Series(np.repeat([0, 1, 2], [a, b - a, len(keys) - b]), index=keys)
    p = groups.map(part).to_numpy()
    return p == 0, p == 1, p == 2


def random_rows(pool, h, final_start, seed=0):
    return _shuffle_groups(pd.Series(pool.index), seed)


def random_months(pool, h, final_start, seed=0):
    return _shuffle_groups(pool.date.dt.to_period("M"), seed)


def by_stock(pool, h, final_start, seed=0):
    return _shuffle_groups(pool.ticker, seed)


def by_year(pool, h, final_start, seed=0):
    return _shuffle_groups(pool.date.dt.year, seed)


def _window(pool, h, start, dev_start, test_start, test_end, gap):
    train = (pool.date >= start) & (pool.date < dev_start)
    dev = (pool.date >= dev_start) & (pool.date < test_start)
    test = (pool.date >= test_start) & (pool.date < test_end)
    if gap:  # A row counts for a later period only if its label ended first.
        train &= pool[f"end_{h}"] < dev_start
        dev &= pool[f"end_{h}"] < test_start
    return train, dev, test


def cutoff(
    pool, h, final_start, dev_start="2022-01-01", test_start="2023-01-01", gap=False
):
    return _window(
        pool,
        h,
        pool.date.min(),
        pd.Timestamp(dev_start),
        pd.Timestamp(test_start),
        final_start,
        gap,
    )


def yearly_cutoffs(pool, h, final_start, first_test="2018-03-01", gap=False):
    starts = pd.date_range(first_test, final_start, freq="12MS", inclusive="left")
    for t0, t1 in zip(starts, list(starts[1:]) + [final_start]):
        masks = _window(
            pool, h, pool.date.min(), t0 - pd.DateOffset(years=1), t0, t1, gap
        )
        if all(m.any() for m in masks):
            yield masks


def rolling(
    pool, h, final_start, years=3, first_test="2017-01-01", freq="QS", gap=False
):
    starts = pd.date_range(first_test, final_start, freq=freq, inclusive="left")
    for t0, t1 in zip(starts, list(starts[1:]) + [final_start]):
        masks = _window(
            pool,
            h,
            t0 - pd.DateOffset(years=years),
            t0 - pd.DateOffset(years=1),
            t0,
            t1,
            gap,
        )
        if all(m.any() for m in masks):  # Long horizons run out of pool rows early.
            yield masks


def purged_kfold(pool, h, final_start, k=5):
    end = pool[f"end_{h}"]
    blocks = np.array_split(np.sort(pool.date.unique()), k)
    for b, block in enumerate(blocks):
        t0, t1 = block[0], block[-1]
        test = (pool.date >= t0) & (pool.date <= t1)
        keep = ~test
        keep &= ~(
            (pool.date < t0) & (end >= t0)
        )  # Purge: label runs into the test block.
        keep &= ~((pool.date > t1) & (pool.date <= end[test].max()))  # Embargo.
        dev_block = blocks[b - 1] if b > 0 else blocks[1]
        dev = keep & pool.date.isin(dev_block)
        yield keep & ~dev, dev, test


METHODS = {
    "random_rows": (random_rows, {}),
    "random_months": (random_months, {}),
    "by_stock": (by_stock, {}),
    "by_year": (by_year, {}),
    "cutoff_no_gap": (cutoff, {"gap": False}),
    "cutoff_gap": (cutoff, {"gap": True}),
    "yearly_cutoffs": (yearly_cutoffs, {}),
    "rolling_no_gap": (rolling, {"gap": False}),
    "rolling_gap": (rolling, {"gap": True}),
    "purged_kfold": (purged_kfold, {}),
}


# Each method's test and dev are about 6 months of data.
TEST_MONTHS = 6
DEV_MONTHS = 6


def _share(pool, months):
    """The fraction of the pool's months that `months` months make up."""
    return months / pool.date.dt.to_period("M").nunique()


def _shuffle_share(groups: pd.Series, test, dev, seed: int):
    """Whole groups to train / dev / test, with dev and test shares of the groups."""
    keys = np.random.default_rng(seed).permutation(
        pd.Index(groups.unique()).sort_values().to_numpy()
    )
    n_test, n_dev = max(1, round(test * len(keys))), max(1, round(dev * len(keys)))
    part = pd.Series(0, index=keys)
    part.iloc[:n_test], part.iloc[n_test : n_test + n_dev] = 2, 1
    p = groups.map(part).to_numpy()
    return p == 0, p == 1, p == 2


def random_rows_v2(pool, h, final_start, seed=0):
    test, dev = _share(pool, TEST_MONTHS), _share(pool, DEV_MONTHS)
    return _shuffle_share(pd.Series(pool.index), test, dev, seed)


def random_months_v2(pool, h, final_start, seed=0):
    test, dev = _share(pool, TEST_MONTHS), _share(pool, DEV_MONTHS)
    return _shuffle_share(pool.date.dt.to_period("M"), test, dev, seed)


def by_stock_v2(pool, h, final_start, seed=0):
    """Held-out stocks get the same row share as 6 months and still span every year."""
    test, dev = _share(pool, TEST_MONTHS), _share(pool, DEV_MONTHS)
    return _shuffle_share(pool.ticker, test, dev, seed)


def by_half_year(pool, h, final_start, seed=0):
    """One random half-year as test and one as dev."""
    half = pool.date.dt.year * 2 + (pool.date.dt.month > 6)
    n = half.nunique()
    return _shuffle_share(half, 1 / n, 1 / n, seed)


def _last_months(pool, months):
    """Start of the pool's last `months` months of dates."""
    return pool.date.max() - pd.DateOffset(months=months) + pd.DateOffset(days=1)


def _dev_months(h, gap):
    """6 months of dev, plus the label length when the gap would drop its last rows."""
    return DEV_MONTHS + (-(-int(h.rstrip("d")) // 21) if gap else 0)


def cutoff_v2(pool, h, final_start, gap=False):
    """Train, then 6 usable months of dev, then the pool's last 6 months as test."""
    test_start = _last_months(pool, TEST_MONTHS)
    dev_start = test_start - pd.DateOffset(months=_dev_months(h, gap))
    return _window(pool, h, pool.date.min(), dev_start, test_start, final_start, gap)


def _test_blocks(pool, n=2, months=TEST_MONTHS):
    """The pool's last `months` months as n consecutive test blocks: [(start, end)]."""
    start, step = _last_months(pool, months), months // n
    edges = [start + pd.DateOffset(months=step * k) for k in range(n + 1)]
    return list(zip(edges[:-1], edges[1:]))


def expanding_v2(pool, h, final_start, gap=False):
    """Two quarterly folds: all earlier history, 6 months of dev, one quarter of test."""
    for t0, t1 in _test_blocks(pool):
        dev_start = t0 - pd.DateOffset(months=_dev_months(h, gap))
        masks = _window(pool, h, pool.date.min(), dev_start, t0, t1, gap)
        if all(m.any() for m in masks):
            yield masks


def rolling_v2(pool, h, final_start, years=3, gap=False):
    """Two quarterly folds, each training on the 3 years before its dev period."""
    for t0, t1 in _test_blocks(pool):
        dev_start = t0 - pd.DateOffset(months=_dev_months(h, gap))
        start = dev_start - pd.DateOffset(years=years)
        masks = _window(pool, h, start, dev_start, t0, t1, gap)
        if all(m.any() for m in masks):
            yield masks


def purged_kfold_quarters(quarters, k=2, seed=0, recent_years=None, every=False):
    """Indices into the pool's sorted quarters that purged k-fold tests on.

    Default: k random quarters. recent_years: draw from the last 4 * recent_years quarters only.
    every: all quarters, one fold each (a fold depends only on its own test quarter).
    """
    n = len(quarters)
    if every:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    if recent_years is None:
        return rng.choice(n, k, replace=False)
    cands = np.arange(max(0, n - 4 * recent_years), n)
    return rng.choice(cands, min(k, len(cands)), replace=False)


def _purged_fold(pool, h, q, quarter):
    """One purged k-fold fold: test on `quarter`, train on the rest, purged and embargoed."""
    end = pool[f"end_{h}"]
    test = (q == quarter).to_numpy()
    t0, t1 = pool.date[test].min(), pool.date[test].max()
    keep = ~test
    keep &= ~((pool.date < t0) & (end >= t0)).to_numpy()  # Purge.
    keep &= ~((pool.date > t1) & (pool.date <= end[test].max())).to_numpy()  # Embargo.
    # Dev: the 6 months before the test block, or after it near the pool's start.
    d0 = t0 - pd.DateOffset(months=DEV_MONTHS)
    if d0 >= pool.date.min():
        dev = (pool.date >= d0) & (pool.date < t0)
    else:
        dev = (pool.date > t1) & (pool.date <= t1 + pd.DateOffset(months=DEV_MONTHS))
    dev = keep & dev.to_numpy()
    if not dev.any():  # Long labels purge the dev window.
        p0 = pool.date[~keep & (pool.date < t0).to_numpy()].min()  # Fall back to 6 months before the purge, else after the embargo.
        if pd.notna(p0):
            dev = keep & ((pool.date >= p0 - pd.DateOffset(months=DEV_MONTHS)) & (pool.date < p0)).to_numpy()
        if not dev.any():
            e0 = end[test].max()
            dev = keep & ((pool.date > e0) & (pool.date <= e0 + pd.DateOffset(months=DEV_MONTHS))).to_numpy()
    return keep & ~dev, dev, test


def purged_kfold_v2(pool, h, final_start, k=2, seed=0, recent_years=None, every=False):
    """k random 3-month test blocks, with training purged and embargoed around each.
    recent_years and every: see purged_kfold_quarters."""
    q = pool.date.dt.to_period("Q")
    quarters = np.sort(q.unique())
    for t in purged_kfold_quarters(quarters, k, seed, recent_years, every):
        yield _purged_fold(pool, h, q, quarters[t])


METHODS_V2 = {
    "random_rows": (random_rows_v2, {}),
    "random_months": (random_months_v2, {}),
    "by_stock": (by_stock_v2, {}),
    "by_half_year": (by_half_year, {}),
    "cutoff_no_gap": (cutoff_v2, {"gap": False}),
    "cutoff_gap": (cutoff_v2, {"gap": True}),
    "expanding": (expanding_v2, {}),
    "rolling_no_gap": (rolling_v2, {"gap": False}),
    "rolling_gap": (rolling_v2, {"gap": True}),
    "purged_kfold": (purged_kfold_v2, {}),
}


def multi_period_v2(pool, h, final_start, months=24, n=4, gap=True):
    """Cutoff with a gap at n origins: the pool's last `months` months as n test blocks (four
    half-years by default), each trained on all earlier data after 6 usable months of dev.
    The estimate averages several recent periods instead of only the last one."""
    for t0, t1 in _test_blocks(pool, n, months):
        dev_start = t0 - pd.DateOffset(months=_dev_months(h, gap))
        masks = _window(pool, h, pool.date.min(), dev_start, t0, t1, gap)
        if all(m.any() for m in masks):
            yield masks


# Extra methods, run only when named with --methods.
METHODS_EXTRA = {
    "multi_period_gap": (multi_period_v2, {}),
    # Multi-period variants with other origin counts and block lengths.
    "multi_period_12m_2": (multi_period_v2, {"months": 12, "n": 2}),
    "multi_period_36m_6": (multi_period_v2, {"months": 36, "n": 6}),
    "multi_period_48m_8": (multi_period_v2, {"months": 48, "n": 8}),
    "multi_period_24m_2": (multi_period_v2, {"months": 24, "n": 2}),
    "multi_period_24m_8": (multi_period_v2, {"months": 24, "n": 8}),
    # Purged k-fold variants: 8 random quarters, 4 random quarters from the last 4 years,
    # and every quarter as its own fold.
    "purged_kfold_k8": (purged_kfold_v2, {"k": 8}),
    "purged_kfold_recent": (purged_kfold_v2, {"k": 4, "recent_years": 4}),
    "purged_kfold_every": (purged_kfold_v2, {"every": True}),
}
