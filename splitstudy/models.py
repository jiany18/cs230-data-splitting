"""The two baselines: logistic regression and LightGBM (ridge and L2 LightGBM for returns)."""

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.svm import LinearSVR

from splitstudy import task

LINEAR_C = 1.0  # Inverse L2 strength of the absolute-error linear model.

LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=31,
    min_data_in_leaf=1000,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    verbose=-1,
    num_threads=32,
)
LGB_ROUNDS = 300
LGB_SEEDS = 1  # >1: average that many seeds (run_study --lgbm-seeds).


def fit_predict(model, train, test, features, y, params=None):
    """params overrides the defaults above (C for logistic regression)."""
    params = params or {}
    n = params.get("n_seeds", LGB_SEEDS) if model == "lgbm" else 1
    if n > 1:  # Seed averaging: row and input sampling moves one run's IC by about 0.01.
        one = {k: v for k, v in params.items() if k != "n_seeds"}
        return np.mean(
            [
                fit_predict(model, train, test, features, y, {**one, "n_seeds": 1, "seed": k})
                for k in range(n)
            ],
            axis=0,
        )
    params = {k: v for k, v in params.items() if k != "n_seeds"}
    if task.MULTICLASS and model == "logreg":  # Multinomial logistic regression.
        m = LogisticRegression(max_iter=1000)
        m.fit(train[features].fillna(0.5), task.target(train, y))
        probs = np.zeros((len(test), task.n_out()))
        probs[:, m.classes_] = m.predict_proba(test[features].fillna(0.5))
        return task.from_probs(probs)
    if task.MULTICLASS and model == "lgbm":
        p = {**LGB_PARAMS, **params, "objective": "multiclass", "num_class": task.n_out()}
        rounds = p.pop("num_boost_round", LGB_ROUNDS)
        data = lgb.Dataset(train[features], task.target(train, y))
        m = lgb.train(p, data, num_boost_round=rounds)
        return task.from_probs(m.predict(test[features]))
    if model == "logreg" and not task.CLASSIFY:  # Ridge (or Huber) regression.
        t, mu, sd = task.scale(task.target(train, y))
        if task.LOSS == "huber":  # epsilon 1.35 SDs is sklearn's default.
            m = HuberRegressor(alpha=params.get("alpha", 1e-4), max_iter=500)
        elif task.LOSS == "l1":  # Absolute error with an L2 penalty.
            m = LinearSVR(epsilon=0.0, C=params.get("C", LINEAR_C), max_iter=5000)
        else:
            m = Ridge(alpha=params.get("alpha", 1.0))
        w = None
        if params.get("recency_halflife"):  # As for LightGBM: weight halves every N years back.
            age = (train.date.max() - train.date).dt.days.to_numpy() / 365.25
            w = 0.5 ** (age / params["recency_halflife"])
        m.fit(train[features].fillna(0.5), t, sample_weight=w)
        return m.predict(test[features].fillna(0.5)) * sd + mu
    if model == "logreg":
        m = LogisticRegression(C=params.get("C", 1.0), max_iter=1000)
        w = None
        if params.get("recency_halflife"):  # As for LightGBM: weight halves every N years back.
            age = (train.date.max() - train.date).dt.days.to_numpy() / 365.25
            w = 0.5 ** (age / params["recency_halflife"])
        m.fit(train[features].fillna(0.5), train[y].astype(int), sample_weight=w)
        return m.predict_proba(test[features].fillna(0.5))[:, 1]
    if model == "lgbm":
        p = {**LGB_PARAMS, **params}
        if not task.CLASSIFY:
            t, mu, sd = task.scale(task.target(train, y))
            p["objective"] = {"huber": "huber", "l1": "l1"}.get(task.LOSS, "regression")
            p["alpha"] = task.HUBER_DELTA  # Huber delta, in training SDs.
            w = None
            if p.pop("weight_per_month", False):  # Daily rows: each stock-month counts once.
                key = train.ticker.astype(str) + train.date.dt.strftime("%Y%m")
                w = 1.0 / key.map(key.value_counts()).to_numpy()
            halflife = p.pop("recency_halflife", None)
            if halflife:  # A row's weight halves for every `halflife` years before the newest row.
                age = (train.date.max() - train.date).dt.days.to_numpy() / 365.25
                w = (1.0 if w is None else w) * 0.5 ** (age / halflife)
            data = lgb.Dataset(train[features], t, weight=w)
            rounds = p.pop("num_boost_round", LGB_ROUNDS)
            m = lgb.train(p, data, num_boost_round=rounds)
            return m.predict(test[features]) * sd + mu
        rounds = p.pop("num_boost_round", LGB_ROUNDS)
        data = lgb.Dataset(train[features], train[y].astype(int))
        m = lgb.train(p, data, num_boost_round=rounds)
        return m.predict(test[features])
    raise ValueError(model)
