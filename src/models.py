"""Forecasting models, all with the same interface.

Each model is a function `model(train, horizon, **params)` that takes a monthly
pd.Series and returns a DataFrame indexed by the next `horizon` months, with a
`pred` column and, where the model provides them, 80% interval bounds in
`lower` and `upper`.
"""
import itertools
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

SEASON = 12
INTERVAL = 0.8  # coverage of the prediction intervals


def _future_index(train, horizon):
    return pd.date_range(train.index[-1] + pd.offsets.MonthBegin(), periods=horizon, freq="MS")


# Baselines

def naive(train, horizon):
    """Repeat the last observed value."""
    return pd.DataFrame({"pred": train.iloc[-1]}, index=_future_index(train, horizon))


def seasonal_naive(train, horizon):
    """Repeat the value from the same month one year earlier."""
    last_year = train.iloc[-SEASON:].to_numpy()
    return pd.DataFrame({"pred": np.resize(last_year, horizon)}, index=_future_index(train, horizon))


# Classical statistical models

def holt_winters(train, horizon, trend=None, damped=False, seasonal="add"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            train, trend=trend, damped_trend=damped, seasonal=seasonal,
            seasonal_periods=SEASON, initialization_method="estimated",
        ).fit()
    return pd.DataFrame({"pred": fit.forecast(horizon).to_numpy()}, index=_future_index(train, horizon))


def holt_winters_grid():
    grid = []
    for trend, damped in [(None, False), ("add", False), ("add", True)]:
        for seasonal in ["add", "mul"]:
            grid.append({"trend": trend, "damped": damped, "seasonal": seasonal})
    return grid


def fit_sarima(train, order, seasonal_order, trend):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(train, order=order, seasonal_order=seasonal_order, trend=trend).fit(disp=False)


def sarima(train, horizon, order=(1, 0, 0), seasonal_order=(0, 1, 1, SEASON), trend="n"):
    forecast = fit_sarima(train, order, seasonal_order, trend).get_forecast(horizon)
    bounds = forecast.conf_int(alpha=1 - INTERVAL).to_numpy()
    return pd.DataFrame(
        {"pred": forecast.predicted_mean.to_numpy(), "lower": bounds[:, 0], "upper": bounds[:, 1]},
        index=_future_index(train, horizon),
    )


def sarima_grid():
    """Every SARIMA(p,d,q)(P,D,Q)12 with p, q <= 2 and P, Q, d, D <= 1.

    A constant is always included when the series is not differenced, and is
    tried both ways after one difference (where it acts as a drift term).
    """
    grid = []
    for p, d, q, P, D, Q in itertools.product(range(3), range(2), range(3), range(2), range(2), range(2)):
        trends = {0: ["c"], 1: ["n", "c"], 2: ["n"]}[d + D]
        for trend in trends:
            grid.append({"order": (p, d, q), "seasonal_order": (P, D, Q, SEASON), "trend": trend})
    return grid


# Gradient-boosted trees

def _features(y, h):
    """Features for forecasting h months ahead, using only values at least h months old.

    The target is the change from the same month last year, so the trees never
    have to extrapolate the level of a trending series.
    """
    change = y - y.shift(SEASON)
    X = pd.DataFrame({
        "month": y.index.month,
        "change_lag_h": change.shift(h),
        "change_lag_h1": change.shift(h + 1),
        "change_lag_h2": change.shift(h + 2),
        "change_lag_12": change.shift(SEASON),
        "change_mean_12": change.shift(h).rolling(SEASON).mean(),
    }, index=y.index)
    return X, change


def lightgbm_direct(train, horizon, num_leaves=8, n_estimators=200, learning_rate=0.05):
    """One LightGBM model per forecast step ("direct" multi-step forecasting)."""
    future = _future_index(train, horizon)
    y = pd.concat([train, pd.Series(np.nan, index=future)])
    preds = []
    for h in range(1, horizon + 1):
        X, change = _features(y, h)
        rows = X.index.isin(train.index) & change.notna()
        model = lgb.LGBMRegressor(
            num_leaves=num_leaves, n_estimators=n_estimators, learning_rate=learning_rate,
            min_child_samples=10, random_state=0, n_jobs=1, verbose=-1,
        ).fit(X[rows], change[rows])
        target = future[h - 1]
        change_hat = model.predict(X.loc[[target]])[0]
        preds.append(y[target - pd.DateOffset(months=SEASON)] + change_hat)
    return pd.DataFrame({"pred": preds}, index=future)


def lightgbm_grid():
    return [
        {"num_leaves": leaves, "n_estimators": trees, "learning_rate": 0.05}
        for leaves in [4, 8, 16] for trees in [100, 300]
    ]


# Pretrained foundation model

_pipelines = {}


def chronos(train, horizon, model_id="amazon/chronos-bolt-base"):
    """Zero-shot forecast from a pretrained Chronos-Bolt model: no training on this data."""
    import torch
    from chronos import BaseChronosPipeline

    if model_id not in _pipelines:
        _pipelines[model_id] = BaseChronosPipeline.from_pretrained(model_id, device_map="cpu", torch_dtype=torch.float32)
    lower_q, upper_q = round((1 - INTERVAL) / 2, 2), round((1 + INTERVAL) / 2, 2)
    quantiles, _ = _pipelines[model_id].predict_quantiles(
        torch.tensor(train.to_numpy(), dtype=torch.float32),
        prediction_length=horizon,
        quantile_levels=[lower_q, 0.5, upper_q],
    )
    q = quantiles[0].numpy()
    return pd.DataFrame({"pred": q[:, 1], "lower": q[:, 0], "upper": q[:, 2]}, index=_future_index(train, horizon))
