"""Rolling-origin backtests and error metrics.

Every model is scored the same way: from a forecast origin it sees only the data
before that month, forecasts the next HORIZON months, and the origin then moves
forward by HORIZON months. Scores are averaged over all the forecast windows.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HORIZON = 12
SEASON = 12


def window_starts(index, first, n_windows, horizon=HORIZON):
    """First forecast month of each of `n_windows` back-to-back windows starting at `first`."""
    i = index.get_loc(pd.Timestamp(first))
    return [index[i + k * horizon] for k in range(n_windows)]


def backtest(series, model, starts, horizon=HORIZON, **params):
    """Forecast each window with `model(train, horizon, **params)` and collect the results.

    Returns one row per forecast month with the actual value, the forecast,
    the interval bounds if the model gives them, and the MASE scale of that window.
    """
    rows = []
    for start in starts:
        train = series[series.index < start]
        actual = series[start:].iloc[:horizon]
        forecast = model(train, horizon, **params)
        # MASE scale: in-sample error of a seasonal naive forecast on this window's training data
        scale = np.mean(np.abs(train.to_numpy()[SEASON:] - train.to_numpy()[:-SEASON]))
        rows.append(pd.DataFrame({
            "origin": start,
            "actual": actual,
            "pred": forecast["pred"].to_numpy(),
            "lower": forecast["lower"].to_numpy() if "lower" in forecast else np.nan,
            "upper": forecast["upper"].to_numpy() if "upper" in forecast else np.nan,
            "scale": scale,
        }, index=actual.index))
    return pd.concat(rows)


def score(results):
    """Error metrics for a backtest, plus interval coverage and width when there are intervals."""
    err = results["actual"] - results["pred"]
    scores = {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "MAPE": 100 * np.mean(np.abs(err / results["actual"])),
        "MASE": np.mean(np.abs(err) / results["scale"]),
    }
    if results["lower"].notna().all():
        inside = results["actual"].between(results["lower"], results["upper"])
        scores["Coverage"] = 100 * inside.mean()
        scores["Width"] = np.mean(results["upper"] - results["lower"])
    return pd.Series(scores)


def _try_config(series, model, starts, params):
    try:
        return {**params, **score(backtest(series, model, starts, **params))}
    except Exception:  # some SARIMA orders fail to fit; skip them
        return {**params, "RMSE": np.nan}


def tune(series, model, grid, starts, n_jobs=-1):
    """Backtest every parameter set in `grid` and return them sorted by RMSE (best first)."""
    results = Parallel(n_jobs=n_jobs)(
        delayed(_try_config)(series, model, starts, params) for params in grid
    )
    return pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
