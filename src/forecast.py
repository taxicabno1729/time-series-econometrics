"""ARIMA(1,1,1) one-step forecasts vs a random-walk benchmark on a holdout."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def arima_vs_random_walk(
    log_price: pd.Series,
    train_frac: float = 0.8,
    refit_every: int = 10,
) -> dict:
    """Rolling one-step-ahead forecasts over the last 20% of the sample.

    The ARIMA is refitted every `refit_every` steps; the random walk predicts
    yesterday's price. Errors are on log price, so RMSE is in log units.
    """
    s = log_price.dropna().reset_index(drop=True)
    split = int(len(s) * train_frac)
    history: list[float] = [float(x) for x in s.iloc[:split]]
    test = [float(x) for x in s.iloc[split:]]

    preds: list[float] = []
    rw: list[float] = []
    fit = None
    for i, actual in enumerate(test):
        if fit is None or i % refit_every == 0:
            fit = ARIMA(history, order=(1, 1, 1)).fit()
        fc = np.asarray(fit.forecast(1)).ravel()
        preds.append(float(fc[0]))
        rw.append(history[-1])
        history.append(actual)

    actual_a = np.asarray(test)
    pred_a = np.asarray(preds)
    rw_a = np.asarray(rw)

    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))  # noqa: E731
    mae = lambda e: float(np.mean(np.abs(e)))  # noqa: E731
    return {
        "model": "ARIMA(1,1,1)",
        "n_test": int(len(test)),
        "refit_every": refit_every,
        "rw_rmse": round(rmse(actual_a - rw_a), 5),
        "arima_rmse": round(rmse(actual_a - pred_a), 5),
        "rw_mae": round(mae(actual_a - rw_a), 5),
        "arima_mae": round(mae(actual_a - pred_a), 5),
        "arima_beats_rw_rmse": bool(rmse(actual_a - pred_a) < rmse(actual_a - rw_a)),
    }
