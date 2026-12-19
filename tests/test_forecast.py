"""ARIMA vs random-walk forecast comparison."""
import numpy as np
import pandas as pd

from src.forecast import arima_vs_random_walk


def test_arima_vs_rw_returns_expected_shape():
    rng = np.random.default_rng(11)
    logp = pd.Series(np.cumsum(rng.normal(0, 0.01, 120)) + 4.0)
    out = arima_vs_random_walk(logp, train_frac=0.8, refit_every=20)
    assert out["model"] == "ARIMA(1,1,1)"
    assert out["n_test"] == 24
    assert out["rw_rmse"] > 0 and out["arima_rmse"] > 0
    assert out["rw_mae"] > 0 and out["arima_mae"] > 0
    assert isinstance(out["arima_beats_rw_rmse"], bool)


def test_arima_forecasts_are_finite_on_a_short_series():
    rng = np.random.default_rng(12)
    logp = pd.Series(np.cumsum(rng.normal(0, 0.01, 80)) + 4.0)
    out = arima_vs_random_walk(logp, train_frac=0.75, refit_every=999)
    assert np.isfinite(out["arima_rmse"])
    assert out["n_test"] == 20
