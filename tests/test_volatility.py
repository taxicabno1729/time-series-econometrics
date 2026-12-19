"""GARCH fit and forecast evaluation on synthetic returns."""
import numpy as np
import pandas as pd

from src.volatility import fit_garch, garch_vs_baseline


def _garch_returns(n: int = 600, seed: int = 5) -> pd.Series:
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 0.05, 0.1, 0.85
    r = np.zeros(n)
    s2 = np.ones(n)
    for t in range(1, n):
        s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * rng.normal()
    return pd.Series(r * 100.0)  # percent


def test_fit_garch_recovers_persistence_bounds():
    out = fit_garch(_garch_returns())
    assert 0.5 < out["persistence"] < 1.0
    assert out["forecast_1d_vol_pct"] > 0
    assert out["half_life_days"] > 0


def test_garch_vs_baseline_shapes():
    out = garch_vs_baseline(_garch_returns(), train_frac=0.8)
    assert out["n_test"] == 120
    assert out["mse_garch"] > 0
    assert out["mse_rolling_var"] > 0
    assert out["mse_ratio_garch_over_baseline"] > 0
    assert -1 <= out["corr_forecast_vol_vs_abs_return"] <= 1
