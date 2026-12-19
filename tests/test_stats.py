"""ADF / KPSS / Engle-Granger behave on series with known properties."""
import numpy as np
import pandas as pd

from src.cointegration import engle_granger, half_life
from src.stationarity import adf_pvalue, classify, kpss_pvalue


def _ar1(phi: float, n: int = 500, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + e[t]
    return y


def _random_walk(n: int = 500, seed: int = 1) -> np.ndarray:
    return np.cumsum(np.random.default_rng(seed).normal(size=n))


def test_adf_rejects_unit_root_for_stationary_ar1():
    y = _ar1(0.5)
    assert adf_pvalue(y) < 0.05


def test_adf_does_not_reject_random_walk():
    rw = _random_walk()
    assert adf_pvalue(rw) > 0.05


def test_kpss_does_not_reject_stationary_ar1():
    y = _ar1(0.5)
    assert kpss_pvalue(y) > 0.05


def test_classify_logic():
    assert classify(adf_p=0.01, kpss_p=0.5) == "stationary"
    assert classify(adf_p=0.5, kpss_p=0.01) == "I(1) - difference once"
    assert classify(adf_p=0.01, kpss_p=0.01) == "inconclusive"


def test_engle_granger_detects_a_known_cointegrated_pair():
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(size=400))
    resid = rng.normal(scale=0.5, size=400)          # stationary deviation
    y = 2.0 + 0.8 * x + resid
    out = engle_granger(pd.Series(y), pd.Series(x))
    assert out["cointegrated_5pct"] is True
    assert out["pvalue"] < 0.05
    assert out["half_life_days"] > 0
    assert abs(out["hedge_ratio"] - 0.8) < 0.05


def test_engle_granger_does_not_flag_independent_random_walks():
    rng = np.random.default_rng(8)
    x = np.cumsum(rng.normal(size=400))
    y = np.cumsum(rng.normal(size=400))
    out = engle_granger(pd.Series(y), pd.Series(x))
    assert out["cointegrated_5pct"] is False
    assert out["pvalue"] > 0.05


def test_half_life_known_ar1():
    # residual follows r_t = 0.5 r_{t-1} + e; true half-life = ln(2)/ln(2) = 1
    rng = np.random.default_rng(9)
    n = 2000
    r = np.zeros(n)
    e = rng.normal(size=n)
    for t in range(1, n):
        r[t] = 0.5 * r[t - 1] + e[t]
    hl = half_life(pd.Series(r))
    assert 0.7 < hl < 1.4
