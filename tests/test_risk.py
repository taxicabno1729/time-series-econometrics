"""VaR/ES estimators and backtest statistics on known inputs."""
import numpy as np

from src.risk import (
    backtest_var,
    christoffersen_ind,
    historical_var_es,
    kupiec_pof,
    parametric_var_es,
)


def test_historical_var_and_es_on_uniform_sample():
    # uniform on [-2, 2]: 5% quantile ~ -1.8, tail mean ~ -1.9
    window = np.linspace(-2.0, 2.0, 4001)
    var, es = historical_var_es(window, 0.05)
    assert abs(var - 1.8) < 0.01
    assert abs(es - 1.9) < 0.02


def test_parametric_var_es_known_values():
    window = np.array([-1.0, 1.0])  # mean 0, std(ddof=1) = sqrt(2)
    var, es = parametric_var_es(window, 0.05)
    sigma = np.sqrt(2.0)
    assert abs(var - 1.6448536 * sigma) < 1e-4
    assert es > var  # ES must exceed VaR


def test_es_is_at_least_var():
    rng = np.random.default_rng(0)
    w = rng.normal(size=5000)
    for alpha in (0.01, 0.05):
        v, e = historical_var_es(w, alpha)
        assert e >= v - 1e-9


def test_kupiec_passes_when_exceptions_match_expected_rate():
    lr, p = kupiec_pof(5, 100, 0.05)
    assert p > 0.9  # exactly the expected rate


def test_kupiec_rejects_too_many_exceptions():
    lr, p = kupiec_pof(20, 100, 0.05)
    assert p < 1e-3


def test_kupiec_handles_zero_exceptions():
    lr, p = kupiec_pof(0, 100, 0.05)
    assert 0 < p < 1


def test_christoffersen_passes_for_independent_hits():
    rng = np.random.default_rng(4)
    hits = (rng.random(600) < 0.05).astype(int)
    lr, p = christoffersen_ind(hits)
    assert p > 0.05


def test_christoffersen_rejects_alternating_hits():
    """Alternating hits are dependent: every hit is followed by a miss."""
    hits = np.array([1, 0] * 50)
    lr, p = christoffersen_ind(hits)
    assert p < 0.05


def test_christoffersen_rejects_clustered_hits():
    hits = np.concatenate([np.zeros(50, dtype=int), np.ones(10, dtype=int)])
    lr, p = christoffersen_ind(hits)
    assert p < 0.05


def test_backtest_var_does_not_look_ahead():
    """Changing the last return must not change VaR computed up to that point."""
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.01, 400)
    base = backtest_var(r, 0.05, window=250, kind="historical")
    r2 = r.copy()
    r2[-1] = -0.5  # catastrophic last day
    after = backtest_var(r2, 0.05, window=250, kind="historical")
    # the last-day VaR itself uses only the prior window, so avg VaR is unchanged
    assert base["avg_var"] == after["avg_var"]
