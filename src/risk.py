"""VaR / ES estimation and regulatory-style backtests (Kupiec, Christoffersen)."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm

EPS = 1e-12


def historical_var_es(window: np.ndarray, alpha: float) -> tuple[float, float]:
    """VaR (positive loss) and ES from the empirical alpha-quantile."""
    q = float(np.quantile(window, alpha))
    tail = window[window <= q]
    var = -q
    es = float(-tail.mean()) if len(tail) else var
    return var, es


def parametric_var_es(window: np.ndarray, alpha: float) -> tuple[float, float]:
    """Normal VaR/ES using the window mean and std (ddof=1)."""
    mu = float(np.mean(window))
    sigma = float(np.std(window, ddof=1))
    z = float(norm.ppf(alpha))
    var = -(mu + z * sigma)
    es = -(mu - sigma * float(norm.pdf(z)) / alpha)
    return var, es


def kupiec_pof(exceptions: int, n: int, alpha: float) -> tuple[float, float]:
    """Proportion-of-failures likelihood-ratio test for the expected exception rate."""
    if n == 0:
        return 0.0, 1.0
    p = alpha
    x = exceptions
    if x == 0:
        lr = -2.0 * n * np.log(1 - p)
    elif x == n:
        lr = -2.0 * n * np.log(p)
    else:
        phat = x / n
        lr = -2.0 * (
            (n - x) * np.log(1 - p) + x * np.log(p)
            - (n - x) * np.log(1 - phat) - x * np.log(phat)
        )
    lr = max(float(lr), 0.0)
    return lr, float(chi2.sf(lr, 1))


def christoffersen_ind(hits: np.ndarray) -> tuple[float, float]:
    """Independence test: exceptions must not cluster in time."""
    h = np.asarray(hits, dtype=int)
    if len(h) < 2:
        return 0.0, 1.0
    n00 = n01 = n10 = n11 = 0
    for t in range(1, len(h)):
        prev, cur = h[t - 1], h[t]
        if prev == 0 and cur == 0:
            n00 += 1
        elif prev == 0 and cur == 1:
            n01 += 1
        elif prev == 1 and cur == 0:
            n10 += 1
        else:
            n11 += 1

    n0, n1 = n00 + n01, n10 + n11
    total = n00 + n01 + n10 + n11
    pi = (n01 + n11) / total if total else 0.0
    pi01 = n01 / n0 if n0 else 0.0
    pi11 = n11 / n1 if n1 else 0.0

    def safe(x: float) -> float:
        return float(np.log(max(x, EPS)))

    ll_u = (
        n00 * safe(1 - pi01) + n01 * safe(pi01)
        + n10 * safe(1 - pi11) + n11 * safe(pi11)
    )
    ll_r = (n00 + n10) * safe(1 - pi) + (n01 + n11) * safe(pi)
    lr = max(-2.0 * (ll_r - ll_u), 0.0)
    return float(lr), float(chi2.sf(lr, 1))


def backtest_var(
    returns: np.ndarray,
    alpha: float,
    window: int = 250,
    kind: str = "historical",
) -> dict:
    """Walk-forward VaR/ES backtest.

    For each test day t, VaR/ES are estimated from the previous `window` returns
    only (no lookahead). Reports exceedance rate and Kupiec / Christoffersen tests.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n <= window + 1:
        raise ValueError("not enough observations for the requested window")

    vaR, es = [], []
    for t in range(window, n):
        past = r[t - window:t]
        v, e = (
            historical_var_es(past, alpha)
            if kind == "historical"
            else parametric_var_es(past, alpha)
        )
        vaR.append(v)
        es.append(e)

    vaR_a = np.asarray(vaR)
    test = r[window:]
    hits = (test < -vaR_a).astype(int)
    x = int(hits.sum())
    n_test = len(test)

    p_pof = float(kupiec_pof(x, n_test, alpha)[1])
    p_ind = float(christoffersen_ind(hits)[1])
    lr_pof = float(kupiec_pof(x, n_test, alpha)[0])
    lr_ind = float(christoffersen_ind(hits)[0])
    p_cc = float(chi2.sf(lr_pof + lr_ind, 2))

    realized_es = float(-test[hits == 1].mean()) if x > 0 else float("nan")
    return {
        "alpha": alpha,
        "window": window,
        "n_test": int(n_test),
        "exceptions": x,
        "exceedance_rate": round(x / n_test, 4),
        "expected_rate": alpha,
        "avg_var": round(float(vaR_a.mean()), 4),
        "avg_es": round(float(np.mean(es)), 4),
        "realized_es": round(realized_es, 4) if x > 0 else None,
        "kupiec_p": round(p_pof, 4),
        "christoffersen_ind_p": round(p_ind, 4),
        "christoffersen_cc_p": round(p_cc, 4),
        "pass_5pct": bool(p_pof > 0.05 and p_ind > 0.05),
    }
