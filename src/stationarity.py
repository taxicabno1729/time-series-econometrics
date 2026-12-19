"""Stationarity tests: ADF (null: unit root) and KPSS (null: stationary).

The two tests answer *different* questions, which is why both are reported:
ADF failing to reject means "not enough evidence against a unit root", while
KPSS rejecting means "evidence of non-stationarity". A series that ADF does not
reject and KPSS rejects is treated as I(1) and differenced once.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


def adf_pvalue(x: np.ndarray) -> float:
    """ADF p-value with constant, lag order chosen by AIC."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, _lag, _nobs, _crit, _ic = adfuller(np.asarray(x, float), regression="c", autolag="AIC")
    return float(p)


def kpss_pvalue(x: np.ndarray) -> float:
    """KPSS p-value for level stationarity (constant)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, _lags, _crit = kpss(np.asarray(x, float), regression="c", nlags="auto")
    return float(p)


def classify(adf_p: float, kpss_p: float, alpha: float = 0.05) -> str:
    """I(1) decision from the two p-values.

    stationary: ADF rejects (p < alpha) and KPSS does not reject (p > alpha)
    I(1):       ADF does not reject and KPSS rejects
    inconclusive: anything else
    """
    adf_stationary = adf_p < alpha
    kpss_stationary = kpss_p > alpha
    if adf_stationary and kpss_stationary:
        return "stationary"
    if (not adf_stationary) and (not kpss_stationary):
        return "I(1) - difference once"
    return "inconclusive"


def stationarity_table(prices: pd.DataFrame) -> dict:
    """Run ADF + KPSS on log prices and log returns for each column."""
    out: dict = {}
    for col in prices.columns:
        p = prices[col].astype(float)
        logp = np.log(p)
        ret = logp.diff().dropna().to_numpy()

        price_adf, price_kpss = adf_pvalue(logp.to_numpy()), kpss_pvalue(logp.to_numpy())
        ret_adf, ret_kpss = adf_pvalue(ret), kpss_pvalue(ret)
        out[col] = {
            "log_price": {"adf_p": round(price_adf, 4), "kpss_p": round(price_kpss, 4)},
            "log_returns": {"adf_p": round(ret_adf, 4), "kpss_p": round(ret_kpss, 4)},
            "decision_log_price": classify(price_adf, price_kpss),
            "decision_returns": classify(ret_adf, ret_kpss),
        }
    return out
