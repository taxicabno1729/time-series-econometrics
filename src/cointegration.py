"""Engle-Granger cointegration, hedge ratio, mean-reversion half-life and spread z-score."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.api import OLS, add_constant
from statsmodels.tsa.stattools import coint

from src.stationarity import adf_pvalue


def half_life(resid: pd.Series) -> float:
    """Days for a 1-unit deviation to decay by half (AR(1) on the residual)."""
    r = resid.dropna()
    lag = r.shift(1).dropna()
    delta = r.diff().dropna()
    # align indices
    lag = lag.loc[delta.index]
    fit = OLS(delta, add_constant(lag)).fit()
    b = float(fit.params.iloc[-1])
    if b >= 0 or b <= -1:
        return float("nan")
    return float(-np.log(2) / np.log(1 + b))


def engle_granger(y_log: pd.Series, x_log: pd.Series) -> dict:
    """Test a pair for cointegration and summarise the spread."""
    tstat, pvalue, crit = coint(y_log.to_numpy(), x_log.to_numpy(), trend="c", autolag="aic")

    X = add_constant(x_log)
    beta = OLS(y_log, X).fit().params
    const, slope = float(beta.iloc[0]), float(beta.iloc[1])
    resid = y_log - (const + slope * x_log)

    spread_z = float((resid.iloc[-1] - resid.mean()) / resid.std(ddof=1))
    # statsmodels returns critical values as a dict in older versions and an
    # array [1%, 5%, 10%] in newer ones — accept both.
    if isinstance(crit, dict):
        crit_5 = float(crit["5%"])
    else:
        crit_5 = float(np.asarray(crit).ravel()[1])

    return {
        "tstat": round(float(tstat), 4),
        "pvalue": round(float(pvalue), 4),
        "crit_5pct": round(crit_5, 4),
        "hedge_ratio": round(slope, 4),
        "intercept": round(const, 4),
        "residual_adf_p": round(adf_pvalue(resid.to_numpy()), 4),
        "half_life_days": round(half_life(resid), 2),
        "spread_z_latest": round(spread_z, 3),
        "cointegrated_5pct": bool(pvalue < 0.05),
    }
