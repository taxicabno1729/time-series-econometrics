"""GARCH(1,1) volatility fit and one-step-ahead forecast evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model


def fit_garch(returns_pct: pd.Series) -> dict:
    """Fit GARCH(1,1) on percentage returns; report persistence and 1-day forecast."""
    am = arch_model(returns_pct.dropna(), vol="Garch", p=1, q=1, mean="Constant", dist="normal")
    res = am.fit(disp="off")
    alpha = float(res.params.get("alpha[1]", np.nan))
    beta = float(res.params.get("beta[1]", np.nan))
    omega = float(res.params.get("omega", np.nan))
    persistence = alpha + beta
    half_life = float(np.log(0.5) / np.log(persistence)) if 0 < persistence < 1 else float("nan")

    fc = res.forecast(horizon=1)
    var_next = float(fc.variance.iloc[-1, 0])
    return {
        "omega": round(omega, 4),
        "alpha": round(alpha, 4),
        "beta": round(beta, 4),
        "persistence": round(persistence, 4),
        "half_life_days": round(half_life, 2),
        "forecast_1d_vol_pct": round(float(np.sqrt(var_next)), 4),
    }


def garch_vs_baseline(returns_pct: pd.Series, train_frac: float = 0.8, window: int = 20) -> dict:
    """One-step variance forecasts on a holdout vs a rolling-variance baseline.

    Parameters are fitted once on the training part; arch then produces one-step
    forecasts over the test period using the observed data (fixed parameters).
    Baseline: variance of the previous `window` returns (no lookahead).
    """
    r = returns_pct.dropna().reset_index(drop=True)
    split = int(len(r) * train_frac)

    am = arch_model(r.iloc[:split], vol="Garch", p=1, q=1, mean="Constant", dist="normal")
    res = am.fit(disp="off")
    # Apply the training-period parameters to the full series, then take one-step
    # forecasts for the holdout — no parameter lookahead.
    am_full = arch_model(r, vol="Garch", p=1, q=1, mean="Constant", dist="normal")
    res_full = am_full.fix(res.params)
    fc = res_full.forecast(horizon=1, start=split, reindex=True)
    garch_var = fc.variance.iloc[split:, 0].to_numpy()
    realized = (r.iloc[split:] ** 2).to_numpy()

    roll_var = r.rolling(window).var().shift(1).iloc[split:].to_numpy()

    mse_garch = float(np.nanmean((realized - garch_var) ** 2))
    mse_base = float(np.nanmean((realized - roll_var) ** 2))
    return {
        "n_test": int(len(realized)),
        "mse_garch": round(mse_garch, 4),
        "mse_rolling_var": round(mse_base, 4),
        "mse_ratio_garch_over_baseline": round(mse_garch / mse_base, 4) if mse_base else float("nan"),
        "corr_forecast_vol_vs_abs_return": round(
            float(np.corrcoef(np.sqrt(garch_var), np.abs(np.sqrt(realized)))[0, 1]), 4
        ),
    }
