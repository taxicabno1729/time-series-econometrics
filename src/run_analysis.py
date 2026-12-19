#!/usr/bin/env python3
"""Run the full econometrics analysis on the committed commodity data -> results.json.

    python3 -m src.run_analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.cointegration import engle_granger
from src.forecast import arima_vs_random_walk
from src.risk import backtest_var
from src.stationarity import stationarity_table
from src.volatility import fit_garch, garch_vs_baseline

DATA = Path("data/commodities_daily.csv")
OUT = Path("results.json")


def main() -> int:
    df = pd.read_csv(DATA, parse_dates=["date"]).set_index("date")
    series = ["brent", "wti", "gold", "copper"]

    stationarity = stationarity_table(df[series])

    logp = np.log(df[series])
    pairs = {"brent_wti": ("brent", "wti"), "gold_copper": ("gold", "copper")}
    cointegration = {name: engle_granger(logp[y], logp[x]) for name, (y, x) in pairs.items()}

    rets_pct = np.log(df["brent"]).diff().dropna() * 100.0
    volatility = {
        "series": "brent",
        **fit_garch(rets_pct),
        "forecast_eval": garch_vs_baseline(rets_pct),
    }

    rets = np.log(df["brent"]).diff().dropna().to_numpy()
    risk = {
        "series": "brent",
        "window": 250,
        "var95_historical": backtest_var(rets, 0.05, 250, "historical"),
        "var99_historical": backtest_var(rets, 0.01, 250, "historical"),
        "var95_parametric": backtest_var(rets, 0.05, 250, "parametric"),
        "var99_parametric": backtest_var(rets, 0.01, 250, "parametric"),
    }

    forecast = {"series": "brent", **arima_vs_random_walk(np.log(df["brent"]))}

    out = {
        "config": {
            "source": "Yahoo Finance daily futures closes (real market data)",
            "symbols": {"brent": "BZ=F", "wti": "CL=F", "gold": "GC=F", "copper": "HG=F"},
            "start": str(df.index[0].date()),
            "end": str(df.index[-1].date()),
            "n_obs": int(len(df)),
            "note": "daily sampling; VaR/ES are 1-day; returns are log returns",
        },
        "stationarity": stationarity,
        "cointegration": cointegration,
        "volatility": volatility,
        "risk": risk,
        "forecast": forecast,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT}")
    for k, v in cointegration.items():
        print(f"  coint {k}: p={v['pvalue']} half_life={v['half_life_days']}d z={v['spread_z_latest']}")
    print(f"  garch brent: persistence={volatility['persistence']} "
          f"forecast_1d_vol={volatility['forecast_1d_vol_pct']}%")
    for name in ("var95_historical", "var99_historical", "var95_parametric", "var99_parametric"):
        res = risk[name]
        print(f"  {name}: exceed={res['exceedance_rate']} (exp {res['expected_rate']}) "
              f"kupiec_p={res['kupiec_p']} cc_p={res['christoffersen_cc_p']} pass={res['pass_5pct']}")
    print(f"  arima rmse={forecast['arima_rmse']} vs rw={forecast['rw_rmse']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
