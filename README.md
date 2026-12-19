# time-series-econometrics

Stationarity, cointegration, GARCH volatility, VaR/ES backtests and a forecast horse-race — on real daily commodity futures, with every number reproduced in `results.json`.

The point is not "a model that predicts oil". It is the diagnostic chain a risk or quant desk runs before trusting a series: is it stationary, is the spread mean-reverting, how persistent is volatility, and do the risk numbers survive a backtest?

## Data

`data/commodities_daily.csv` — 1,257 aligned trading days (2021-12-20 → 2026-12-18) of Yahoo Finance daily futures closes: **Brent** (`BZ=F`), **WTI** (`CL=F`), **gold** (`GC=F`), **copper** (`HG=F`). Fetched by `scripts/fetch_data.py`; committed so CI is offline.

## Methods

| Step | Test / model | Implementation |
|---|---|---|
| Stationarity | ADF (null: unit root) + KPSS (null: stationary) on log prices and log returns | `statsmodels`, ADF lag order by AIC, KPSS `nlags="auto"` |
| Cointegration | Engle-Granger (residual-based) + OLS hedge ratio; AR(1) half-life; spread z-score | `statsmodels.coint`, `OLS` |
| Volatility | GARCH(1,1) with constant mean, normal innovations on % returns; persistence, half-life, 1-day forecast | `arch`; holdout one-step forecasts use training-fitted parameters fixed across the full series |
| Risk | 1-day VaR/ES at 95% / 99%, historical and parametric normal, 250-day rolling window | `scipy.stats`; Kupiec POF + Christoffersen independence/conditional coverage |
| Forecast | ARIMA(1,1,1) one-step-ahead vs random walk on log Brent, last 20% holdout, refit every 10 days | `statsmodels` |

## Results (from `results.json`)

### Stationarity — all four are I(1)

| Series | Log price ADF p | Log price KPSS p | Decision | Log return ADF p |
|---|---|---|---|---|
| Brent | 0.174 | 0.010 | I(1) — difference once | <0.001 |
| WTI | 0.135 | 0.010 | I(1) — difference once | <0.001 |
| Gold | 0.845 | 0.010 | I(1) — difference once | <0.001 |
| Copper | 0.533 | 0.010 | I(1) — difference once | <0.001 |

ADF fails to reject a unit root in levels and KPSS rejects level stationarity; both tests agree, and returns are stationary. One difference is enough.

### Cointegration — marginal, not clean

| Pair | EG t-stat | p-value | 5% crit | Hedge ratio | Residual ADF p | Half-life | Spread z (latest) |
|---|---|---|---|---|---|---|
| Brent / WTI | −3.25 | 0.063 | −3.34 | 0.982 | 0.018 | **7.7 days** | **+2.12** |
| Gold / copper | −3.14 | 0.081 | −3.34 | 1.660 | 0.024 | 48.3 days | +0.28 |

Neither pair rejects at 5% (both are significant at 10%). Note the tension: the residual ADF p-value (0.018) looks "stationary", but Engle-Granger is stricter because the cointegrating vector is estimated, not known — that gap is exactly why you report the EG p-value. Hedge ratio 0.98 for Brent/WTI is economically sensible (they trade nearly 1:1), and the spread sits ~2.1σ above its mean with a 7.7-day half-life.

### GARCH(1,1) on Brent returns

| Parameter | Value |
|---|---|
| omega / alpha / beta | 0.142 / 0.096 / 0.883 |
| Persistence (α+β) | **0.979** |
| Volatility half-life | 32.8 days |
| 1-day-ahead vol forecast | **2.69%** |
| Holdout MSE vs rolling-variance baseline | 636.5 vs 788.6 → **ratio 0.807** (n = 252) |
| corr(forecast vol, abs return) | 0.52 |

Persistence near 0.98 means shocks decay slowly (~33 days) — the standard stylised fact. On the holdout, one-step GARCH variance forecasts beat a rolling 20-day variance baseline on MSE by ~19%, but the correlation with realised absolute returns (0.52) is only moderate: volatility is forecastable, returns are not.

### VaR / ES backtest — Brent, rolling 250-day window, n = 1,006 test days

| Model | Level | Exceedances | Rate | Kupiec p | Christoffersen ind. p | CC p | Pass |
|---|---|---|---|---|---|---|---|
| Historical | 95% | 55 | 5.47% | 0.503 | 0.103 | 0.211 | ✅ |
| Historical | 99% | 12 | 1.19% | 0.551 | 0.129 | 0.265 | ✅ |
| Parametric normal | 95% | 52 | 5.17% | 0.807 | 0.643 | 0.872 | ✅ |
| Parametric normal | 99% | 23 | **2.29%** | **0.0004** | 0.107 | **0.0006** | ❌ |

**This is the headline finding:** at 99% the normal model breaches 23 times where ~10 are expected — Kupiec rejects decisively (p = 0.0004). Fat tails are not a footnote. Historical VaR, which makes no distributional assumption, passes at both levels.

ES tells the same story: historical ES averages 5.54% at 95% vs a realised 5.85% on exception days; the parametric ES averages 4.63% — it understates tail losses by design. (A single VaR number passing Kupiec is not enough; Christoffersen checks that exceptions don't cluster, and both are reported.)

### Forecast — random walk wins

| | RMSE (log price) | MAE |
|---|---|---|
| ARIMA(1,1,1) | 0.0847 | 0.0648 |
| Random walk | **0.0366** | **0.0263** |

The ARIMA is more than twice as wrong as "tomorrow = today" over the 252-day holdout. That is the expected result for daily commodity prices and worth reporting honestly rather than hiding the benchmark.

## Limitations

- **Daily sampling only** — no intraday microstructure, no overnight-versus-close distinction.
- **No structural-break tests** (Bai-Perron, Chow); the 2022 energy shock sits inside the sample and cointegration over a broken pair is a known trap.
- **Normal innovations** in GARCH and parametric VaR — the VaR failure is the cost of that assumption; a Student-t or EVT model is the obvious next step.
- **One pair per test, one series for volatility/risk** — Brent is the demonstration; the code takes any series.
- **One-step-ahead only** for the forecast comparison; multi-step ARIMA would need a different benchmark setup.
- **Engle-Granger** assumes a single cointegrating vector; Johansen would be the multivariate alternative.

## Reproduce

```bash
pip install -r requirements.txt
python3 scripts/fetch_data.py          # optional: refresh data (network)
python3 -m src.run_analysis            # writes results.json
python3 -m pytest -q                   # 27 tests
```

## Tests (`pytest -q` → 27 passed)

- ADF/KPSS: rejects a unit root on stationary AR(1), does not reject on a random walk; classification logic.
- Cointegration: a known cointegrated pair is flagged (and recovers the hedge ratio); two independent random walks are not; half-life matches the AR(1) truth.
- VaR/ES: known quantiles on a uniform sample; parametric values from a closed-form case; ES ≥ VaR.
- Kupiec: passes at the expected rate, rejects too many exceptions, handles zero exceptions.
- Christoffersen: passes on independent hits, rejects clustered and alternating hits.
- **No lookahead**: changing the final return does not change the VaR computed up to that point.
- GARCH: persistence in (0,1), positive forecast, holdout shapes.
- ARIMA vs RW: shapes on short series, finite errors.
- `results.json`: schema and internal consistency, including the parametric-99 failure and the random-walk win.
