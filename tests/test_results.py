"""Committed results.json schema and internal consistency."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _res() -> dict:
    return json.loads((ROOT / "results.json").read_text())


def test_schema_keys_present():
    r = _res()
    for k in ("config", "stationarity", "cointegration", "volatility", "risk", "forecast"):
        assert k in r
    assert set(r["stationarity"]) == {"brent", "wti", "gold", "copper"}
    assert set(r["cointegration"]) == {"brent_wti", "gold_copper"}


def test_stationarity_decisions_are_consistent():
    r = _res()
    for name, v in r["stationarity"].items():
        assert v["decision_log_price"] == "I(1) - difference once", name
        assert v["log_returns"]["adf_p"] < 0.05, name


def test_cointegration_outputs_plausible():
    for name, v in _res()["cointegration"].items():
        assert 0.0 <= v["pvalue"] <= 1.0, name
        assert v["half_life_days"] > 0, name
        assert -10 < v["spread_z_latest"] < 10, name
        assert v["cointegrated_5pct"] == (v["pvalue"] < 0.05), name


def test_var_results_are_internally_consistent():
    risk = _res()["risk"]
    for key in ("var95_historical", "var99_historical", "var95_parametric", "var99_parametric"):
        r = risk[key]
        assert 0.0 <= r["exceedance_rate"] <= 1.0, key
        assert r["avg_es"] >= r["avg_var"] - 1e-6, key
        assert r["pass_5pct"] == (r["kupiec_p"] > 0.05 and r["christoffersen_ind_p"] > 0.05), key
        assert r["exceptions"] == round(r["exceedance_rate"] * r["n_test"])


def test_parametric_99_var_fails_on_fat_tails():
    """The headline finding: normal innovations understate the 99% tail."""
    r = _res()["risk"]["var99_parametric"]
    assert r["pass_5pct"] is False
    assert r["exceedance_rate"] > 0.01


def test_garch_and_forecast_fields():
    r = _res()
    v = r["volatility"]
    assert 0.0 < v["persistence"] < 1.0
    assert v["forecast_1d_vol_pct"] > 0
    assert v["forecast_eval"]["n_test"] == 252
    f = r["forecast"]
    assert f["n_test"] == 252
    assert f["arima_rmse"] > 0 and f["rw_rmse"] > 0
    assert f["arima_beats_rw_rmse"] is False  # random walk wins on this sample
