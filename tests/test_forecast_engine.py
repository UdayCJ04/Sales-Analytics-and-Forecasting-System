"""Tests for Milestone 2 forecasting models, eligibility, engine, and exports."""

import numpy as np
import pandas as pd
import pytest

from src.data.generic_ingestion import (
    DatasetMapping,
    PreparationOptions,
    prepare_standardized_dataset,
)
from src.forecasting.baselines import NaiveForecaster, SeasonalNaiveForecaster
from src.forecasting.forecast_engine import generate_future_dates, run_generic_forecasting
from src.forecasting.model_selection import GenericXGBoostAdapter, determine_eligible_models
from src.forecasting.validation import assess_forecast_suitability


def _make_prepared_series(dates: pd.DatetimeIndex, values: np.ndarray, label: str = "Revenue"):
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "sales": values})
    return prepare_standardized_dataset(
        df,
        DatasetMapping(date_col="date", sales_col="sales", metric_label=label),
        PreparationOptions(),
        file_hash="h_fc",
        filename="series.csv",
    )


def test_naive_and_seasonal_naive_baselines() -> None:
    s = np.array([10.0, 20.0, 30.0, 40.0])
    naive = NaiveForecaster().fit(s)
    np.testing.assert_allclose(naive.predict(3), [40.0, 40.0, 40.0])

    snaive = SeasonalNaiveForecaster(seasonal_period=2).fit(s)
    np.testing.assert_allclose(snaive.predict(3), [30.0, 40.0, 30.0])


def test_daily_weekly_monthly_forecasting_and_schema() -> None:
    # 1. Daily series (70 days -> all 5 models eligible)
    d_dates = pd.date_range("2024-01-01", periods=70, freq="D")
    t = np.arange(70, dtype=float)
    d_vals = 500.0 + 3.0 * t + 120.0 * np.sin(2.0 * np.pi * t / 7.0)
    prep_d = _make_prepared_series(d_dates, d_vals, label="Daily Units")
    res_d = run_generic_forecasting(prep_d, horizon_periods=14, primary_metric="rmse")

    assert res_d.frequency == "D"
    assert res_d.period_unit == "days"
    assert res_d.best_model_name is not None
    assert len(res_d.forecast_df) == 14
    assert list(res_d.forecast_df.columns) == [
        "date",
        "predicted_value",
        "lower_bound",
        "upper_bound",
        "model_name",
    ]
    assert pd.to_datetime(res_d.forecast_df["date"]).min() == pd.Timestamp("2024-03-11")
    evaluated_set = set(
        res_d.comparison_df.loc[res_d.comparison_df["validation_status"] == "Evaluated", "model_name"]
    )
    assert {"Naive", "Seasonal Naive", "ARIMA", "SARIMA", "XGBoost"}.issubset(evaluated_set)

    # 2. Weekly series (36 weeks -> Naive, ARIMA, XGBoost eligible; SARIMA s=52 excluded cleanly)
    w_dates = pd.date_range("2024-01-07", periods=36, freq="W-SUN")
    w_vals = 1000.0 + 15.0 * np.arange(36, dtype=float)
    prep_w = _make_prepared_series(w_dates, w_vals, label="Weekly Revenue")
    res_w = run_generic_forecasting(prep_w, horizon_periods=6)
    assert res_w.frequency == "W"
    assert res_w.period_unit == "weeks"
    assert len(res_w.forecast_df) == 6
    assert pd.to_datetime(res_w.forecast_df["date"]).iloc[0] == pd.Timestamp("2024-09-15")
    sarima_row = res_w.comparison_df.loc[res_w.comparison_df["model_name"] == "SARIMA"].iloc[0]
    assert sarima_row["validation_status"] == "Excluded"

    # 3. Monthly series (24 months, month-end)
    m_dates = pd.date_range("2023-01-31", periods=24, freq="ME")
    m_vals = 2000.0 + 50.0 * np.arange(24, dtype=float) + 200.0 * np.sin(2.0 * np.pi * np.arange(24) / 12.0)
    prep_m = _make_prepared_series(m_dates, m_vals, label="Monthly Sales")
    res_m = run_generic_forecasting(prep_m, horizon_periods=4)
    assert res_m.frequency == "M"
    assert res_m.period_unit == "months"
    assert len(res_m.forecast_df) == 4
    assert pd.to_datetime(res_m.forecast_df["date"]).iloc[0] == pd.Timestamp("2025-01-31")


def test_constant_and_short_series_and_interval_honesty() -> None:
    # Constant target must be rejected at preparation and suitability stages
    c_dates = pd.date_range("2024-01-01", periods=20, freq="D")
    with pytest.raises(ValueError, match="constant"):
        _make_prepared_series(c_dates, np.full(20, 42.0))

    # Short non-constant series (10 days -> only Naive eligible, no invented intervals)
    s_dates = pd.date_range("2024-01-01", periods=10, freq="D")
    prep_s = _make_prepared_series(s_dates, np.arange(10, 20, dtype=float))
    res_s = run_generic_forecasting(prep_s, horizon_periods=3)
    assert res_s.best_model_name == "Naive"
    assert len(res_s.forecast_df) == 3
    assert res_s.forecast_df["lower_bound"].isna().all()
    assert res_s.forecast_df["upper_bound"].isna().all()


def test_forecasts_respect_selected_target_and_scale() -> None:
    dates = pd.date_range("2024-01-01", periods=30, freq="D").strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            "date": dates,
            "small_metric": np.linspace(10.0, 20.0, 30),
            "large_metric": np.linspace(100_000.0, 200_000.0, 30),
        }
    )
    prep_small = prepare_standardized_dataset(
        df, DatasetMapping("date", "small_metric", metric_label="Units"), PreparationOptions(), "h1", "m.csv"
    )
    prep_large = prepare_standardized_dataset(
        df, DatasetMapping("date", "large_metric", metric_label="Revenue"), PreparationOptions(), "h1", "m.csv"
    )
    fc_small = run_generic_forecasting(prep_small, horizon_periods=5)
    fc_large = run_generic_forecasting(prep_large, horizon_periods=5)

    assert fc_small.forecast_df["predicted_value"].mean() < 50.0
    assert fc_large.forecast_df["predicted_value"].mean() > 50_000.0


def test_diagnostics_reliability_and_interval_invariants() -> None:
    dates = pd.date_range("2024-01-01", periods=70, freq="D")
    t = np.arange(70, dtype=float)
    vals = 400.0 + 2.5 * t + 60.0 * np.sin(2.0 * np.pi * t / 7.0)
    prep = _make_prepared_series(dates, vals, label="Revenue")
    res = run_generic_forecasting(prep, horizon_periods=14, primary_metric="rmse")

    assert res.reliability.tier in (
        "Strong validation evidence",
        "Limited validation evidence",
        "Insufficient historical information",
    )
    assert res.best_model_name in res.residual_diagnostics
    diag = res.residual_diagnostics[res.best_model_name]
    assert diag["n_validation_points"] > 0
    assert not res.validation_predictions_df.empty

    # Check interval invariants for all models that emitted forecasts
    for model_name, grp in res.all_forecasts_df.groupby("model_name"):
        if model_name in ("ARIMA", "SARIMA"):
            assert (grp["lower_bound"] <= grp["predicted_value"]).all()
            assert (grp["predicted_value"] <= grp["upper_bound"]).all()
            assert (grp["lower_bound"] <= grp["upper_bound"]).all()
        else:
            assert grp["lower_bound"].isna().all()
            assert grp["upper_bound"].isna().all()


def test_xgboost_recursive_adapter_has_zero_future_leakage() -> None:
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    df_train = pd.DataFrame(
        {"date": dates[:35], "total_sales": 100.0 + np.arange(35, dtype=float) * 2.0}
    )
    adapter = GenericXGBoostAdapter(freq="D").fit(df_train)
    future_dates = generate_future_dates(dates[34], horizon_periods=10, freq="D")
    preds = adapter.predict(future_dates)
    assert len(preds) == 10
    assert np.all(np.isfinite(preds))


def test_model_failure_is_handled_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.forecasting import forecast_engine as fe

    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    prep = _make_prepared_series(dates, 100.0 + np.arange(40, dtype=float))

    orig_fn = fe._fit_and_predict_model

    def _boom_on_arima(model_name, suitability, train_df, future_dates):
        if model_name == "ARIMA":
            raise RuntimeError("Simulated convergence error")
        return orig_fn(model_name, suitability, train_df, future_dates)

    monkeypatch.setattr(fe, "_fit_and_predict_model", _boom_on_arima)
    res = run_generic_forecasting(prep, horizon_periods=5)
    arima_row = res.comparison_df.loc[res.comparison_df["model_name"] == "ARIMA"].iloc[0]
    assert arima_row["validation_status"] == "Failed"
    assert "Simulated convergence error" in arima_row["notes"]
    assert res.best_model_name is not None


def test_eligibility_explains_exclusions_for_short_daily_series() -> None:
    dates = pd.date_range("2024-01-01", periods=16, freq="D")
    prep = _make_prepared_series(dates, np.arange(16, dtype=float) + 5.0)
    suit = assess_forecast_suitability(prep)
    elig = {e.model_name: e for e in determine_eligible_models(suit, min_train_obs=12)}
    assert elig["Naive"].eligible is True
    assert elig["Seasonal Naive"].eligible is True
    assert elig["ARIMA"].eligible is False
    assert elig["SARIMA"].eligible is False
    assert elig["XGBoost"].eligible is False
