"""Unit tests for Stage 6 ARIMA, SARIMA, and evaluation metric helpers."""

import numpy as np
import pandas as pd

from src.evaluation.metrics import chronological_split, compute_regression_metrics
from src.models.arima_model import ARIMAForecaster, check_stationarity
from src.models.sarima_model import SARIMAForecaster


def _synthetic_weekly_series(n_days: int = 120) -> pd.Series:
    dates = pd.date_range("2016-01-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)
    values = 5000.0 + 15.0 * t + 800.0 * np.sin(2.0 * np.pi * t / 7.0)
    return pd.Series(values, index=dates, name="total_sales").asfreq("D")


def test_chronological_split_preserves_order() -> None:
    dates = pd.date_range("2017-01-01", periods=100, freq="D")
    df = pd.DataFrame({"date": dates[::-1], "total_sales": np.arange(100, dtype=float)})
    train_df, val_df, test_df = chronological_split(df, val_days=20, test_days=20)
    assert len(train_df) == 60
    assert train_df["date"].max() < val_df["date"].min()
    assert val_df["date"].max() < test_df["date"].min()


def test_compute_regression_metrics_handles_zero_sales_in_mape() -> None:
    y_true = np.array([100.0, 0.0, 200.0])
    y_pred = np.array([110.0, 10.0, 180.0])
    m = compute_regression_metrics(y_true, y_pred)
    assert m["mae"] == 13.33
    assert m["n_nonzero_mape"] == 2
    assert m["mape"] == 10.0


def test_arima_and_sarima_fit_and_predict() -> None:
    series = _synthetic_weekly_series(120)
    report = check_stationarity(series)
    assert "adf_pvalue" in report and "recommended_d" in report

    arima = ARIMAForecaster(order=(1, 1, 1)).fit(series)
    fc_arima = arima.predict(steps=14)
    assert len(fc_arima) == 14
    assert (fc_arima["predicted_sales"] >= 0).all()

    sarima = SARIMAForecaster(order=(1, 1, 1), seasonal_order=(1, 1, 0, 7)).fit(series)
    fc_sarima = sarima.predict(steps=14)
    assert len(fc_sarima) == 14
    assert {"date", "predicted_sales", "lower_ci", "upper_ci"}.issubset(fc_sarima.columns)
