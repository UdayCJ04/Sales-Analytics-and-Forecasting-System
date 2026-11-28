"""ARIMA univariate time-series forecasting model."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

logger = logging.getLogger(__name__)


def prepare_daily_series(df: pd.DataFrame, date_col: str = "date", target_col: str = "total_sales") -> pd.Series:
    """Convert a DataFrame into a daily-frequency (``D``) sorted Series."""
    ordered = df.sort_values(date_col).copy()
    ordered[date_col] = pd.to_datetime(ordered[date_col])
    series = ordered.set_index(date_col)[target_col].astype(float)
    series = series.asfreq("D")
    return series


def check_stationarity(series: pd.Series, alpha: float = 0.05) -> dict[str, Any]:
    """Run ADF and KPSS stationarity tests on level and first-differenced series."""
    clean = series.dropna()
    adf_stat, adf_p, *_ = adfuller(clean, autolag="AIC", result_object=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_stat, kpss_p, *_ = kpss(clean, regression="c", nlags="auto")

    diff_clean = clean.diff().dropna()
    adf_diff_stat, adf_diff_p, *_ = adfuller(diff_clean, autolag="AIC", result_object=False)

    is_stationary_level = (adf_p < alpha) and (kpss_p >= alpha)
    recommended_d = 0 if is_stationary_level else 1

    return {
        "adf_stat": round(float(adf_stat), 4),
        "adf_pvalue": round(float(adf_p), 6),
        "kpss_stat": round(float(kpss_stat), 4),
        "kpss_pvalue": round(float(kpss_p), 6),
        "adf_diff1_stat": round(float(adf_diff_stat), 4),
        "adf_diff1_pvalue": round(float(adf_diff_p), 6),
        "is_stationary_level": bool(is_stationary_level),
        "recommended_d": recommended_d,
    }


def format_forecast_output(
    mean_pred: pd.Series,
    conf_int: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Normalize statsmodels forecast output into a clipped non-negative DataFrame."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(mean_pred.index),
            "predicted_sales": np.clip(mean_pred.to_numpy(dtype=float), 0.0, None),
        }
    )
    if conf_int is not None and conf_int.shape[1] >= 2:
        df["lower_ci"] = np.clip(conf_int.iloc[:, 0].to_numpy(dtype=float), 0.0, None)
        df["upper_ci"] = np.clip(conf_int.iloc[:, 1].to_numpy(dtype=float), 0.0, None)
    return df.reset_index(drop=True)


class ARIMAForecaster:
    """Univariate ARIMA(p, d, q) forecaster with automatic stationarity & AIC selection.

    Assumptions & Limitations:
    - Assumes linear autoregressive/moving-average structure after differencing.
    - Does not explicitly model seasonal lags (e.g., 7-day weekly seasonality) unless
      high AR orders are chosen; use SARIMA for explicit seasonal periodicity.
    - Cannot incorporate external covariates (promotions, holidays) in pure univariate form.
    """

    def __init__(self, order: tuple[int, int, int] | None = None) -> None:
        self.order = order
        self.stationarity_report_: dict[str, Any] = {}
        self.selected_order_: tuple[int, int, int] | None = order
        self.fitted_result_: Any = None
        self.last_train_date_: pd.Timestamp | None = None

    def fit(self, train_series: pd.Series) -> "ARIMAForecaster":
        """Check stationarity, select ARIMA order by AIC if unset, and fit the model."""
        series = train_series.asfreq("D")
        self.last_train_date_ = pd.Timestamp(series.index.max())
        self.stationarity_report_ = check_stationarity(series)
        d = self.stationarity_report_["recommended_d"]

        if self.order is None:
            candidates = [
                (1, d, 1),
                (2, d, 1),
                (2, d, 2),
                (3, d, 2),
                (7, d, 1),
                (7, d, 2),
            ]
            best_aic = float("inf")
            best_res = None
            best_order = (1, d, 1)

            for cand in candidates:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = ARIMA(series, order=cand).fit()
                    if res.aic < best_aic:
                        best_aic = float(res.aic)
                        best_res = res
                        best_order = cand
                except Exception as exc:  # pragma: no cover - defensive fallback
                    logger.debug("ARIMA%s failed: %s", cand, exc)
            if best_res is None:
                raise RuntimeError("All candidate ARIMA models failed to converge.")
            self.fitted_result_ = best_res
            self.selected_order_ = best_order
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.fitted_result_ = ARIMA(series, order=self.order).fit()
            self.selected_order_ = self.order

        logger.info(
            "Fitted ARIMA%s (AIC=%.2f)",
            self.selected_order_,
            float(self.fitted_result_.aic),
        )
        return self

    def predict(self, steps: int) -> pd.DataFrame:
        """Forecast ``steps`` days ahead with 95% confidence intervals."""
        if self.fitted_result_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        fc = self.fitted_result_.get_forecast(steps=steps)
        return format_forecast_output(fc.predicted_mean, fc.conf_int(alpha=0.05))

    def save(self, path: Path) -> Path:
        """Persist fitted ARIMA forecaster to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "ARIMAForecaster":
        """Load a saved ARIMAForecaster."""
        return joblib.load(path)
