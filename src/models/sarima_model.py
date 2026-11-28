"""SARIMA seasonal time-series forecasting model."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.arima_model import check_stationarity, format_forecast_output

logger = logging.getLogger(__name__)


class SARIMAForecaster:
    """Seasonal ARIMA(p, d, q)(P, D, Q, s) forecaster capturing weekly periodicity.

    Assumptions & Limitations:
    - Uses ``seasonal_period=7`` to capture the dominant weekly retail sales cycle
      (weekday troughs vs. Saturday/Sunday peaks).
    - Annual seasonality (``s=365``) is computationally intractable in state-space
      SARIMAX, so yearly holiday spikes (e.g., Dec 25 / Jan 1 drops) are not modeled
      purely by the seasonal period alone.
    """

    def __init__(
        self,
        order: tuple[int, int, int] | None = None,
        seasonal_order: tuple[int, int, int, int] | None = None,
        seasonal_period: int = 7,
    ) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self.seasonal_period = seasonal_period
        self.stationarity_report_: dict[str, Any] = {}
        self.selected_order_: tuple[int, int, int] | None = order
        self.selected_seasonal_order_: tuple[int, int, int, int] | None = seasonal_order
        self.fitted_result_: Any = None

    def fit(self, train_series: pd.Series) -> "SARIMAForecaster":
        """Fit SARIMA using explicit orders or fast AIC selection over compact seasonal grids."""
        series = train_series.asfreq("D")
        self.stationarity_report_ = check_stationarity(series)
        d = self.stationarity_report_["recommended_d"]
        s = self.seasonal_period

        if self.order is None or self.seasonal_order is None:
            candidates = [
                ((1, d, 1), (1, 1, 1, s)),
                ((2, d, 1), (1, 1, 1, s)),
                ((2, d, 2), (1, 1, 1, s)),
                ((1, d, 1), (1, 0, 1, s)),
            ]
            best_aic = float("inf")
            best_res = None
            best_pair = candidates[0]

            for ord_cand, seas_cand in candidates:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model = SARIMAX(
                            series,
                            order=ord_cand,
                            seasonal_order=seas_cand,
                            enforce_stationarity=False,
                            enforce_invertibility=False,
                        )
                        res = model.fit(disp=False)
                    if res.aic < best_aic:
                        best_aic = float(res.aic)
                        best_res = res
                        best_pair = (ord_cand, seas_cand)
                except Exception as exc:  # pragma: no cover - defensive fallback
                    logger.debug("SARIMA%s%s failed: %s", ord_cand, seas_cand, exc)

            if best_res is None:
                raise RuntimeError("All candidate SARIMA models failed to converge.")
            self.fitted_result_ = best_res
            self.selected_order_, self.selected_seasonal_order_ = best_pair
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(
                    series,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self.fitted_result_ = model.fit(disp=False)
            self.selected_order_ = self.order
            self.selected_seasonal_order_ = self.seasonal_order

        logger.info(
            "Fitted SARIMA%s%s (AIC=%.2f)",
            self.selected_order_,
            self.selected_seasonal_order_,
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
        """Persist fitted SARIMA forecaster to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "SARIMAForecaster":
        """Load a saved SARIMAForecaster."""
        return joblib.load(path)
