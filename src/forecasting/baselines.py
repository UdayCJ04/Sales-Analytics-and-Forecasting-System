"""Baseline forecasting models (Naive and Seasonal Naive) for generic time series."""

from __future__ import annotations

import numpy as np
import pandas as pd


class NaiveForecaster:
    """Forecasts all future periods equal to the last observed historical value."""

    model_name = "Naive"
    supports_intervals = False

    def __init__(self) -> None:
        self.last_value_: float | None = None

    def fit(self, train_values: np.ndarray | pd.Series) -> "NaiveForecaster":
        arr = np.asarray(train_values, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            raise ValueError("Cannot fit NaiveForecaster on an empty series.")
        self.last_value_ = float(arr[-1])
        return self

    def predict(self, steps: int) -> np.ndarray:
        if self.last_value_ is None:
            raise RuntimeError("NaiveForecaster must be fitted before calling predict().")
        if steps <= 0:
            raise ValueError("steps must be positive.")
        return np.full(shape=steps, fill_value=self.last_value_, dtype=float)


class SeasonalNaiveForecaster:
    """Forecasts future periods by repeating the last observed seasonal cycle."""

    model_name = "Seasonal Naive"
    supports_intervals = False

    def __init__(self, seasonal_period: int) -> None:
        if seasonal_period < 2:
            raise ValueError("seasonal_period must be >= 2 for SeasonalNaiveForecaster.")
        self.seasonal_period = int(seasonal_period)
        self.last_cycle_: np.ndarray | None = None

    def fit(self, train_values: np.ndarray | pd.Series) -> "SeasonalNaiveForecaster":
        arr = np.asarray(train_values, dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) < self.seasonal_period:
            raise ValueError(
                f"SeasonalNaiveForecaster requires at least {self.seasonal_period} observations, got {len(arr)}."
            )
        self.last_cycle_ = arr[-self.seasonal_period :].copy()
        return self

    def predict(self, steps: int) -> np.ndarray:
        if self.last_cycle_ is None:
            raise RuntimeError("SeasonalNaiveForecaster must be fitted before calling predict().")
        if steps <= 0:
            raise ValueError("steps must be positive.")
        reps = int(np.ceil(steps / self.seasonal_period))
        tiled = np.tile(self.last_cycle_, reps)
        return tiled[:steps].astype(float)
