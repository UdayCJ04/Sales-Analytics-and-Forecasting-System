"""Model eligibility rules and adaptive univariate forecaster adapters."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from src.forecasting.baselines import NaiveForecaster, SeasonalNaiveForecaster
from src.forecasting.validation import SuitabilityReport
from src.models.arima_model import check_stationarity

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelEligibility:
    """Documents whether a candidate model is eligible and why."""

    model_name: str
    eligible: bool
    reason: str
    supports_intervals: bool


def _xgb_config_for_frequency(freq: str) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Return adaptive lags, rolling windows, and minimum training rows per frequency."""
    if freq == "D":
        return (1, 2, 3, 7, 14), (7, 14), 24
    if freq == "W":
        return (1, 2, 4, 8), (4, 8), 18
    # Monthly ("M")
    return (1, 2, 3, 6), (3, 6), 16


def determine_eligible_models(
    suitability: SuitabilityReport,
    min_train_obs: int,
) -> list[ModelEligibility]:
    """Select eligible candidate models and explain exclusions transparently."""
    if not suitability.is_suitable:
        reason = "; ".join(suitability.blocking_reasons) or "Dataset failed suitability checks."
        return [
            ModelEligibility("Naive", False, reason, False),
            ModelEligibility("Seasonal Naive", False, reason, False),
            ModelEligibility("ARIMA", False, reason, True),
            ModelEligibility("SARIMA", False, reason, True),
            ModelEligibility("XGBoost", False, reason, False),
        ]

    freq = suitability.detected_frequency
    s = suitability.seasonal_period
    results: list[ModelEligibility] = []

    # 1. Naive baseline
    results.append(
        ModelEligibility(
            model_name="Naive",
            eligible=True,
            reason="Always eligible when series has >= 8 valid observations.",
            supports_intervals=False,
        )
    )

    # 2. Seasonal Naive
    if suitability.is_constant:
        results.append(ModelEligibility("Seasonal Naive", False, "Excluded: series is constant (zero variance).", False))
    elif s is None or s < 2:
        results.append(ModelEligibility("Seasonal Naive", False, "Excluded: no seasonal period defined for this frequency.", False))
    elif suitability.missing_period_ratio > 0.05:
        results.append(
            ModelEligibility(
                "Seasonal Naive",
                False,
                f"Excluded: {suitability.remaining_missing_periods} unfilled gaps ({suitability.missing_period_ratio * 100:.1f}%) misalign seasonal lags.",
                False,
            )
        )
    elif min_train_obs < s:
        results.append(
            ModelEligibility(
                "Seasonal Naive",
                False,
                f"Excluded: earliest training fold has {min_train_obs} periods, needing >= {s} for one seasonal cycle.",
                False,
            )
        )
    else:
        results.append(
            ModelEligibility(
                "Seasonal Naive",
                True,
                f"Eligible using seasonal cycle s={s} {suitability.period_unit}.",
                False,
            )
        )

    # 3. ARIMA
    if suitability.is_constant:
        results.append(ModelEligibility("ARIMA", False, "Excluded: series is constant (zero variance).", True))
    elif min_train_obs < 15:
        results.append(
            ModelEligibility(
                "ARIMA",
                False,
                f"Excluded: earliest training fold has {min_train_obs} periods (minimum 15 required for ARIMA).",
                True,
            )
        )
    else:
        results.append(
            ModelEligibility(
                "ARIMA",
                True,
                f"Eligible ({min_train_obs} training periods >= 15) with native 95% intervals.",
                True,
            )
        )

    # 4. SARIMA
    if suitability.is_constant:
        results.append(ModelEligibility("SARIMA", False, "Excluded: series is constant (zero variance).", True))
    elif s is None or s not in (7, 12):
        results.append(
            ModelEligibility(
                "SARIMA",
                False,
                f"Excluded: seasonal period s={s} exceeds tractable state-space SARIMAX limits; Seasonal Naive/XGBoost handle this cycle.",
                True,
            )
        )
    elif suitability.missing_period_ratio > 0.05:
        results.append(
            ModelEligibility(
                "SARIMA",
                False,
                f"Excluded: {suitability.remaining_missing_periods} unfilled gaps ({suitability.missing_period_ratio * 100:.1f}%) distort seasonal lags.",
                True,
            )
        )
    elif min_train_obs < 3 * s:
        results.append(
            ModelEligibility(
                "SARIMA",
                False,
                f"Excluded: earliest training fold has {min_train_obs} periods; >= {3 * s} (3 seasonal cycles) required.",
                True,
            )
        )
    else:
        results.append(
            ModelEligibility(
                "SARIMA",
                True,
                f"Eligible with s={s} ({min_train_obs} training periods >= {3 * s}) and native 95% intervals.",
                True,
            )
        )

    # 5. Univariate XGBoost
    _, _, min_xgb = _xgb_config_for_frequency(freq)
    if suitability.is_constant:
        results.append(ModelEligibility("XGBoost", False, "Excluded: series is constant (zero variance).", False))
    elif min_train_obs < min_xgb:
        results.append(
            ModelEligibility(
                "XGBoost",
                False,
                f"Excluded: earliest training fold has {min_train_obs} periods; >= {min_xgb} required for lag/rolling features.",
                False,
            )
        )
    else:
        results.append(
            ModelEligibility(
                "XGBoost",
                True,
                f"Eligible ({min_train_obs} training periods >= {min_xgb}) using causal lags, rolling stats, and calendar features.",
                False,
            )
        )

    return results


class GenericARIMAAdapter:
    """Frequency-agnostic univariate ARIMA(p, d, q) wrapper reusing stationarity diagnostics."""

    model_name = "ARIMA"
    supports_intervals = True

    def __init__(self, clip_non_negative: bool = True) -> None:
        self.clip_non_negative = clip_non_negative
        self.fitted_result_: Any = None
        self.selected_order_: tuple[int, int, int] | None = None

    def fit(self, train_df: pd.DataFrame) -> "GenericARIMAAdapter":
        arr = train_df["total_sales"].to_numpy(dtype=float)
        idx_series = pd.Series(arr)

        if len(arr) >= 20:
            try:
                d = int(check_stationarity(idx_series)["recommended_d"])
            except Exception:
                d = 1
        else:
            d = 1

        candidates = [(1, d, 0), (1, d, 1), (2, d, 1), (2, d, 2)]
        best_aic = float("inf")
        best_res = None
        best_order = (1, d, 1)

        for cand in candidates:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = ARIMA(arr, order=cand).fit()
                if np.isfinite(res.aic) and res.aic < best_aic:
                    best_aic = float(res.aic)
                    best_res = res
                    best_order = cand
            except Exception:
                continue

        if best_res is None:
            raise RuntimeError("ARIMA failed to converge on any candidate order.")

        self.fitted_result_ = best_res
        self.selected_order_ = best_order
        return self

    def predict(self, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fc = self.fitted_result_.get_forecast(steps=steps)
        mean_pred = np.asarray(fc.predicted_mean, dtype=float)
        conf = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
        lower = conf[:, 0]
        upper = conf[:, 1]
        if self.clip_non_negative:
            mean_pred = np.clip(mean_pred, 0.0, None)
            lower = np.clip(lower, 0.0, None)
            upper = np.clip(upper, 0.0, None)
        return mean_pred, lower, upper


class GenericSARIMAAdapter:
    """Frequency-agnostic SARIMA(p, d, q)(P, D, Q, s) wrapper for Daily (s=7) & Monthly (s=12)."""

    model_name = "SARIMA"
    supports_intervals = True

    def __init__(self, seasonal_period: int, clip_non_negative: bool = True) -> None:
        self.seasonal_period = int(seasonal_period)
        self.clip_non_negative = clip_non_negative
        self.fitted_result_: Any = None
        self.selected_order_: tuple[int, int, int] | None = None
        self.selected_seasonal_order_: tuple[int, int, int, int] | None = None

    def fit(self, train_df: pd.DataFrame) -> "GenericSARIMAAdapter":
        arr = train_df["total_sales"].to_numpy(dtype=float)
        s = self.seasonal_period
        d = 1
        if len(arr) >= 20:
            try:
                d = int(check_stationarity(pd.Series(arr))["recommended_d"])
            except Exception:
                d = 1

        candidates = [
            ((1, d, 1), (1, 1, 0, s)),
            ((1, d, 1), (1, 1, 1, s)),
            ((2, d, 1), (1, 1, 0, s)),
        ]
        best_aic = float("inf")
        best_res = None
        best_pair = candidates[0]

        for ord_c, seas_c in candidates:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = SARIMAX(
                        arr,
                        order=ord_c,
                        seasonal_order=seas_c,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False)
                if np.isfinite(res.aic) and res.aic < best_aic:
                    best_aic = float(res.aic)
                    best_res = res
                    best_pair = (ord_c, seas_c)
            except Exception:
                continue

        if best_res is None:
            raise RuntimeError("SARIMA failed to converge on any candidate seasonal order.")

        self.fitted_result_ = best_res
        self.selected_order_, self.selected_seasonal_order_ = best_pair
        return self

    def predict(self, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fc = self.fitted_result_.get_forecast(steps=steps)
        mean_pred = np.asarray(fc.predicted_mean, dtype=float)
        conf = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
        lower = conf[:, 0]
        upper = conf[:, 1]
        if self.clip_non_negative:
            mean_pred = np.clip(mean_pred, 0.0, None)
            lower = np.clip(lower, 0.0, None)
            upper = np.clip(upper, 0.0, None)
        return mean_pred, lower, upper


class GenericXGBoostAdapter:
    """Adaptive univariate XGBoost forecaster using only causal lags, rolling stats, and dates."""

    model_name = "XGBoost"
    supports_intervals = False

    def __init__(self, freq: str, clip_non_negative: bool = True, random_state: int = 42) -> None:
        self.freq = freq
        self.clip_non_negative = clip_non_negative
        self.random_state = random_state
        self.lags, self.rolling_windows, _ = _xgb_config_for_frequency(freq)
        self.feature_cols_: list[str] = []
        self.model_: XGBRegressor | None = None
        self.history_tail_: pd.DataFrame | None = None

    def _build_features(self, df: pd.DataFrame, drop_na: bool) -> pd.DataFrame:
        out = df[["date", "total_sales"]].sort_values("date").reset_index(drop=True).copy()
        dt = pd.to_datetime(out["date"])

        out["month"] = dt.dt.month.astype("int8")
        out["quarter"] = dt.dt.quarter.astype("int8")
        out["month_sin"] = np.sin(2.0 * np.pi * (out["month"] - 1) / 12.0)
        out["month_cos"] = np.cos(2.0 * np.pi * (out["month"] - 1) / 12.0)
        cal_cols = ["month", "quarter", "month_sin", "month_cos"]

        if self.freq == "D":
            out["day_of_week"] = dt.dt.dayofweek.astype("int8")
            out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
            out["day"] = dt.dt.day.astype("int8")
            cal_cols.extend(["day_of_week", "is_weekend", "day"])
        elif self.freq == "W":
            out["week_of_year"] = dt.dt.isocalendar().week.astype("int16")
            cal_cols.append("week_of_year")

        past = out["total_sales"].shift(1)
        lag_cols: list[str] = []
        for lag in self.lags:
            col = f"lag_{lag}"
            out[col] = out["total_sales"].shift(lag)
            lag_cols.append(col)

        for w in self.rolling_windows:
            m_col = f"roll_mean_{w}"
            s_col = f"roll_std_{w}"
            out[m_col] = past.rolling(w, min_periods=w).mean()
            out[s_col] = past.rolling(w, min_periods=w).std().fillna(0.0)
            lag_cols.extend([m_col, s_col])

        self.feature_cols_ = cal_cols + lag_cols
        if drop_na:
            out = out.dropna(subset=self.feature_cols_ + ["total_sales"]).reset_index(drop=True)
        return out

    def fit(self, train_df: pd.DataFrame) -> "GenericXGBoostAdapter":
        feat = self._build_features(train_df, drop_na=True)
        if len(feat) < 8:
            raise ValueError(f"Insufficient training rows after lag warm-up ({len(feat)} rows).")

        X = feat[self.feature_cols_]
        y = feat["total_sales"].to_numpy(dtype=float)

        self.model_ = XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=self.random_state,
            n_jobs=1,
        )
        self.model_.fit(X, y, verbose=False)
        keep_n = max(max(self.lags), max(self.rolling_windows)) + 5
        self.history_tail_ = train_df[["date", "total_sales"]].sort_values("date").tail(keep_n).copy()
        return self

    def predict(self, future_dates: pd.DatetimeIndex | pd.Series) -> np.ndarray:
        if self.model_ is None or self.history_tail_ is None:
            raise RuntimeError("GenericXGBoostAdapter must be fitted before calling predict().")

        buffer = self.history_tail_.copy().reset_index(drop=True)
        buffer["date"] = pd.to_datetime(buffer["date"])
        keep_n = len(buffer)

        preds: list[float] = []
        for next_dt in pd.to_datetime(future_dates):
            next_row = pd.DataFrame({"date": [next_dt], "total_sales": [np.nan]})
            combined = pd.concat([buffer, next_row], ignore_index=True)
            feat = self._build_features(combined, drop_na=False)
            X_next = feat.iloc[[-1]][self.feature_cols_]
            y_hat = float(self.model_.predict(X_next)[0])
            if self.clip_non_negative:
                y_hat = max(0.0, y_hat)
            preds.append(y_hat)
            next_row["total_sales"] = y_hat
            buffer = pd.concat([buffer, next_row], ignore_index=True).tail(keep_n).reset_index(drop=True)

        return np.asarray(preds, dtype=float)


def build_candidate_forecaster(
    model_name: str,
    suitability: SuitabilityReport,
) -> Any:
    """Instantiate a candidate forecaster configured for the dataset's frequency and scale."""
    clip = not suitability.has_negative_values
    if model_name == "Naive":
        return NaiveForecaster()
    if model_name == "Seasonal Naive":
        assert suitability.seasonal_period is not None
        return SeasonalNaiveForecaster(seasonal_period=suitability.seasonal_period)
    if model_name == "ARIMA":
        return GenericARIMAAdapter(clip_non_negative=clip)
    if model_name == "SARIMA":
        assert suitability.seasonal_period is not None
        return GenericSARIMAAdapter(seasonal_period=suitability.seasonal_period, clip_non_negative=clip)
    if model_name == "XGBoost":
        return GenericXGBoostAdapter(freq=suitability.detected_frequency, clip_non_negative=clip)
    raise ValueError(f"Unknown model_name: {model_name}")
