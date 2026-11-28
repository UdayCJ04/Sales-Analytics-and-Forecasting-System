"""XGBoost regression forecaster with chronological validation and recursive prediction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.features.feature_engineering import FEATURE_COLUMNS, build_daily_features

logger = logging.getLogger(__name__)


class XGBoostForecaster:
    """Gradient-boosted tree forecaster using leak-free time-series features.

    Assumptions & Limitations:
    - Tree ensembles excel at non-linear interactions (holidays, day-of-week,
      promotions, and lagged momentum), but cannot extrapolate linear trends
      beyond values seen in training unless supported by recent lags.
    - Multi-step forecasting feeds predicted sales back into lag/rolling features
      recursively, so forecast uncertainty grows over longer horizons (30/60/90 days).
    """

    def __init__(
        self,
        random_state: int = 42,
        n_estimators: int = 600,
        learning_rate: float = 0.03,
        max_depth: int = 5,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
    ) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.feature_cols: list[str] = list(FEATURE_COLUMNS)
        self.model_: XGBRegressor | None = None
        self.val_residual_std_: float = 0.0
        self.feature_importance_: pd.DataFrame | None = None

    def fit(
        self,
        train_features_df: pd.DataFrame,
        val_features_df: pd.DataFrame | None = None,
        target_col: str = "total_sales",
    ) -> "XGBoostForecaster":
        """Fit XGBRegressor on chronological training data with optional validation early stopping."""
        X_train = train_features_df[self.feature_cols]
        y_train = train_features_df[target_col].to_numpy(dtype=float)

        params: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "objective": "reg:squarederror",
            "random_state": self.random_state,
            "n_jobs": -1,
        }

        if val_features_df is not None and not val_features_df.empty:
            X_val = val_features_df[self.feature_cols]
            y_val = val_features_df[target_col].to_numpy(dtype=float)
            self.model_ = XGBRegressor(**params, early_stopping_rounds=40)
            self.model_.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            val_preds = np.clip(self.model_.predict(X_val), 0.0, None)
            self.val_residual_std_ = float(np.std(y_val - val_preds))
        else:
            self.model_ = XGBRegressor(**params)
            self.model_.fit(X_train, y_train, verbose=False)
            train_preds = np.clip(self.model_.predict(X_train), 0.0, None)
            self.val_residual_std_ = float(np.std(y_train - train_preds))

        self.feature_importance_ = (
            pd.DataFrame(
                {
                    "feature": self.feature_cols,
                    "importance": self.model_.feature_importances_,
                }
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        logger.info("Fitted XGBoostForecaster (val_residual_std=%.2f)", self.val_residual_std_)
        return self

    def predict_one_step(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Predict 1-day-ahead sales given precomputed leak-free features."""
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before calling predict_one_step().")
        preds = np.clip(self.model_.predict(features_df[self.feature_cols]), 0.0, None)
        return pd.DataFrame(
            {
                "date": pd.to_datetime(features_df["date"]).values,
                "predicted_sales": preds,
            }
        )

    def predict_recursive(
        self,
        history_daily_df: pd.DataFrame,
        future_exog_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Forecast multiple steps ahead recursively using only past/predicted sales.

        Parameters
        ----------
        history_daily_df:
            Known daily sales history up to the forecast origin ``T`` (must have
            at least 35 recent rows so 30-day rolling features are populated).
        future_exog_df:
            Future dates (``T+1 ... T+H``) with known calendar/holiday columns and
            assumed/known ``total_onpromotion`` & ``dcoilwtico``. Any ``total_sales``
            column in ``future_exog_df`` is ignored to prevent data leakage.
        """
        if self.model_ is None:
            raise RuntimeError("Model must be fitted before calling predict_recursive().")

        # Keep a rolling window of recent history for fast feature recomputation.
        buffer = (
            history_daily_df.sort_values("date")
            .tail(60)
            .copy()
            .reset_index(drop=True)
        )
        buffer["date"] = pd.to_datetime(buffer["date"])

        future_rows = future_exog_df.sort_values("date").copy().reset_index(drop=True)
        future_rows["date"] = pd.to_datetime(future_rows["date"])
        if "total_sales" in future_rows.columns:
            future_rows = future_rows.drop(columns=["total_sales"])

        predictions: list[dict[str, Any]] = []
        for step_idx in range(len(future_rows)):
            next_row = future_rows.iloc[[step_idx]].copy()
            next_row["total_sales"] = np.nan  # Never expose future actuals

            combined = pd.concat([buffer, next_row], ignore_index=True)
            feat_frame = build_daily_features(combined, drop_na=False)
            X_next = feat_frame.iloc[[-1]][self.feature_cols]

            if next_row["is_closed_day"].iloc[0] == 1:
                y_hat = 0.0
            else:
                y_hat = float(np.clip(self.model_.predict(X_next)[0], 0.0, None))

            # Approximate interval widens with sqrt(horizon) under random-walk error scaling
            margin = 1.96 * self.val_residual_std_ * np.sqrt(1.0 + 0.05 * step_idx)
            predictions.append(
                {
                    "date": next_row["date"].iloc[0],
                    "predicted_sales": y_hat,
                    "lower_ci": max(0.0, y_hat - margin),
                    "upper_ci": max(0.0, y_hat + margin),
                }
            )

            next_row["total_sales"] = y_hat
            buffer = pd.concat([buffer, next_row], ignore_index=True).tail(60).reset_index(drop=True)

        return pd.DataFrame(predictions)

    def save(self, path: Path) -> Path:
        """Persist fitted XGBoostForecaster to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "XGBoostForecaster":
        """Load a saved XGBoostForecaster."""
        return joblib.load(path)


def build_future_exog_frame(
    last_history_df: pd.DataFrame,
    horizon_days: int,
    holidays_daily: pd.DataFrame,
    known_test_exog: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Construct future calendar, holiday, and baseline promo/oil rows for H days."""
    last_date = pd.to_datetime(last_history_df["date"]).max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    future = pd.DataFrame({"date": future_dates})

    baseline_promo = float(last_history_df.sort_values("date").tail(14)["total_onpromotion"].mean())
    baseline_oil = float(last_history_df.sort_values("date").iloc[-1]["dcoilwtico"])

    future["total_onpromotion"] = baseline_promo
    future["dcoilwtico"] = baseline_oil
    future["is_closed_day"] = ((future["date"].dt.month == 12) & (future["date"].dt.day == 25)).astype("int8")

    if known_test_exog is not None and not known_test_exog.empty:
        kdf = known_test_exog.copy()
        kdf["date"] = pd.to_datetime(kdf["date"])
        future = future.merge(
            kdf[["date", "total_onpromotion", "dcoilwtico"]],
            on="date",
            how="left",
            suffixes=("", "_known"),
        )
        future["total_onpromotion"] = future["total_onpromotion_known"].fillna(future["total_onpromotion"])
        future["dcoilwtico"] = future["dcoilwtico_known"].fillna(future["dcoilwtico"])
        future = future.drop(columns=["total_onpromotion_known", "dcoilwtico_known"])

    hol = holidays_daily.copy()
    hol["date"] = pd.to_datetime(hol["date"])
    future = future.merge(hol, on="date", how="left")
    for col in (
        "holiday_event_count",
        "is_holiday",
        "is_national_holiday",
        "is_regional_holiday",
        "is_local_holiday",
        "is_event",
        "is_work_day",
    ):
        future[col] = future[col].fillna(0).astype("int8")
    future["holiday_descriptions"] = future["holiday_descriptions"].fillna("None")
    return future
