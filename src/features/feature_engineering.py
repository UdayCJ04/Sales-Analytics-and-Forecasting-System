"""Leak-free time-series feature engineering for daily total sales forecasting."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import load_settings

logger = logging.getLogger(__name__)

LAG_WINDOWS = (1, 2, 3, 7, 14, 21, 28)
ROLLING_WINDOWS = (7, 14, 30)

CALENDAR_FEATURE_COLS = [
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "quarter",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_new_year_day",
    "is_christmas_day",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]

HOLIDAY_FEATURE_COLS = [
    "is_holiday",
    "is_national_holiday",
    "is_regional_holiday",
    "is_local_holiday",
    "is_event",
    "is_work_day",
    "holiday_event_count",
    "is_closed_day",
]

EXOG_LAG_COLS = [
    "promo_lag_1",
    "promo_lag_7",
    "promo_rolling_7",
    "oil_lag_1",
    "oil_rolling_7",
]

SALES_LAG_COLS = (
    [f"sales_lag_{lag}" for lag in LAG_WINDOWS]
    + [f"sales_rolling_mean_{w}" for w in ROLLING_WINDOWS]
    + [f"sales_rolling_std_{w}" for w in (7, 30)]
    + ["sales_rolling_min_7", "sales_rolling_max_7", "sales_diff_1", "sales_diff_7"]
)

FEATURE_COLUMNS = CALENDAR_FEATURE_COLS + HOLIDAY_FEATURE_COLS + EXOG_LAG_COLS + SALES_LAG_COLS


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic calendar and cyclical time features from ``date``."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    out["year"] = dt.dt.year.astype("int32")
    out["month"] = dt.dt.month.astype("int8")
    out["day"] = dt.dt.day.astype("int8")
    out["day_of_week"] = dt.dt.dayofweek.astype("int8")
    out["week_of_year"] = dt.dt.isocalendar().week.astype("int16")
    out["quarter"] = dt.dt.quarter.astype("int8")
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
    out["is_month_start"] = dt.dt.is_month_start.astype("int8")
    out["is_month_end"] = dt.dt.is_month_end.astype("int8")
    out["is_new_year_day"] = ((out["month"] == 1) & (out["day"] == 1)).astype("int8")
    out["is_christmas_day"] = ((out["month"] == 12) & (out["day"] == 25)).astype("int8")

    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (out["month"] - 1) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (out["month"] - 1) / 12.0)
    return out


def add_causal_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly causal lag, rolling, and previous-period difference features.

    All sales, promotion, and oil features for day ``t`` use only observations
    at or before ``t - 1`` (via ``.shift(1)``) so no same-day or future data leaks.
    """
    out = df.sort_values("date").reset_index(drop=True).copy()

    past_sales = out["total_sales"].shift(1)
    for lag in LAG_WINDOWS:
        out[f"sales_lag_{lag}"] = out["total_sales"].shift(lag)

    for window in ROLLING_WINDOWS:
        out[f"sales_rolling_mean_{window}"] = past_sales.rolling(window, min_periods=window).mean()

    for window in (7, 30):
        out[f"sales_rolling_std_{window}"] = past_sales.rolling(window, min_periods=window).std()

    out["sales_rolling_min_7"] = past_sales.rolling(7, min_periods=7).min()
    out["sales_rolling_max_7"] = past_sales.rolling(7, min_periods=7).max()
    out["sales_diff_1"] = out["sales_lag_1"] - out["sales_lag_2"]
    out["sales_diff_7"] = out["sales_lag_1"] - out["total_sales"].shift(8)

    # Causal lagged promotion and oil indicators
    past_promo = out["total_onpromotion"].shift(1)
    out["promo_lag_1"] = past_promo
    out["promo_lag_7"] = out["total_onpromotion"].shift(7)
    out["promo_rolling_7"] = past_promo.rolling(7, min_periods=7).mean()

    past_oil = out["dcoilwtico"].shift(1)
    out["oil_lag_1"] = past_oil
    out["oil_rolling_7"] = past_oil.rolling(7, min_periods=7).mean()

    return out


def build_daily_features(daily_sales: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """Build the complete leak-free feature DataFrame for supervised forecasting."""
    df = daily_sales.sort_values("date").reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = add_calendar_features(df)
    df = add_causal_lag_and_rolling_features(df)

    if drop_na:
        df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return df


def run_feature_pipeline(settings_path: Path | None = None) -> Path:
    """Read preprocessed daily sales, engineer features, and save daily_features.csv."""
    settings = load_settings(settings_path)
    processed_dir: Path = settings["resolved_paths"]["processed_data_dir"]
    daily_path = processed_dir / "daily_sales.csv"
    if not daily_path.is_file():
        raise FileNotFoundError(
            f"Preprocessed daily sales file not found at {daily_path}. Run Stage 3 first."
        )

    daily_sales = pd.read_csv(daily_path, parse_dates=["date"])
    features_df = build_daily_features(daily_sales, drop_na=True)
    out_path = processed_dir / "daily_features.csv"
    features_df.to_csv(out_path, index=False)
    logger.info(
        "Feature engineering complete: %s rows, %s feature columns saved to %s",
        len(features_df),
        len(FEATURE_COLUMNS),
        out_path,
    )
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    saved_path = run_feature_pipeline()
    print(f"Saved features to: {saved_path}")
