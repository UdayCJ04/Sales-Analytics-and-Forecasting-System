"""Unit tests verifying Stage 5 feature engineering and zero future-data leakage."""

import numpy as np
import pandas as pd

from src.features.feature_engineering import FEATURE_COLUMNS, build_daily_features


def _make_synthetic_daily(n_days: int = 60) -> pd.DataFrame:
    dates = pd.date_range("2016-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "total_sales": np.arange(100, 100 + n_days, dtype=float) * 10.0,
            "total_onpromotion": np.arange(n_days, dtype=int) * 2,
            "dcoilwtico": np.linspace(40.0, 50.0, n_days),
            "is_holiday": [1 if i % 15 == 0 else 0 for i in range(n_days)],
            "is_national_holiday": [1 if i % 30 == 0 else 0 for i in range(n_days)],
            "is_regional_holiday": [0] * n_days,
            "is_local_holiday": [0] * n_days,
            "is_event": [0] * n_days,
            "is_work_day": [0] * n_days,
            "holiday_event_count": [1 if i % 15 == 0 else 0 for i in range(n_days)],
            "is_closed_day": [0] * n_days,
        }
    )


def test_build_daily_features_columns_and_no_nans() -> None:
    df = _make_synthetic_daily(60)
    feat_df = build_daily_features(df, drop_na=True)
    # 30-day rolling window + shift(1) drops first 30 rows -> 30 rows remain
    assert len(feat_df) == 30
    for col in FEATURE_COLUMNS:
        assert col in feat_df.columns
        assert feat_df[col].isna().sum() == 0


def test_no_future_data_leakage() -> None:
    """Mutating target/promo/oil at date t..end must not change features at date <= t."""
    base = _make_synthetic_daily(50)
    perturbed = base.copy()
    cutoff = 40
    perturbed.loc[cutoff:, "total_sales"] = 9_999_999.0
    perturbed.loc[cutoff:, "total_onpromotion"] = 999_999
    perturbed.loc[cutoff:, "dcoilwtico"] = 999.0

    feat_base = build_daily_features(base, drop_na=False)
    feat_pert = build_daily_features(perturbed, drop_na=False)

    # Check row `cutoff` itself and all earlier rows: none of the features at <= cutoff may change.
    cols_to_check = [c for c in FEATURE_COLUMNS if c not in {"is_closed_day"}]
    pd.testing.assert_frame_equal(
        feat_base.loc[:cutoff, cols_to_check],
        feat_pert.loc[:cutoff, cols_to_check],
    )
