"""Unit tests for Stage 7 XGBoost forecaster and recursive multi-step prediction."""

import numpy as np
import pandas as pd

from src.features.feature_engineering import build_daily_features
from src.models.xgboost_model import XGBoostForecaster


def _make_daily_dataset(n_days: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2016-01-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)
    sales = 4000.0 + 10.0 * t + 700.0 * np.sin(2.0 * np.pi * t / 7.0)
    return pd.DataFrame(
        {
            "date": dates,
            "total_sales": sales,
            "total_onpromotion": [100 + int(i % 7) * 10 for i in range(n_days)],
            "dcoilwtico": np.linspace(45.0, 52.0, n_days),
            "is_holiday": [1 if i % 20 == 0 else 0 for i in range(n_days)],
            "is_national_holiday": [0] * n_days,
            "is_regional_holiday": [0] * n_days,
            "is_local_holiday": [0] * n_days,
            "is_event": [0] * n_days,
            "is_work_day": [0] * n_days,
            "holiday_event_count": [1 if i % 20 == 0 else 0 for i in range(n_days)],
            "is_closed_day": [0] * n_days,
        }
    )


def test_xgboost_fit_and_recursive_forecast_is_leak_free() -> None:
    raw_daily = _make_daily_dataset(120)
    history = raw_daily.iloc[:100].copy()
    future_with_actual = raw_daily.iloc[100:].copy()
    future_perturbed = future_with_actual.copy()
    future_perturbed["total_sales"] = 999_999_999.0  # Must be ignored by predict_recursive

    feat_hist = build_daily_features(history, drop_na=True)
    train_feat = feat_hist.iloc[:-15]
    val_feat = feat_hist.iloc[-15:]

    model = XGBoostForecaster(n_estimators=50, max_depth=3).fit(train_feat, val_feat)
    fc_a = model.predict_recursive(history, future_with_actual)
    fc_b = model.predict_recursive(history, future_perturbed)

    assert len(fc_a) == 20
    assert (fc_a["predicted_sales"] >= 0).all()
    pd.testing.assert_frame_equal(fc_a, fc_b)
    assert model.feature_importance_ is not None and not model.feature_importance_.empty
