"""Tests for Milestone 2 suitability assessment, chronological CV, and metrics."""

import numpy as np
import pandas as pd

from src.data.generic_ingestion import (
    DatasetMapping,
    PreparationOptions,
    prepare_standardized_dataset,
)
from src.forecasting.validation import (
    assess_forecast_reliability,
    assess_forecast_suitability,
    build_chronological_cv_splits,
    compute_forecast_metrics,
)


def _prepare_df(df: pd.DataFrame, date_col: str = "date", val_col: str = "sales", missing_strategy: str = "leave_gaps"):
    return prepare_standardized_dataset(
        df,
        DatasetMapping(date_col=date_col, sales_col=val_col, metric_label="Revenue"),
        PreparationOptions(missing_period_strategy=missing_strategy),
        file_hash="testhash",
        filename="test.csv",
    )


def test_suitability_blocks_subdaily_irregular_and_short_series() -> None:
    # Sub-daily hourly series
    hourly = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=24, freq="h").astype(str),
            "sales": np.arange(24, dtype=float) + 10.0,
        }
    )
    suit_hourly = assess_forecast_suitability(_prepare_df(hourly))
    assert not suit_hourly.is_suitable
    assert suit_hourly.is_subdaily
    assert any("sub-daily" in r.lower() for r in suit_hourly.blocking_reasons)

    # Irregular series
    irregular = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-04", "2024-01-19", "2024-01-23", "2024-02-10", "2024-02-13", "2024-03-01", "2024-03-05"],
            "sales": [10, 20, 30, 40, 50, 60, 70, 80],
        }
    )
    suit_irreg = assess_forecast_suitability(_prepare_df(irregular))
    assert not suit_irreg.is_suitable
    assert any("irregular" in r.lower() or "regular" in r.lower() for r in suit_irreg.blocking_reasons)

    # Too short (< 8 periods)
    short = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D").astype(str),
            "sales": [10.0, 12.0, 14.0, 16.0, 18.0],
        }
    )
    suit_short = assess_forecast_suitability(_prepare_df(short))
    assert not suit_short.is_suitable
    assert any("at least 8" in r.lower() for r in suit_short.blocking_reasons)


def test_suitability_flags_constant_and_zero_series() -> None:
    # Constant series constructed directly in PreparedDataset must be blocked by suitability
    valid_prep = _prepare_df(
        pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=20, freq="D").astype(str),
                "sales": np.arange(1, 21, dtype=float),
            }
        )
    )
    valid_prep.series_df["total_sales"] = 50.0
    suit_const = assess_forecast_suitability(valid_prep)
    assert not suit_const.is_suitable
    assert suit_const.suitability_state == "Invalid"
    assert suit_const.is_constant

    # Series with zero values gets Warning suitability state
    zero_df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=20, freq="D").astype(str),
            "sales": [0.0 if i % 5 == 0 else float(10 + i) for i in range(20)],
        }
    )
    suit_zero = assess_forecast_suitability(_prepare_df(zero_df))
    assert suit_zero.is_suitable
    assert suit_zero.suitability_state == "Warning"
    assert suit_zero.has_zero_values

    # Two unique time periods -> Warning for ingestion, Invalid for forecasting
    two_periods = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "sales": [10.0, 20.0]})
    prep_two = _prepare_df(two_periods)
    assert prep_two.validation_report.validation_state == "Warning"
    suit_two = assess_forecast_suitability(prep_two)
    assert not suit_two.is_suitable
    assert suit_two.suitability_state == "Invalid"
    assert any("2 unique time periods" in r for r in suit_two.blocking_reasons)

    # Severe unfilled gaps (>20% missing) blocks forecasting
    sparse_daily = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07", "2024-01-25", "2024-01-26"],
            "sales": [float(10 + i) for i in range(9)],
        }
    )
    suit_sparse = assess_forecast_suitability(_prepare_df(sparse_daily, missing_strategy="leave_gaps"))
    assert not suit_sparse.is_suitable
    assert any("missing" in r.lower() for r in suit_sparse.blocking_reasons)


def test_rolling_origin_cv_splits_and_holdout_fallback() -> None:
    # Long series uses expanding-window rolling-origin CV
    splits_long, desc_long = build_chronological_cv_splits(n_obs=90, horizon=14)
    assert len(splits_long) == 3
    assert "Expanding-window" in desc_long
    for idx in range(len(splits_long) - 1):
        assert splits_long[idx][0] < splits_long[idx + 1][0]
        assert splits_long[idx][1] <= splits_long[idx + 1][0]

    # Short series falls back to single chronological holdout
    splits_short, desc_short = build_chronological_cv_splits(n_obs=12, horizon=7)
    assert len(splits_short) == 1
    assert "Chronological holdout" in desc_short
    assert splits_short[0][0] < splits_short[0][1] == 12


def test_compute_forecast_metrics_handles_zero_actuals_honestly() -> None:
    y_true = np.array([100.0, 0.0, 200.0])
    y_pred = np.array([110.0, 10.0, 190.0])
    m = compute_forecast_metrics(y_true, y_pred)
    assert m["mae"] == 10.0
    assert m["wape"] == 10.0  # (10 + 10 + 10) / 300 * 100
    assert m["mape"] is None
    assert "zero" in m["mape_note"].lower()

    # Non-zero series computes valid MAPE
    m_nz = compute_forecast_metrics(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert m_nz["mape"] == 10.0
    assert m_nz["wape"] == 10.0


def test_reliability_assessment_tiers() -> None:
    # Strong validation evidence: >= 30 obs, >= 2 folds, >= 2 cycles, low WAPE, short horizon
    strong_df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=60, freq="D").astype(str),
            "sales": [100.0 + i for i in range(60)],
        }
    )
    suit_strong = assess_forecast_suitability(_prepare_df(strong_df))
    comp_strong = pd.DataFrame(
        [{"model_name": "ARIMA", "folds_evaluated": 3, "wape": 4.2, "rmse": 5.0}]
    )
    rel_strong = assess_forecast_reliability(suit_strong, comp_strong, "ARIMA", horizon_periods=14)
    assert rel_strong.tier == "Strong validation evidence"

    # Limited validation evidence: 1 fold and long horizon relative to history
    short_df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=16, freq="D").astype(str),
            "sales": [100.0 + i for i in range(16)],
        }
    )
    suit_lim = assess_forecast_suitability(_prepare_df(short_df))
    comp_lim = pd.DataFrame(
        [{"model_name": "Naive", "folds_evaluated": 1, "wape": 8.0, "rmse": 10.0}]
    )
    rel_lim = assess_forecast_reliability(suit_lim, comp_lim, "Naive", horizon_periods=14)
    assert rel_lim.tier == "Limited validation evidence"

    # Insufficient historical information: unsuitable dataset
    tiny_df = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "sales": [10.0, 20.0]})
    suit_tiny = assess_forecast_suitability(_prepare_df(tiny_df))
    rel_tiny = assess_forecast_reliability(suit_tiny, pd.DataFrame(), None, horizon_periods=7)
    assert rel_tiny.tier == "Insufficient historical information"
