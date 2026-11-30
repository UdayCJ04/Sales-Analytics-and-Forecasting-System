"""Tests for Milestone 1 generic analytics and metric-aware visualizations."""

import pandas as pd
import pytest

from src.analysis.generic_analytics import (
    build_generic_insights,
    compute_dimension_breakdown,
    compute_dimension_trends,
    compute_generic_kpis,
    compute_generic_seasonality,
    compute_generic_trend_views,
    compute_growth_and_trend_metrics,
)
from src.data.generic_ingestion import (
    DatasetMapping,
    PreparationOptions,
    prepare_standardized_dataset,
)
from src.visualization.plots import plotly_generic_dimension_bar, plotly_generic_trend


def _prepare_sample(include_optionals: bool = True):
    dates = pd.date_range("2024-01-01", periods=45, freq="D").strftime("%Y-%m-%d").tolist()
    if include_optionals:
        rows = []
        for idx, d in enumerate(dates):
            rows.append({"dt": d, "rev": 100.0 + idx, "prod": "Coffee", "shop": "Downtown"})
            rows.append({"dt": d, "rev": 50.0 + idx, "prod": "Tea", "shop": "Airport"})
        raw_df = pd.DataFrame(rows)
        mapping = DatasetMapping(
            date_col="dt",
            sales_col="rev",
            category_col="prod",
            store_col="shop",
            metric_label="Net Revenue",
        )
    else:
        raw_df = pd.DataFrame({"dt": dates, "rev": [150.0 + i for i in range(len(dates))]})
        mapping = DatasetMapping(date_col="dt", sales_col="rev", metric_label="Units Sold")

    return prepare_standardized_dataset(
        raw_df,
        mapping,
        PreparationOptions(),
        file_hash="testhash",
        filename="sample.csv",
    )


def test_generic_analytics_with_optional_columns() -> None:
    prep = _prepare_sample(include_optionals=True)
    kpis = compute_generic_kpis(prep)
    assert kpis["metric_label"] == "Net Revenue"
    assert kpis["observation_count"] == 45
    assert kpis["record_count"] == 90
    assert kpis["has_category"] is True
    assert kpis["has_store"] is True
    assert kpis["detected_frequency"] == "D"

    trends = compute_generic_trend_views(prep.series_df, kpis["detected_frequency"])
    assert not trends["weekly_trend"].empty
    assert not trends["monthly_trend"].empty

    seasonality = compute_generic_seasonality(prep.series_df, kpis["detected_frequency"])
    assert len(seasonality["monthly_summary"]) == 2
    assert len(seasonality["dow_summary"]) == 7

    cat_df = compute_dimension_breakdown(prep.detail_df, "category")
    store_df = compute_dimension_breakdown(prep.detail_df, "store")
    assert cat_df.iloc[0]["category"] == "Coffee"
    assert store_df.iloc[0]["store"] == "Downtown"
    assert cat_df["share_pct"].sum() == pytest.approx(100.0)

    insights = build_generic_insights(kpis, seasonality, category_df=cat_df, store_df=store_df)
    assert any("Net Revenue" in line for line in insights)
    assert any("Coffee" in line for line in insights)

    fig_trend = plotly_generic_trend(
        trends["native_trend"],
        metric_label="Net Revenue",
        rolling_label=trends["rolling_label"],
        frequency_label=kpis["frequency_label"],
    )
    assert fig_trend.layout.yaxis.title.text == "Net Revenue"

    fig_bar = plotly_generic_dimension_bar(cat_df, "category", "Net Revenue")
    assert "Net Revenue" in fig_bar.layout.title.text


def test_generic_analytics_gracefully_handles_missing_optional_columns() -> None:
    prep = _prepare_sample(include_optionals=False)
    kpis = compute_generic_kpis(prep)
    assert kpis["has_category"] is False
    assert kpis["has_store"] is False
    assert kpis["metric_label"] == "Units Sold"

    with pytest.raises(ValueError, match="not present"):
        compute_dimension_breakdown(prep.detail_df, "category")

    seasonality = compute_generic_seasonality(prep.series_df, kpis["detected_frequency"])
    insights = build_generic_insights(kpis, seasonality, category_df=None, store_df=None)
    assert any("Units Sold" in line for line in insights)


def test_growth_zero_denominator_yoy_and_dimension_trends() -> None:
    # Multi-year monthly series starting at 0.0 -> pct_growth must be None (no zero-division)
    dates = pd.date_range("2023-01-31", periods=24, freq="ME").strftime("%Y-%m-%d").tolist()
    rows = []
    for idx, d in enumerate(dates):
        rows.append({"dt": d, "rev": 0.0 if idx == 0 else float(100 * idx), "cat": "Alpha", "loc": "Hub1"})
        rows.append({"dt": d, "rev": 0.0 if idx == 0 else float(25 * idx), "cat": "Beta", "loc": "Hub2"})

    prep = prepare_standardized_dataset(
        pd.DataFrame(rows),
        DatasetMapping("dt", "rev", category_col="cat", store_col="loc", metric_label="Revenue"),
        PreparationOptions(),
        file_hash="yoyhash",
        filename="yoy.csv",
    )
    kpis = compute_generic_kpis(prep)
    growth = compute_growth_and_trend_metrics(prep.series_df, kpis["detected_frequency"])
    assert growth["pct_growth"] is None
    assert growth["trend_direction"] == "Upward"
    assert growth["highest_period"]["value"] > growth["lowest_period"]["value"]

    trends = compute_generic_trend_views(prep.series_df, kpis["detected_frequency"])
    assert "rolling_std" in trends["native_trend"].columns

    seas = compute_generic_seasonality(prep.series_df, kpis["detected_frequency"])
    assert len(seas["yearly_summary"]) == 2
    assert seas["has_full_year_history"] is True

    cat_df = compute_dimension_breakdown(prep.detail_df, "category")
    cat_trends = compute_dimension_trends(prep.detail_df, "category", top_n=2)
    assert set(cat_trends["category"]) == {"Alpha", "Beta"}

    insights = build_generic_insights(kpis, seas, category_df=cat_df, growth_metrics=growth)
    assert any("Beta" in line for line in insights)  # Lowest category also reported
    assert any("Year-over-year" in line for line in insights)
