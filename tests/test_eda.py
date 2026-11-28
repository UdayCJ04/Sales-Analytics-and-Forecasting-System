"""Unit tests for Stage 4 EDA and visualization modules."""

from pathlib import Path
import pandas as pd

from src.analysis.eda import (
    compute_decomposition,
    compute_holiday_impact,
    compute_product_summary,
    compute_promotion_impact,
    compute_temporal_summaries,
)
from src.visualization.plots import plotly_historical_sales, save_daily_trend_plot


def _sample_daily_df(n_days: int = 28) -> pd.DataFrame:
    dates = pd.date_range("2017-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "total_sales": [1000.0 + (i % 7) * 100.0 + i * 5.0 for i in range(n_days)],
            "total_onpromotion": [10 + (i % 5) * 3 for i in range(n_days)],
            "is_closed_day": [0] * n_days,
            "is_holiday": [1 if i % 14 == 0 else 0 for i in range(n_days)],
            "is_national_holiday": [1 if i % 14 == 0 else 0 for i in range(n_days)],
            "is_regional_holiday": [0] * n_days,
            "is_local_holiday": [0] * n_days,
            "is_event": [0] * n_days,
            "is_work_day": [0] * n_days,
        }
    )


def test_temporal_and_decomposition_outputs() -> None:
    daily = _sample_daily_df(28)
    temporal = compute_temporal_summaries(daily)
    assert set(temporal.keys()) == {"yearly", "monthly", "day_of_week"}
    assert len(temporal["day_of_week"]) == 7

    decomp = compute_decomposition(daily, period=7)
    assert len(decomp) == 28
    assert {"observed", "trend", "seasonal", "resid"}.issubset(decomp.columns)


def test_product_promotion_and_holiday_summaries() -> None:
    daily = _sample_daily_df(21)
    family_daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-01-01", "2017-01-01", "2017-01-02", "2017-01-02"]),
            "family": ["GROCERY I", "BEVERAGES", "GROCERY I", "BEVERAGES"],
            "sales": [500.0, 300.0, 400.0, 200.0],
            "onpromotion": [10, 0, 5, 0],
        }
    )
    prod = compute_product_summary(family_daily)
    assert prod.iloc[0]["family"] == "GROCERY I"
    assert prod["sales_share_pct"].sum() == 100.0

    promo = compute_promotion_impact(daily, family_daily)
    assert promo["family_day_mean_sales_with_promo"] > promo["family_day_mean_sales_without_promo"]

    hol = compute_holiday_impact(daily)
    assert "Regular Day" in set(hol["category"])


def test_plot_helpers_render_successfully(tmp_path: Path) -> None:
    daily = _sample_daily_df(14)
    out_png = tmp_path / "trend.png"
    save_daily_trend_plot(daily, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 0

    fig = plotly_historical_sales(daily)
    assert len(fig.data) == 2
