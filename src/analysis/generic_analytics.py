"""Generic analytics engine for standardized user-uploaded sales datasets."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.analysis.eda import DOW_ORDER, MONTH_NAMES
from src.data.generic_ingestion import PreparedDataset


FREQUENCY_LABELS = {
    "D": "Daily",
    "W": "Weekly",
    "M": "Monthly",
    "Irregular": "Irregular",
    "Unknown": "Single/Unknown",
}


def compute_generic_kpis(prepared: PreparedDataset) -> dict[str, Any]:
    """Compute core KPIs from a standardized PreparedDataset."""
    series_df = prepared.series_df
    detail_df = prepared.detail_df
    report = prepared.validation_report

    vals = series_df["total_sales"].astype(float)
    return {
        "metric_label": prepared.mapping.metric_label,
        "total_value": float(vals.sum()),
        "mean_value": float(vals.mean()) if len(vals) else 0.0,
        "median_value": float(vals.median()) if len(vals) else 0.0,
        "min_value": float(vals.min()) if len(vals) else 0.0,
        "max_value": float(vals.max()) if len(vals) else 0.0,
        "std_value": float(vals.std()) if len(vals) > 1 else 0.0,
        "observation_count": int(len(series_df)),
        "record_count": int(len(detail_df)),
        "date_min": str(series_df["date"].min().date()) if not series_df.empty else None,
        "date_max": str(series_df["date"].max().date()) if not series_df.empty else None,
        "detected_frequency": report.detected_frequency,
        "frequency_label": FREQUENCY_LABELS.get(report.detected_frequency, report.detected_frequency),
        "has_category": "category" in detail_df.columns,
        "has_store": "store" in detail_df.columns,
    }


def compute_generic_trend_views(
    series_df: pd.DataFrame,
    detected_frequency: str,
) -> dict[str, Any]:
    """Build native trend with rolling average plus weekly/monthly rollups when supported."""
    ordered = series_df.sort_values("date").copy()
    ordered["date"] = pd.to_datetime(ordered["date"])

    if detected_frequency == "D":
        roll_window = min(7, max(2, len(ordered)))
        roll_label = f"{roll_window}-Period Moving Average"
    elif detected_frequency == "W":
        roll_window = min(4, max(2, len(ordered)))
        roll_label = f"{roll_window}-Week Moving Average"
    else:
        roll_window = min(3, max(2, len(ordered)))
        roll_label = f"{roll_window}-Period Moving Average"

    ordered["rolling_avg"] = (
        ordered["total_sales"].rolling(window=roll_window, min_periods=1).mean()
        if len(ordered) >= 2
        else ordered["total_sales"]
    )

    span_days = int((ordered["date"].max() - ordered["date"].min()).days) if len(ordered) >= 2 else 0
    weekly_df = pd.DataFrame()
    if detected_frequency == "D" and span_days >= 14:
        weekly_df = (
            ordered.set_index("date")["total_sales"]
            .resample("W")
            .sum()
            .reset_index()
        )

    monthly_df = pd.DataFrame()
    distinct_ym = ordered["date"].dt.to_period("M").nunique() if not ordered.empty else 0
    if distinct_ym >= 2 and detected_frequency in ("D", "W", "Irregular", "M"):
        monthly_df = (
            ordered.assign(month_period=ordered["date"].dt.to_period("M").dt.to_timestamp())
            .groupby("month_period", as_index=False)["total_sales"]
            .sum()
            .rename(columns={"month_period": "date"})
            .sort_values("date")
            .reset_index(drop=True)
        )

    return {
        "native_trend": ordered,
        "rolling_label": roll_label,
        "weekly_trend": weekly_df,
        "monthly_trend": monthly_df,
    }


def compute_generic_seasonality(
    series_df: pd.DataFrame,
    detected_frequency: str,
) -> dict[str, Any]:
    """Compute monthly and day-of-week summaries only when supported by the dataset."""
    df = series_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    monthly_summary = pd.DataFrame()
    if df["date"].dt.month.nunique() >= 2:
        monthly_summary = (
            df.assign(month=df["date"].dt.month)
            .groupby("month", as_index=False)
            .agg(
                periods=("total_sales", "size"),
                total_value=("total_sales", "sum"),
                mean_value=("total_sales", "mean"),
            )
            .sort_values("month")
            .reset_index(drop=True)
        )
        monthly_summary["month_name"] = monthly_summary["month"].map(MONTH_NAMES)

    dow_summary = pd.DataFrame()
    if detected_frequency == "D" or df["date"].dt.dayofweek.nunique() >= 5:
        if detected_frequency != "M":
            dow_summary = (
                df.assign(
                    day_name=pd.Categorical(
                        df["date"].dt.day_name(), categories=DOW_ORDER, ordered=True
                    )
                )
                .groupby("day_name", observed=True, as_index=False)
                .agg(
                    periods=("total_sales", "size"),
                    total_value=("total_sales", "sum"),
                    mean_value=("total_sales", "mean"),
                )
                .sort_values("day_name")
                .reset_index(drop=True)
            )

    return {
        "monthly_summary": monthly_summary,
        "dow_summary": dow_summary,
    }


def compute_dimension_breakdown(
    detail_df: pd.DataFrame,
    dim_col: str,
) -> pd.DataFrame:
    """Summarize total, mean, min, max, count, and share % for 'category' or 'store'."""
    if dim_col not in detail_df.columns:
        raise ValueError(f"Dimension column '{dim_col}' is not present in the standardized dataset.")

    summary = (
        detail_df.groupby(dim_col, as_index=False)
        .agg(
            total_value=("total_sales", "sum"),
            mean_value=("total_sales", "mean"),
            min_value=("total_sales", "min"),
            max_value=("total_sales", "max"),
            record_count=("total_sales", "size"),
        )
        .sort_values("total_value", ascending=False)
        .reset_index(drop=True)
    )
    grand_total = float(summary["total_value"].sum())
    summary["share_pct"] = (
        (summary["total_value"] / grand_total * 100.0) if grand_total != 0 else 0.0
    )
    return summary


def build_generic_insights(
    kpis: dict[str, Any],
    seasonality: dict[str, Any],
    category_df: pd.DataFrame | None = None,
    store_df: pd.DataFrame | None = None,
) -> list[str]:
    """Generate factual, non-fabricated summary statements using the user's metric label."""
    label = kpis["metric_label"]
    insights = [
        f"Across **{kpis['observation_count']:,}** {kpis['frequency_label'].lower()} periods "
        f"(`{kpis['date_min']}` to `{kpis['date_max']}`), total **{label}** is "
        f"**{kpis['total_value']:,.2f}** (average **{kpis['mean_value']:,.2f}** per period, "
        f"min **{kpis['min_value']:,.2f}**, max **{kpis['max_value']:,.2f}**)."
    ]

    monthly = seasonality.get("monthly_summary")
    if isinstance(monthly, pd.DataFrame) and len(monthly) >= 2:
        top_m = monthly.sort_values("mean_value", ascending=False).iloc[0]
        low_m = monthly.sort_values("mean_value", ascending=True).iloc[0]
        insights.append(
            f"Among observed months, **{top_m['month_name']}** has the highest average {label} "
            f"(**{top_m['mean_value']:,.2f}**), while **{low_m['month_name']}** has the lowest "
            f"(**{low_m['mean_value']:,.2f}**)."
        )

    dow = seasonality.get("dow_summary")
    if isinstance(dow, pd.DataFrame) and len(dow) >= 2:
        top_d = dow.sort_values("mean_value", ascending=False).iloc[0]
        insights.append(
            f"By day of week, **{top_d['day_name']}** averages the highest {label} "
            f"(**{top_d['mean_value']:,.2f}**)."
        )

    if category_df is not None and not category_df.empty:
        top_cat = category_df.iloc[0]
        insights.append(
            f"Top category is **{top_cat['category']}** with **{top_cat['total_value']:,.2f}** "
            f"({top_cat['share_pct']:.1f}% of total {label}) across {len(category_df):,} categories."
        )

    if store_df is not None and not store_df.empty:
        top_store = store_df.iloc[0]
        insights.append(
            f"Top store/location is **{top_store['store']}** with **{top_store['total_value']:,.2f}** "
            f"({top_store['share_pct']:.1f}% of total {label}) across {len(store_df):,} locations."
        )

    return insights
