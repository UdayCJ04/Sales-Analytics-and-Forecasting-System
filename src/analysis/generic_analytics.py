"""Generic analytics engine for standardized user-uploaded sales datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.analysis.eda import DOW_ORDER, MONTH_NAMES
from src.data.generic_ingestion import PreparedDataset


FREQUENCY_LABELS = {
    "D": "Daily",
    "W": "Weekly",
    "M": "Monthly",
    "Sub-daily": "Sub-daily",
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


def _safe_pct_change(current: float, previous: float) -> float | None:
    """Compute percentage change safely without dividing by zero or near-zero denominators."""
    if abs(previous) <= 1e-9:
        return None
    return float((current - previous) / abs(previous) * 100.0)


def compute_growth_and_trend_metrics(
    series_df: pd.DataFrame,
    detected_frequency: str,
) -> dict[str, Any]:
    """Compute absolute/percentage growth, period-over-period comparisons, trend direction, and extremes."""
    ordered = series_df.sort_values("date").reset_index(drop=True)
    if ordered.empty:
        return {
            "absolute_growth": 0.0,
            "pct_growth": None,
            "latest_value": 0.0,
            "latest_date": None,
            "prior_value": None,
            "latest_vs_prior_abs": None,
            "latest_vs_prior_pct": None,
            "latest_vs_mean_pct": None,
            "trend_direction": "Insufficient data",
            "highest_period": None,
            "lowest_period": None,
            "period_changes": pd.DataFrame(),
        }

    vals = ordered["total_sales"].astype(float)
    dates = pd.to_datetime(ordered["date"])
    first_val = float(vals.iloc[0])
    last_val = float(vals.iloc[-1])
    mean_val = float(vals.mean())

    abs_growth = last_val - first_val
    pct_growth = _safe_pct_change(last_val, first_val) if len(vals) >= 2 else None

    if len(vals) >= 2:
        prior_val = float(vals.iloc[-2])
        latest_vs_prior_abs = last_val - prior_val
        latest_vs_prior_pct = _safe_pct_change(last_val, prior_val)
    else:
        prior_val = None
        latest_vs_prior_abs = None
        latest_vs_prior_pct = None

    latest_vs_mean_pct = _safe_pct_change(last_val, mean_val)

    # Trend direction via normalized OLS slope across observed periods
    trend_direction = "Insufficient data"
    if len(vals) >= 3:
        x = np.arange(len(vals), dtype=float)
        slope = float(np.polyfit(x, vals.to_numpy(dtype=float), 1)[0])
        scale = max(float(vals.std()), abs(mean_val), 1e-9)
        rel_total_shift = (slope * (len(vals) - 1)) / scale
        if rel_total_shift > 0.25:
            trend_direction = "Upward"
        elif rel_total_shift < -0.25:
            trend_direction = "Downward"
        else:
            trend_direction = "Stable"

    idx_max = int(vals.idxmax())
    idx_min = int(vals.idxmin())
    highest_period = {"date": str(dates.iloc[idx_max].date()), "value": float(vals.iloc[idx_max])}
    lowest_period = {"date": str(dates.iloc[idx_min].date()), "value": float(vals.iloc[idx_min])}

    # Period-over-period change table (safe against zero prior denominator)
    prev = vals.shift(1)
    pct_series = np.where(prev.abs() > 1e-9, (vals - prev) / prev.abs() * 100.0, np.nan)
    period_changes = pd.DataFrame(
        {
            "date": dates,
            "value": vals,
            "abs_change": vals - prev,
            "pct_change": pct_series,
        }
    )

    return {
        "frequency": detected_frequency,
        "absolute_growth": round(abs_growth, 2),
        "pct_growth": round(pct_growth, 2) if pct_growth is not None else None,
        "latest_value": round(last_val, 2),
        "latest_date": str(dates.iloc[-1].date()),
        "prior_value": round(prior_val, 2) if prior_val is not None else None,
        "latest_vs_prior_abs": round(latest_vs_prior_abs, 2) if latest_vs_prior_abs is not None else None,
        "latest_vs_prior_pct": round(latest_vs_prior_pct, 2) if latest_vs_prior_pct is not None else None,
        "latest_vs_mean_pct": round(latest_vs_mean_pct, 2) if latest_vs_mean_pct is not None else None,
        "trend_direction": trend_direction,
        "highest_period": highest_period,
        "lowest_period": lowest_period,
        "period_changes": period_changes,
    }


def compute_generic_trend_views(
    series_df: pd.DataFrame,
    detected_frequency: str,
) -> dict[str, Any]:
    """Build native trend with rolling mean/std plus weekly/monthly rollups when supported."""
    ordered = series_df.sort_values("date").copy()
    ordered["date"] = pd.to_datetime(ordered["date"])

    if detected_frequency == "D":
        roll_window = min(7, max(2, len(ordered)))
        roll_label = f"{roll_window}-Period Rolling Mean"
    elif detected_frequency == "W":
        roll_window = min(4, max(2, len(ordered)))
        roll_label = f"{roll_window}-Week Rolling Mean"
    else:
        roll_window = min(3, max(2, len(ordered)))
        roll_label = f"{roll_window}-Period Rolling Mean"

    if len(ordered) >= 2:
        ordered["rolling_avg"] = ordered["total_sales"].rolling(window=roll_window, min_periods=1).mean()
        ordered["rolling_std"] = ordered["total_sales"].rolling(window=roll_window, min_periods=2).std().fillna(0.0)
    else:
        ordered["rolling_avg"] = ordered["total_sales"]
        ordered["rolling_std"] = 0.0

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
        "rolling_window": roll_window,
        "rolling_label": roll_label,
        "weekly_trend": weekly_df,
        "monthly_trend": monthly_df,
    }


def compute_generic_seasonality(
    series_df: pd.DataFrame,
    detected_frequency: str,
) -> dict[str, Any]:
    """Compute weekly, monthly, and YoY summaries only when supported by available history."""
    df = series_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    n_months_distinct = int(df["date"].dt.month.nunique()) if not df.empty else 0
    n_years_distinct = int(df["date"].dt.year.nunique()) if not df.empty else 0

    monthly_summary = pd.DataFrame()
    if n_months_distinct >= 2:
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
    if detected_frequency == "D" and len(df) >= 14 and df["date"].dt.dayofweek.nunique() >= 5:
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

    yearly_summary = pd.DataFrame()
    if n_years_distinct >= 2:
        yearly_summary = (
            df.assign(year=df["date"].dt.year)
            .groupby("year", as_index=False)
            .agg(
                periods=("total_sales", "size"),
                total_value=("total_sales", "sum"),
                mean_value=("total_sales", "mean"),
            )
            .sort_values("year")
            .reset_index(drop=True)
        )
        prev_tot = yearly_summary["total_value"].shift(1)
        yearly_summary["yoy_total_growth_pct"] = np.where(
            prev_tot.abs() > 1e-9,
            (yearly_summary["total_value"] - prev_tot) / prev_tot.abs() * 100.0,
            np.nan,
        )

    notes: list[str] = []
    if dow_summary.empty and detected_frequency == "D":
        notes.append("At least 14 daily observations across >= 5 weekdays are required for weekly seasonality.")
    if n_months_distinct < 12:
        notes.append(
            f"Only {n_months_distinct} distinct calendar month(s) observed; full annual seasonality cannot be confirmed without >= 12 months."
        )
    if n_years_distinct < 2:
        notes.append("Year-over-year (YoY) comparison requires observations spanning at least 2 calendar years.")

    return {
        "monthly_summary": monthly_summary,
        "dow_summary": dow_summary,
        "yearly_summary": yearly_summary,
        "has_full_year_history": n_months_distinct >= 12 and n_years_distinct >= 2,
        "notes": notes,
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
        (summary["total_value"] / grand_total * 100.0) if abs(grand_total) > 1e-9 else 0.0
    )
    return summary


def compute_dimension_trends(
    detail_df: pd.DataFrame,
    dim_col: str,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return time-series trends for the top N categories or locations."""
    if dim_col not in detail_df.columns:
        raise ValueError(f"Dimension column '{dim_col}' is not present in the standardized dataset.")
    breakdown = compute_dimension_breakdown(detail_df, dim_col)
    top_names = breakdown.head(top_n)[dim_col].tolist()
    subset = detail_df.loc[detail_df[dim_col].isin(top_names)]
    return (
        subset.groupby(["date", dim_col], as_index=False)["total_sales"]
        .sum()
        .sort_values(["date", dim_col])
        .reset_index(drop=True)
    )


def build_generic_insights(
    kpis: dict[str, Any],
    seasonality: dict[str, Any],
    category_df: pd.DataFrame | None = None,
    store_df: pd.DataFrame | None = None,
    growth_metrics: dict[str, Any] | None = None,
) -> list[str]:
    """Generate factual, strictly calculation-backed summary statements using the user's metric label."""
    label = kpis["metric_label"]
    insights = [
        f"Across **{kpis['observation_count']:,}** {kpis['frequency_label'].lower()} periods "
        f"(`{kpis['date_min']}` to `{kpis['date_max']}`), total **{label}** is "
        f"**{kpis['total_value']:,.2f}** (average **{kpis['mean_value']:,.2f}** per period, "
        f"min **{kpis['min_value']:,.2f}**, max **{kpis['max_value']:,.2f}**)."
    ]

    if growth_metrics is not None and growth_metrics.get("highest_period"):
        hp = growth_metrics["highest_period"]
        lp = growth_metrics["lowest_period"]
        insights.append(
            f"Peak period was **{hp['date']}** (**{hp['value']:,.2f}**), while the lowest period was "
            f"**{lp['date']}** (**{lp['value']:,.2f}**); overall trajectory is **{growth_metrics['trend_direction']}**."
        )
        if growth_metrics.get("latest_vs_mean_pct") is not None:
            pct = growth_metrics["latest_vs_mean_pct"]
            rel_word = "above" if pct >= 0 else "below"
            insights.append(
                f"The most recent period (`{growth_metrics['latest_date']}`, **{growth_metrics['latest_value']:,.2f}**) "
                f"is **{abs(pct):.1f}% {rel_word}** the historical average (**{kpis['mean_value']:,.2f}**)."
            )

    monthly = seasonality.get("monthly_summary")
    if isinstance(monthly, pd.DataFrame) and len(monthly) >= 2:
        top_m = monthly.sort_values("mean_value", ascending=False).iloc[0]
        low_m = monthly.sort_values("mean_value", ascending=True).iloc[0]
        insights.append(
            f"Among observed months, **{top_m['month_name']}** averages the highest {label} "
            f"(**{top_m['mean_value']:,.2f}**), while **{low_m['month_name']}** averages the lowest "
            f"(**{low_m['mean_value']:,.2f}**)."
        )

    dow = seasonality.get("dow_summary")
    if isinstance(dow, pd.DataFrame) and len(dow) >= 2:
        top_d = dow.sort_values("mean_value", ascending=False).iloc[0]
        insights.append(
            f"Within the observed daily data, **{top_d['day_name']}** averages the highest {label} "
            f"(**{top_d['mean_value']:,.2f}**)."
        )

    yearly = seasonality.get("yearly_summary")
    if isinstance(yearly, pd.DataFrame) and len(yearly) >= 2:
        latest_y = yearly.iloc[-1]
        if pd.notna(latest_y.get("yoy_total_growth_pct")):
            insights.append(
                f"Year-over-year change in **{int(latest_y['year'])}** vs. **{int(yearly.iloc[-2]['year'])}** "
                f"is **{latest_y['yoy_total_growth_pct']:+.1f}%** (note partial years reflect observed span)."
            )

    if category_df is not None and not category_df.empty:
        top_cat = category_df.iloc[0]
        msg = (
            f"Top category is **{top_cat['category']}** contributing **{top_cat['total_value']:,.2f}** "
            f"({top_cat['share_pct']:.1f}% of total {label})"
        )
        if len(category_df) > 1:
            low_cat = category_df.iloc[-1]
            msg += f", while the lowest is **{low_cat['category']}** (**{low_cat['total_value']:,.2f}**, {low_cat['share_pct']:.1f}%)"
        insights.append(msg + f" across {len(category_df):,} categories.")

    if store_df is not None and not store_df.empty:
        top_store = store_df.iloc[0]
        msg = (
            f"Top location is **{top_store['store']}** contributing **{top_store['total_value']:,.2f}** "
            f"({top_store['share_pct']:.1f}% of total {label})"
        )
        if len(store_df) > 1:
            low_store = store_df.iloc[-1]
            msg += f", and lowest is **{low_store['store']}** (**{low_store['total_value']:,.2f}**, {low_store['share_pct']:.1f}%)"
        insights.append(msg + f" across {len(store_df):,} locations.")

    return insights
