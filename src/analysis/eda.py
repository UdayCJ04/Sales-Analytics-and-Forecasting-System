"""Exploratory Data Analysis (EDA) computations and report generation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

from src.utils.config import load_settings
from src.visualization.plots import (
    save_acf_pacf_plot,
    save_daily_trend_plot,
    save_decomposition_plot,
    save_monthly_yearly_plot,
    save_product_and_regional_plots,
    save_promotion_holiday_plots,
)

logger = logging.getLogger(__name__)

MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}
DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_processed_eda_inputs(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """Load preprocessed daily and aggregated datasets from data/processed/."""
    daily_sales = pd.read_csv(processed_dir / "daily_sales.csv", parse_dates=["date"])
    store_daily = pd.read_parquet(processed_dir / "store_daily_sales.parquet")
    store_daily["date"] = pd.to_datetime(store_daily["date"])
    family_daily = pd.read_parquet(processed_dir / "family_daily_sales.parquet")
    family_daily["date"] = pd.to_datetime(family_daily["date"])
    return {
        "daily_sales": daily_sales.sort_values("date").reset_index(drop=True),
        "store_daily": store_daily,
        "family_daily": family_daily,
    }


def compute_temporal_summaries(daily_sales: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute yearly, monthly, and day-of-week sales summaries."""
    df = daily_sales.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_name"] = pd.Categorical(df["date"].dt.day_name(), categories=DOW_ORDER, ordered=True)

    yearly = (
        df.groupby("year", as_index=False)
        .agg(
            days=("total_sales", "size"),
            total_sales=("total_sales", "sum"),
            mean_daily_sales=("total_sales", "mean"),
            median_daily_sales=("total_sales", "median"),
        )
        .sort_values("year")
    )
    yearly["yoy_mean_growth_pct"] = yearly["mean_daily_sales"].pct_change() * 100.0

    monthly = (
        df.groupby("month", as_index=False)
        .agg(
            days=("total_sales", "size"),
            total_sales=("total_sales", "sum"),
            mean_daily_sales=("total_sales", "mean"),
            median_daily_sales=("total_sales", "median"),
        )
        .sort_values("month")
    )
    monthly["month_name"] = monthly["month"].map(MONTH_NAMES)

    dow = (
        df.groupby("day_name", observed=True, as_index=False)
        .agg(
            days=("total_sales", "size"),
            mean_daily_sales=("total_sales", "mean"),
            median_daily_sales=("total_sales", "median"),
        )
        .sort_values("day_name")
    )
    return {"yearly": yearly, "monthly": monthly, "day_of_week": dow}


def compute_product_summary(family_daily: pd.DataFrame) -> pd.DataFrame:
    """Rank product families by total sales, average daily sales, and revenue share."""
    summary = (
        family_daily.groupby("family", as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            mean_daily_sales=("sales", "mean"),
            total_onpromotion=("onpromotion", "sum"),
        )
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )
    grand_total = summary["total_sales"].sum()
    summary["sales_share_pct"] = (summary["total_sales"] / grand_total * 100.0) if grand_total else 0.0
    return summary


def compute_store_and_regional_summary(store_daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Summarize sales by store, store type, city, and state."""
    by_store = (
        store_daily.groupby(["store_nbr", "city", "state", "type", "cluster"], as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            mean_daily_sales=("sales", "mean"),
            total_transactions=("transactions", "sum"),
        )
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )
    by_state = (
        store_daily.groupby("state", as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            store_count=("store_nbr", "nunique"),
            mean_store_daily_sales=("sales", "mean"),
        )
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )
    by_city = (
        store_daily.groupby("city", as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            store_count=("store_nbr", "nunique"),
            mean_store_daily_sales=("sales", "mean"),
        )
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )
    by_type = (
        store_daily.groupby("type", as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            store_count=("store_nbr", "nunique"),
            mean_store_daily_sales=("sales", "mean"),
        )
        .sort_values("total_sales", ascending=False)
        .reset_index(drop=True)
    )
    return {"by_store": by_store, "by_state": by_state, "by_city": by_city, "by_type": by_type}


def compute_promotion_impact(
    daily_sales: pd.DataFrame,
    family_daily: pd.DataFrame,
) -> dict[str, Any]:
    """Measure relationship between promotion activity and sales volume."""
    open_days = daily_sales.loc[daily_sales["is_closed_day"] == 0]
    daily_corr = float(open_days["total_onpromotion"].corr(open_days["total_sales"]))

    has_promo = family_daily["onpromotion"] > 0
    mean_with_promo = float(family_daily.loc[has_promo, "sales"].mean())
    mean_without_promo = float(family_daily.loc[~has_promo, "sales"].mean())

    return {
        "daily_promo_sales_correlation": round(daily_corr, 4),
        "family_day_mean_sales_with_promo": round(mean_with_promo, 2),
        "family_day_mean_sales_without_promo": round(mean_without_promo, 2),
    }


def compute_holiday_impact(daily_sales: pd.DataFrame) -> pd.DataFrame:
    """Compare mean daily sales across normal, national holiday, local/regional, and event days."""
    open_days = daily_sales.loc[daily_sales["is_closed_day"] == 0].copy()

    def _label_day(row: pd.Series) -> str:
        if row["is_event"] == 1:
            return "Special Event"
        if row["is_national_holiday"] == 1:
            return "National Holiday"
        if row["is_regional_holiday"] == 1 or row["is_local_holiday"] == 1:
            return "Local/Regional Holiday"
        if row["is_work_day"] == 1:
            return "Makeup Work Day"
        return "Regular Day"

    open_days["category"] = open_days.apply(_label_day, axis=1)
    impact = (
        open_days.groupby("category", as_index=False)
        .agg(
            days=("total_sales", "size"),
            mean_daily_sales=("total_sales", "mean"),
            median_daily_sales=("total_sales", "median"),
        )
        .sort_values("mean_daily_sales", ascending=False)
        .reset_index(drop=True)
    )
    return impact


def compute_decomposition(daily_sales: pd.DataFrame, period: int = 7) -> pd.DataFrame:
    """Perform additive seasonal decomposition on the daily sales series."""
    df = daily_sales.sort_values("date").set_index("date")
    result = seasonal_decompose(df["total_sales"], model="additive", period=period)
    return pd.DataFrame(
        {
            "date": df.index,
            "observed": result.observed.values,
            "trend": result.trend.values,
            "seasonal": result.seasonal.values,
            "resid": result.resid.values,
        }
    )


def run_eda_pipeline(settings_path: Path | None = None) -> dict[str, Any]:
    """Run all Stage 4 EDA calculations, generate plots, and save JSON summary."""
    settings = load_settings(settings_path)
    processed_dir: Path = settings["resolved_paths"]["processed_data_dir"]
    reports_dir: Path = settings["resolved_paths"]["reports_dir"]
    figures_dir: Path = settings["resolved_paths"]["figures_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    inputs = load_processed_eda_inputs(processed_dir)
    daily_sales = inputs["daily_sales"]
    store_daily = inputs["store_daily"]
    family_daily = inputs["family_daily"]

    temporal = compute_temporal_summaries(daily_sales)
    product_df = compute_product_summary(family_daily)
    regional = compute_store_and_regional_summary(store_daily)
    promo_stats = compute_promotion_impact(daily_sales, family_daily)
    holiday_df = compute_holiday_impact(daily_sales)
    decomp_df = compute_decomposition(
        daily_sales, period=int(settings["forecasting"]["seasonal_period"])
    )

    figures = [
        save_daily_trend_plot(daily_sales, figures_dir / "01_daily_sales_trend.png"),
        save_monthly_yearly_plot(
            temporal["monthly"],
            temporal["yearly"],
            temporal["day_of_week"],
            figures_dir / "02_temporal_seasonality.png",
        ),
        save_decomposition_plot(decomp_df, figures_dir / "03_seasonal_decomposition.png"),
        save_acf_pacf_plot(daily_sales["total_sales"], figures_dir / "04_acf_pacf.png"),
        save_product_and_regional_plots(
            product_df,
            regional["by_state"],
            regional["by_store"],
            figures_dir / "05_product_store_regional.png",
        ),
        save_promotion_holiday_plots(
            daily_sales,
            holiday_df,
            figures_dir / "06_promotion_holiday_impact.png",
        ),
    ]

    summary_payload: dict[str, Any] = {
        "total_observed_sales": round(float(daily_sales["total_sales"].sum()), 2),
        "total_calendar_days": int(len(daily_sales)),
        "mean_daily_sales": round(float(daily_sales["total_sales"].mean()), 2),
        "best_month": temporal["monthly"].sort_values("mean_daily_sales", ascending=False).iloc[0]["month_name"],
        "best_day_of_week": str(
            temporal["day_of_week"].sort_values("mean_daily_sales", ascending=False).iloc[0]["day_name"]
        ),
        "top_product_families": product_df.head(5)[["family", "total_sales", "sales_share_pct"]].to_dict("records"),
        "top_states": regional["by_state"].head(5)[["state", "total_sales", "store_count"]].to_dict("records"),
        "top_stores": regional["by_store"].head(5)[["store_nbr", "city", "type", "total_sales"]].to_dict("records"),
        "promotion_impact": promo_stats,
        "holiday_impact": holiday_df.to_dict("records"),
        "yearly_summary": temporal["yearly"].round(2).to_dict("records"),
        "figures": [str(p) for p in figures],
    }

    summary_path = reports_dir / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2, default=str)

    logger.info("EDA complete. Saved summary to %s and %s figures", summary_path, len(figures))
    return summary_payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summary = run_eda_pipeline()
    print(json.dumps(summary, indent=2, default=str))
