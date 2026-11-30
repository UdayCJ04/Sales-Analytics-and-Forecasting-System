"""Interactive Streamlit Dashboard for the Sales Forecasting & Analytics System."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure repository root is on sys.path when launched via `streamlit run dashboard/app.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dashboard.generic_mode import render_generic_upload_mode
from src.analysis.eda import (
    compute_holiday_impact,
    compute_product_summary,
    compute_promotion_impact,
    compute_store_and_regional_summary,
    compute_temporal_summaries,
)
from src.utils.config import load_settings
from src.utils.formatting import format_exact_value, format_metric_value
from src.visualization.plots import (
    plotly_forecast_comparison,
    plotly_historical_sales,
    plotly_model_metrics,
    plotly_monthly_seasonality,
    plotly_regional_sales,
    plotly_top_families,
)


st.set_page_config(
    page_title="Sales Forecasting & Analytics System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict[str, Any]:
    """Load preprocessed datasets and evaluation artifacts using relative config paths."""
    settings = load_settings()
    processed_dir: Path = settings["resolved_paths"]["processed_data_dir"]
    reports_dir: Path = settings["resolved_paths"]["reports_dir"]

    required_files = [
        processed_dir / "daily_sales.csv",
        processed_dir / "store_daily_sales.parquet",
        processed_dir / "family_daily_sales.parquet",
        reports_dir / "model_comparison.csv",
        reports_dir / "model_comparison_by_horizon.csv",
        reports_dir / "test_predictions.csv",
        reports_dir / "future_forecasts_90d.csv",
        reports_dir / "eda_summary.json",
        reports_dir / "evaluation_summary.json",
    ]
    missing = [str(p.relative_to(settings["project_root"])) for p in required_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required processed/report artifacts: "
            + ", ".join(missing)
            + ". Run preprocessing, EDA, and evaluation pipelines first."
        )

    daily_sales = pd.read_csv(processed_dir / "daily_sales.csv", parse_dates=["date"])
    store_daily = pd.read_parquet(processed_dir / "store_daily_sales.parquet")
    store_daily["date"] = pd.to_datetime(store_daily["date"])
    family_daily = pd.read_parquet(processed_dir / "family_daily_sales.parquet")
    family_daily["date"] = pd.to_datetime(family_daily["date"])

    with open(reports_dir / "eda_summary.json", "r", encoding="utf-8") as fh:
        eda_summary = json.load(fh)
    with open(reports_dir / "evaluation_summary.json", "r", encoding="utf-8") as fh:
        eval_summary = json.load(fh)

    return {
        "daily_sales": daily_sales.sort_values("date").reset_index(drop=True),
        "store_daily": store_daily,
        "family_daily": family_daily,
        "model_comparison": pd.read_csv(reports_dir / "model_comparison.csv"),
        "model_comparison_horizon": pd.read_csv(reports_dir / "model_comparison_by_horizon.csv"),
        "test_predictions": pd.read_csv(reports_dir / "test_predictions.csv", parse_dates=["date"]),
        "future_forecasts": pd.read_csv(reports_dir / "future_forecasts_90d.csv", parse_dates=["date"]),
        "eda_summary": eda_summary,
        "eval_summary": eval_summary,
    }


def render_overview_page(data: dict[str, Any]) -> None:
    """Render high-level KPIs and observed historical sales trends."""
    st.header("Executive Overview")
    daily = data["daily_sales"]
    store_daily = data["store_daily"]

    total_sales = float(daily["total_sales"].sum())
    total_transactions = int(store_daily["transactions"].sum())
    mean_daily = float(daily["total_sales"].mean())
    total_days = len(daily)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Total Historical Sales",
        format_metric_value(total_sales, "Sales", compact=True),
        border=True,
        help=format_exact_value(total_sales, "Sales"),
    )
    col2.metric(
        "Recorded Store Transactions",
        format_metric_value(total_transactions, "Transactions", compact=True),
        border=True,
        help=f"{total_transactions:,}",
    )
    col3.metric(
        "Average Daily Sales",
        format_metric_value(mean_daily, "Sales", compact=True),
        border=True,
        help=format_exact_value(mean_daily, "Sales"),
    )
    col4.metric("Observed Calendar Days", f"{total_days:,}", border=True)

    st.caption(
        "Source: Historical observations from Kaggle Store Sales (2013-01-01 to 2017-08-15 across 54 stores). "
        "Dec 25 store closures (4 days) are included at 0 sales to preserve daily continuity."
    )

    show_ma = st.checkbox("Overlay 30-Day Moving Average", value=True)
    st.plotly_chart(
        plotly_historical_sales(daily, show_rolling=show_ma),
        width="stretch",
    )


def render_sales_analysis_page(data: dict[str, Any]) -> None:
    """Render temporal, product, store/regional, promotion, and holiday analytics."""
    st.header("Sales Analysis")
    daily = data["daily_sales"]
    store_daily = data["store_daily"]
    family_daily = data["family_daily"]

    min_d = daily["date"].min().date()
    max_d = daily["date"].max().date()
    date_range = st.date_input(
        "Filter Historical Date Range",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_d, end_d = pd.Timestamp(min_d), pd.Timestamp(max_d)

    daily_filt = daily.loc[(daily["date"] >= start_d) & (daily["date"] <= end_d)]
    store_filt = store_daily.loc[(store_daily["date"] >= start_d) & (store_daily["date"] <= end_d)]
    family_filt = family_daily.loc[(family_daily["date"] >= start_d) & (family_daily["date"] <= end_d)]

    if daily_filt.empty:
        st.warning("No observations match the selected date range.")
        return

    tab_time, tab_prod, tab_store, tab_promo = st.tabs(
        ["Daily & Monthly Trends", "Product Families", "Stores & Regions", "Promotions & Holidays"]
    )

    with tab_time:
        st.plotly_chart(plotly_historical_sales(daily_filt, show_rolling=True), width="stretch")
        temporal = compute_temporal_summaries(daily_filt)
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(plotly_monthly_seasonality(temporal["monthly"]), width="stretch")
        with col_b:
            fig_dow = px.bar(
                temporal["day_of_week"],
                x="day_name",
                y="mean_daily_sales",
                title="Mean Daily Sales by Day of Week",
                labels={"day_name": "Day", "mean_daily_sales": "Mean Daily Sales"},
                template="plotly_white",
            )
            st.plotly_chart(fig_dow, width="stretch")

    with tab_prod:
        prod_df = compute_product_summary(family_filt)
        top_n = st.slider("Number of Product Families to Display", min_value=5, max_value=33, value=12)
        st.plotly_chart(plotly_top_families(prod_df, top_n=top_n), width="stretch")
        st.dataframe(prod_df.round(2), width="stretch", hide_index=True)

    with tab_store:
        regional = compute_store_and_regional_summary(store_filt)
        geo_level = st.radio("Regional Grouping", options=["state", "city"], horizontal=True)
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.plotly_chart(
                plotly_regional_sales(regional[f"by_{geo_level}"], group_col=geo_level),
                width="stretch",
            )
        with col_r2:
            fig_type = px.bar(
                regional["by_type"],
                x="type",
                y="total_sales",
                color="store_count",
                title="Total Sales by Store Format Type",
                labels={"type": "Store Type", "total_sales": "Total Sales"},
                template="plotly_white",
            )
            st.plotly_chart(fig_type, width="stretch")
        st.subheader("Store-Level Ranking")
        st.dataframe(regional["by_store"].round(2), width="stretch", hide_index=True)

    with tab_promo:
        promo_stats = compute_promotion_impact(daily_filt, family_filt)
        holiday_df = compute_holiday_impact(daily_filt)
        p1, p2, p3 = st.columns(3)
        p1.metric("Daily Promo–Sales Correlation", f"{promo_stats['daily_promo_sales_correlation']:.3f}")
        p2.metric("Mean Sales (With Promo)", f"{promo_stats['family_day_mean_sales_with_promo']:,.1f}")
        p3.metric("Mean Sales (No Promo)", f"{promo_stats['family_day_mean_sales_without_promo']:,.1f}")

        open_days = daily_filt.loc[daily_filt["is_closed_day"] == 0]
        fig_scatter = px.scatter(
            open_days,
            x="total_onpromotion",
            y="total_sales",
            opacity=0.45,
            title="Daily Promoted Item Count vs. Total Daily Sales",
            labels={"total_onpromotion": "Total Items on Promotion", "total_sales": "Total Sales"},
            template="plotly_white",
        )
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.plotly_chart(fig_scatter, width="stretch")
        with col_p2:
            fig_hol = px.bar(
                holiday_df,
                x="category",
                y="mean_daily_sales",
                title="Mean Daily Sales by Holiday / Event Category",
                labels={"category": "Day Type", "mean_daily_sales": "Mean Daily Sales"},
                template="plotly_white",
            )
            st.plotly_chart(fig_hol, width="stretch")


def render_forecasting_page(data: dict[str, Any]) -> None:
    """Render future model forecasts alongside historical observations and backtest."""
    st.header("Sales Forecasting")
    st.info(
        "Forecasts shown below are **model-generated statistical estimates** beyond the last observed date "
        "(2017-08-15), not guaranteed future outcomes. Uncertainty increases with longer horizons."
    )

    daily = data["daily_sales"]
    future_all = data["future_forecasts"]
    test_preds = data["test_predictions"]

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        selected_model = st.selectbox("Select Forecasting Model", options=["SARIMA", "XGBoost", "ARIMA"])
    with col_ctrl2:
        horizon = st.selectbox("Forecast Horizon (Days)", options=[30, 60, 90], index=0)
    with col_ctrl3:
        history_window = st.selectbox("Historical Context Window", options=[90, 180, 365], index=1)

    fc_subset = (
        future_all.loc[future_all["model"] == selected_model]
        .sort_values("date")
        .head(horizon)
        .copy()
    )
    hist_recent = daily.sort_values("date").tail(history_window)

    st.plotly_chart(
        plotly_forecast_comparison(hist_recent, fc_subset, model_name=selected_model),
        width="stretch",
    )

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Projected {horizon}-Day Cumulative Sales", f"{fc_subset['predicted_sales'].sum():,.0f}")
    m2.metric("Projected Mean Daily Sales", f"{fc_subset['predicted_sales'].mean():,.0f}")
    recent_mean = float(daily.tail(horizon)["total_sales"].mean())
    delta_pct = (fc_subset["predicted_sales"].mean() - recent_mean) / recent_mean * 100.0
    m3.metric(f"vs. Prior {horizon}-Day Observed Mean", f"{delta_pct:+.1f}%")

    with st.expander("View Holdout Backtest (Observed vs. Predicted on 2017-05-18 to 2017-08-15)"):
        pred_col = f"{selected_model.lower()}_pred"
        backtest_df = test_preds[["date", "actual_sales", pred_col]].rename(
            columns={"actual_sales": "Historical Observed", pred_col: f"{selected_model} Backtest"}
        )
        fig_bt = px.line(
            backtest_df,
            x="date",
            y=["Historical Observed", f"{selected_model} Backtest"],
            title=f"90-Day Holdout Validation: {selected_model}",
            template="plotly_white",
        )
        st.plotly_chart(fig_bt, width="stretch")

    st.subheader(f"{selected_model} — Next {horizon} Days Forecast Table")
    st.dataframe(fc_subset[["date", "predicted_sales", "lower_ci", "upper_ci"]].round(2), width="stretch", hide_index=True)
    st.download_button(
        label=f"Download {selected_model} {horizon}-Day Forecast CSV",
        data=fc_subset.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected_model.lower()}_forecast_{horizon}d.csv",
        mime="text/csv",
    )


def render_model_comparison_page(data: dict[str, Any]) -> None:
    """Render side-by-side MAE, RMSE, MAPE comparison across ARIMA, SARIMA, and XGBoost."""
    st.header("Model Comparison & Evaluation")
    comp_90 = data["model_comparison"]
    comp_horizon = data["model_comparison_horizon"]
    test_preds = data["test_predictions"]
    eval_summary = data["eval_summary"]

    split = eval_summary["split"]
    st.caption(
        f"Chronological Split — Train: `{split['train_start']}` to `{split['train_end']}` | "
        f"Validation: `{split['val_start']}` to `{split['val_end']}` | "
        f"Holdout Test: `{split['test_start']}` to `{split['test_end']}`"
    )

    best_row = comp_90.sort_values("rmse").iloc[0]
    st.success(
        f"Lowest 90-Day Holdout Error: **{best_row['model']}** "
        f"(MAE = {best_row['mae']:,.2f}, RMSE = {best_row['rmse']:,.2f}, MAPE = {best_row['mape']:.2f}%)"
    )

    col1, col2 = st.columns([1.2, 1.0])
    with col1:
        st.plotly_chart(plotly_model_metrics(comp_90), width="stretch")
    with col2:
        st.subheader("90-Day Holdout Metrics")
        st.dataframe(comp_90[["model", "mae", "rmse", "mape"]], width="stretch", hide_index=True)
        st.subheader("Metrics Across 30 / 60 / 90-Day Horizons")
        st.dataframe(
            comp_horizon[["horizon_days", "model", "mae", "rmse", "mape"]],
            width="stretch",
            hide_index=True,
        )

    st.subheader("90-Day Holdout Actual vs. All Models")
    fig_all = px.line(
        test_preds,
        x="date",
        y=["actual_sales", "sarima_pred", "xgboost_pred", "arima_pred"],
        labels={"value": "Total Daily Sales", "variable": "Series", "date": "Date"},
        template="plotly_white",
    )
    st.plotly_chart(fig_all, width="stretch")

    with st.expander("Selected Model Parameters & Stationarity Diagnostics"):
        st.json({"selected_orders": eval_summary["selected_orders"], "stationarity_report": eval_summary["stationarity_report"]})


def render_business_insights_page(data: dict[str, Any]) -> None:
    """Render data-backed findings and actionable retail recommendations."""
    st.header("Business Insights & Recommendations")
    eda = data["eda_summary"]
    comp_90 = data["model_comparison"]

    top_fams = pd.DataFrame(eda["top_product_families"])
    yearly = pd.DataFrame(eda["yearly_summary"])
    best_model = comp_90.sort_values("rmse").iloc[0]

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top-Performing Product Categories")
        top1 = top_fams.iloc[0]
        top2 = top_fams.iloc[1]
        top3_share = top_fams.head(3)["sales_share_pct"].sum()
        st.markdown(
            f"- **{top1['family']}** leads all 33 categories with **{top1['sales_share_pct']:.1f}%** of total sales, "
            f"followed by **{top2['family']}** (**{top2['sales_share_pct']:.1f}%**).\n"
            f"- The top 3 families (`GROCERY I`, `BEVERAGES`, `PRODUCE`) generate **{top3_share:.1f}%** of total sales.\n"
            f"- **Pichincha** (19 stores, led by Store 44 in Quito) accounts for over half of chain-wide volume."
        )
        st.dataframe(top_fams.round(2), width="stretch", hide_index=True)

    with c2:
        st.subheader("Seasonal & Growth Patterns")
        st.markdown(
            f"- **Strongest Day:** **{eda['best_day_of_week']}** consistently records the highest average sales, "
            "while mid-week (especially Thursday) is lowest.\n"
            f"- **Strongest Month:** **{eda['best_month']}** peaks sharply due to holiday shopping.\n"
            f"- **Multi-Year Growth:** Mean daily sales expanded from **384,710** (2013) to **855,582** (2017 YTD), "
            "reflecting both same-store growth and 8 store openings."
        )
        st.dataframe(yearly[["year", "mean_daily_sales", "yoy_mean_growth_pct"]].round(2), width="stretch", hide_index=True)

    st.subheader("Actionable Recommendations")
    st.markdown(
        f"""
1. **Weekend & December Capacity Planning:** Because weekends (Saturday/Sunday) and **{eda['best_month']}** generate dramatically higher daily volume than mid-week periods, align staffing schedules and perishable replenishment (`PRODUCE`, `DAIRY`) to peak ahead of Friday–Sunday demand.
2. **Targeted Promotion Allocation:** Daily promotion count correlates positively with total sales (`r = {eda['promotion_impact']['daily_promo_sales_correlation']:.2f}`), and store-family days with promotions average `{eda['promotion_impact']['family_day_mean_sales_with_promo']:,.0f}` vs. `{eda['promotion_impact']['family_day_mean_sales_without_promo']:,.0f}` without. Prioritize promotional depth in high-traffic staples (`GROCERY I`, `BEVERAGES`).
3. **Holiday & Event Buffer Stock:** National holidays and special events average higher daily volume than regular days, while Jan 1 closures and Dec 25 shutdowns cause sharp drops; inventory planning should isolate calendar effects rather than smoothing over them.
4. **Operational Forecasting Cadence:** Deploy **{best_model['model']}** (lowest 90-day holdout RMSE `{best_model['rmse']:,.0f}`, MAPE `{best_model['mape']:.2f}%`) for baseline aggregate replenishment planning, paired with **XGBoost** when explicit promotion schedules or holiday overrides are available, and retrain monthly as new sales arrive.
"""
    )


def main() -> None:
    """Streamlit application entry point."""
    st.title("Sales Forecasting & Analytics System")

    with st.sidebar:
        st.header("Workspace Mode")
        workspace_mode = st.segmented_control(
            "Select dataset source",
            options=["Kaggle Demo", "Upload Your CSV"],
            default="Kaggle Demo",
            key="workspace_mode",
        )
        if workspace_mode is None:
            workspace_mode = "Kaggle Demo"

        st.markdown("---")
        if workspace_mode == "Kaggle Demo":
            st.header("Navigation")
            page = st.radio(
                "Go to Page",
                options=[
                    "Overview",
                    "Sales Analysis",
                    "Forecasting",
                    "Model Comparison",
                    "Business Insights",
                ],
            )
            st.markdown("---")
            st.caption("**Active Mode:** Kaggle Demo")
            st.caption("**Active Dataset:** Store Sales (Ecuador, 54 stores)")
        else:
            page = None
            upload_state = st.session_state.get("generic_upload_state", {})
            active_file = upload_state.get("filename") or "No file uploaded yet"
            st.caption("**Active Mode:** Upload Your CSV")
            st.caption(f"**Active Dataset:** `{active_file}`")
            st.caption("Available sections: Preview, Mapping, Validation, Trends, Seasonality, Forecasting & Export")

    if workspace_mode == "Upload Your CSV":
        render_generic_upload_mode()
        return

    try:
        with st.spinner("Loading preprocessed data and model artifacts..."):
            data = load_dashboard_data()
    except Exception as exc:
        st.error(f"Unable to load dashboard data: {exc}")
        st.stop()

    page_handlers = {
        "Overview": render_overview_page,
        "Sales Analysis": render_sales_analysis_page,
        "Forecasting": render_forecasting_page,
        "Model Comparison": render_model_comparison_page,
        "Business Insights": render_business_insights_page,
    }
    page_handlers[page](data)


if __name__ == "__main__":
    main()
