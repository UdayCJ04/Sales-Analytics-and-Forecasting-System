"""Streamlit UI workflow for generic user-uploaded CSV ingestion and analytics."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis.generic_analytics import (
    FREQUENCY_LABELS,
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
    PreparedDataset,
    ValidationReport,
    compute_file_hash,
    detect_column_candidates,
    inspect_uploaded_dataset,
    prepare_standardized_dataset,
    read_uploaded_csv,
)
from src.forecasting.forecast_engine import ForecastResult, run_generic_forecasting
from src.forecasting.validation import FREQUENCY_CONFIG, assess_forecast_suitability
from src.utils.formatting import format_exact_value, format_metric_value
from src.visualization.plots import (
    plotly_dimension_trends,
    plotly_generic_dimension_bar,
    plotly_generic_forecast,
    plotly_generic_trend,
    plotly_residual_diagnostics,
    plotly_validation_actual_vs_pred,
)

STATE_KEY = "generic_upload_state"


@st.cache_data(ttl="30m", max_entries=20, show_spinner=False)
def _cached_run_forecast(
    cache_key: tuple[Any, ...],
    _prepared: PreparedDataset,
    horizon_periods: int,
    primary_metric: str,
) -> ForecastResult:
    """Cache forecasting results strictly keyed by file hash, mapping, options, horizon, and metric."""
    _ = cache_key  # Included explicitly in Streamlit's cache key for dataset isolation
    return run_generic_forecasting(
        prepared=_prepared,
        horizon_periods=horizon_periods,
        primary_metric=primary_metric,
    )


def init_generic_session_state() -> dict[str, Any]:
    """Initialize isolated session storage for generic CSV uploads."""
    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = {
            "file_hash": None,
            "filename": None,
            "encoding": None,
            "raw_df": None,
            "prepared": None,
            "prepared_signature": None,
            "forecast_result": None,
            "forecast_signature": None,
        }
    return st.session_state[STATE_KEY]


def reset_generic_session_state() -> None:
    """Clear all uploaded dataset state to prevent stale results across uploads."""
    st.session_state[STATE_KEY] = {
        "file_hash": None,
        "filename": None,
        "encoding": None,
        "raw_df": None,
        "prepared": None,
        "prepared_signature": None,
        "forecast_result": None,
        "forecast_signature": None,
    }


def _render_validation_summary(report: ValidationReport, metric_label: str) -> None:
    """Display explicit Valid / Warning / Invalid validation status and diagnostic details."""
    if report.validation_state == "Invalid":
        st.error(
            "Validation Status: **Invalid** — Forecasting is unavailable until the validation errors are resolved."
        )
        for err in report.blocking_errors:
            st.error(err)
        return

    if report.validation_state == "Warning":
        st.warning(
            "Validation Status: **Warning** — Review the data-quality notices below before relying on analytics or forecasts."
        )
    else:
        st.success("Validation Status: **Valid** — No data-quality errors or warnings detected.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Rows", f"{report.raw_rows:,}", border=True)
    c2.metric("Valid Rows", f"{report.valid_row_count:,}", border=True)
    c3.metric(
        "Detected Frequency",
        FREQUENCY_LABELS.get(report.detected_frequency, report.detected_frequency),
        border=True,
    )
    c4.metric("Missing Time Periods", f"{report.missing_periods_count:,}", border=True)

    diag_rows = [
        {"Check": "Missing dates", "Count": report.missing_date_count, "Details": "Empty date cells"},
        {
            "Check": "Invalid date formats",
            "Count": report.invalid_date_count,
            "Details": ", ".join(report.invalid_date_examples) if report.invalid_date_examples else "None",
        },
        {"Check": f"Missing {metric_label}", "Count": report.missing_sales_count, "Details": "Empty target cells"},
        {
            "Check": f"Non-numeric {metric_label}",
            "Count": report.non_numeric_sales_count,
            "Details": ", ".join(report.non_numeric_sales_examples) if report.non_numeric_sales_examples else "None",
        },
        {"Check": "Target unique values", "Count": report.target_unique_count, "Details": "Binary/low-cardinality warning if <= 5"},
        {"Check": "Negative values", "Count": report.negative_sales_count, "Details": "Values < 0"},
        {"Check": "Exact duplicate rows", "Count": report.exact_duplicate_rows, "Details": "Identical across mapped columns"},
        {"Check": "Duplicate key rows", "Count": report.duplicate_key_rows, "Details": "Repeated (date[, category, store])"},
        {
            "Check": "Multi-row dates (distinct keys)",
            "Count": report.multi_obs_same_date_distinct_keys,
            "Details": "Legitimate multiple records across distinct categories/locations",
        },
        {
            "Check": "Missing time periods",
            "Count": report.missing_periods_count,
            "Details": ", ".join(report.missing_periods_preview) if report.missing_periods_preview else "None",
        },
        {
            "Check": "Irregular date intervals",
            "Count": report.irregular_interval_count,
            "Details": (
                f"Median {report.median_interval_days}d (min {report.min_interval_days}d, max {report.max_interval_days}d)"
                if report.median_interval_days is not None
                else "Not enough dates"
            ),
        },
    ]

    for warn in report.warnings:
        st.warning(warn)

    with st.expander("Detailed validation checks", expanded=False):
        st.dataframe(
            pd.DataFrame(diag_rows),
            hide_index=True,
            width="stretch",
            alt="Validation check details",
        )


def _render_generic_analytics(prepared: PreparedDataset) -> None:
    """Render adaptive analytics dashboard for the standardized dataset."""
    kpis = compute_generic_kpis(prepared)
    label = kpis["metric_label"]
    series_df = prepared.series_df
    detail_df = prepared.detail_df

    st.subheader(f"Analytics Summary — {prepared.filename}")
    st.caption(
        f"Active Dataset Context: `{prepared.context_id}` | "
        f"Range: `{kpis['date_min']}` to `{kpis['date_max']}` | "
        f"Frequency: **{kpis['frequency_label']}**"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        f"Total {label}",
        format_metric_value(kpis["total_value"], label, compact=True),
        border=True,
        help=f"Exact total: {format_exact_value(kpis['total_value'], label)}",
    )
    k2.metric(
        f"Average {label}",
        format_metric_value(kpis["mean_value"], label, compact=True),
        border=True,
        help=f"Exact period average: {format_exact_value(kpis['mean_value'], label)}",
    )
    k3.metric(
        f"Min / Max {label}",
        f"{format_metric_value(kpis['min_value'], label)} / {format_metric_value(kpis['max_value'], label)}",
        border=True,
        help=f"Min: {format_exact_value(kpis['min_value'], label)} | Max: {format_exact_value(kpis['max_value'], label)}",
    )
    k4.metric("Time Periods", f"{kpis['observation_count']:,}", border=True)
    k5.metric("Standardized Records", f"{kpis['record_count']:,}", border=True)

    trends = compute_generic_trend_views(series_df, kpis["detected_frequency"])
    growth_metrics = compute_growth_and_trend_metrics(series_df, kpis["detected_frequency"])
    seasonality = compute_generic_seasonality(series_df, kpis["detected_frequency"])
    cat_df = compute_dimension_breakdown(detail_df, "category") if kpis["has_category"] else None
    store_df = compute_dimension_breakdown(detail_df, "store") if kpis["has_store"] else None

    insights = build_generic_insights(
        kpis,
        seasonality,
        category_df=cat_df,
        store_df=store_df,
        growth_metrics=growth_metrics,
    )
    with st.container(border=True):
        st.markdown("**Observed Dataset Summary**")
        for bullet in insights:
            st.markdown(f"- {bullet}")

    tab_names = ["Trends", "Seasonality"]
    if cat_df is not None:
        tab_names.append("Categories")
    if store_df is not None:
        tab_names.append("Locations")
    tab_names.extend(["Forecasting & Export", "Standardized Data & Log"])

    tabs = st.tabs(tab_names)
    tab_map = dict(zip(tab_names, tabs))

    with tab_map["Trends"]:
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Trend Direction", growth_metrics["trend_direction"], border=True)
        pct_g = growth_metrics["pct_growth"]
        g2.metric(
            "Overall Growth (First → Last)",
            format_metric_value(growth_metrics["absolute_growth"], label, compact=True),
            delta=f"{pct_g:+.1f}%" if pct_g is not None else None,
            border=True,
            help="Percentage omitted when initial period is zero.",
        )
        vs_mean = growth_metrics["latest_vs_mean_pct"]
        g3.metric(
            "Latest vs. Historical Mean",
            format_metric_value(growth_metrics["latest_value"], label, compact=True),
            delta=f"{vs_mean:+.1f}%" if vs_mean is not None else None,
            border=True,
        )
        hp = growth_metrics["highest_period"]
        g4.metric(
            "Peak Period",
            format_metric_value(hp["value"], label, compact=True) if hp else "N/A",
            delta=hp["date"] if hp else None,
            delta_color="off",
            border=True,
        )

        show_roll = st.checkbox(
            f"Overlay {trends['rolling_label']}",
            value=True,
            key=f"roll_{prepared.context_id}",
        )
        st.plotly_chart(
            plotly_generic_trend(
                trends["native_trend"],
                metric_label=label,
                rolling_label=trends["rolling_label"],
                frequency_label=kpis["frequency_label"],
                show_rolling=show_roll,
            ),
            width="stretch",
        )

        if len(trends["native_trend"]) >= 3:
            fig_vol = px.line(
                trends["native_trend"],
                x="date",
                y="rolling_std",
                title=f"Rolling Volatility ({trends['rolling_window']}-Period Rolling Std Dev of {label})",
                labels={"date": "Date", "rolling_std": f"Rolling Std Dev ({label})"},
                template="plotly_white",
            )
            st.plotly_chart(fig_vol, width="stretch")

        rollup_cols = st.columns(2)
        if not trends["weekly_trend"].empty:
            with rollup_cols[0]:
                fig_wk = px.bar(
                    trends["weekly_trend"],
                    x="date",
                    y="total_sales",
                    title=f"Weekly Total {label}",
                    labels={"date": "Week", "total_sales": label},
                    template="plotly_white",
                )
                st.plotly_chart(fig_wk, width="stretch")
        if not trends["monthly_trend"].empty:
            target_col = rollup_cols[1] if not trends["weekly_trend"].empty else rollup_cols[0]
            with target_col:
                fig_mo = px.bar(
                    trends["monthly_trend"],
                    x="date",
                    y="total_sales",
                    title=f"Monthly Total {label}",
                    labels={"date": "Month", "total_sales": label},
                    template="plotly_white",
                )
                st.plotly_chart(fig_mo, width="stretch")

        with st.expander("Period-over-period change table", expanded=False):
            st.dataframe(
                growth_metrics["period_changes"].tail(60).round(2),
                hide_index=True,
                width="stretch",
                alt="Period-over-period changes",
            )

    with tab_map["Seasonality"]:
        monthly_s = seasonality["monthly_summary"]
        dow_s = seasonality["dow_summary"]
        yearly_s = seasonality["yearly_summary"]

        for note in seasonality["notes"]:
            st.info(note)

        if monthly_s.empty and dow_s.empty and yearly_s.empty:
            st.info(
                "Insufficient distinct months, weekdays, or years to display seasonal breakdowns."
            )
        else:
            s_cols = st.columns(2)
            if not monthly_s.empty:
                with s_cols[0]:
                    fig_m = px.bar(
                        monthly_s,
                        x="month_name",
                        y="mean_value",
                        title=f"Average {label} by Month",
                        labels={"month_name": "Month", "mean_value": f"Average {label}"},
                        template="plotly_white",
                    )
                    st.plotly_chart(fig_m, width="stretch")
            if not dow_s.empty:
                target_col = s_cols[1] if not monthly_s.empty else s_cols[0]
                with target_col:
                    fig_d = px.bar(
                        dow_s,
                        x="day_name",
                        y="mean_value",
                        title=f"Average {label} by Day of Week",
                        labels={"day_name": "Day of Week", "mean_value": f"Average {label}"},
                        template="plotly_white",
                    )
                    st.plotly_chart(fig_d, width="stretch")

            if not yearly_s.empty:
                st.subheader("Year-over-Year (YoY) Comparison")
                st.dataframe(
                    yearly_s.rename(
                        columns={
                            "year": "Year",
                            "periods": "Observed Periods",
                            "total_value": f"Total {label}",
                            "mean_value": f"Mean {label}",
                            "yoy_total_growth_pct": "YoY Total Growth %",
                        }
                    ).round(2),
                    hide_index=True,
                    width="stretch",
                    alt="Year-over-year comparison table",
                )

    if cat_df is not None:
        with tab_map["Categories"]:
            top_n_cat = st.slider(
                "Top categories to display",
                min_value=1,
                max_value=max(1, min(30, len(cat_df))),
                value=min(10, len(cat_df)),
                key=f"top_cat_{prepared.context_id}",
            ) if len(cat_df) > 1 else 1
            st.plotly_chart(
                plotly_generic_dimension_bar(cat_df, "category", label, top_n=top_n_cat),
                width="stretch",
            )
            cat_trends = compute_dimension_trends(detail_df, "category", top_n=min(5, len(cat_df)))
            if len(cat_trends["date"].unique()) >= 2:
                st.plotly_chart(
                    plotly_dimension_trends(cat_trends, "category", label),
                    width="stretch",
                )
            st.dataframe(
                cat_df.rename(
                    columns={
                        "category": f"Category ({prepared.mapping.category_col})",
                        "total_value": f"Total {label}",
                        "mean_value": f"Mean {label}",
                        "min_value": f"Min {label}",
                        "max_value": f"Max {label}",
                        "record_count": "Records",
                        "share_pct": "Share %",
                    }
                ).round(2),
                hide_index=True,
                width="stretch",
                alt=f"Category breakdown by {label}",
            )

    if store_df is not None:
        with tab_map["Locations"]:
            top_n_store = st.slider(
                "Top locations to display",
                min_value=1,
                max_value=max(1, min(30, len(store_df))),
                value=min(10, len(store_df)),
                key=f"top_store_{prepared.context_id}",
            ) if len(store_df) > 1 else 1
            st.plotly_chart(
                plotly_generic_dimension_bar(store_df, "store", label, top_n=top_n_store),
                width="stretch",
            )
            loc_trends = compute_dimension_trends(detail_df, "store", top_n=min(5, len(store_df)))
            if len(loc_trends["date"].unique()) >= 2:
                st.plotly_chart(
                    plotly_dimension_trends(loc_trends, "store", label),
                    width="stretch",
                )
            st.dataframe(
                store_df.rename(
                    columns={
                        "store": f"Location ({prepared.mapping.store_col})",
                        "total_value": f"Total {label}",
                        "mean_value": f"Mean {label}",
                        "min_value": f"Min {label}",
                        "max_value": f"Max {label}",
                        "record_count": "Records",
                        "share_pct": "Share %",
                    }
                ).round(2),
                hide_index=True,
                width="stretch",
                alt=f"Location breakdown by {label}",
            )

    with tab_map["Standardized Data & Log"]:
        st.markdown("**Column Mapping**")
        mapping_rows = [
            {"Internal Field": "date", "Original CSV Column": prepared.mapping.date_col},
            {"Internal Field": "total_sales", "Original CSV Column": f"{prepared.mapping.sales_col} (Label: {label})"},
            {"Internal Field": "category", "Original CSV Column": prepared.mapping.category_col or "Not provided"},
            {"Internal Field": "store", "Original CSV Column": prepared.mapping.store_col or "Not provided"},
        ]
        st.dataframe(
            pd.DataFrame(mapping_rows),
            hide_index=True,
            width="stretch",
            alt="Column mapping summary",
        )
        st.markdown("**Processing Decisions**")
        for item in prepared.processing_log:
            st.markdown(f"- {item}")
        st.markdown("**Standardized Time-Series Preview**")
        st.dataframe(
            series_df.head(100),
            hide_index=True,
            width="stretch",
            alt="Standardized time-series preview",
        )

    with tab_map["Forecasting & Export"]:
        _render_generic_forecasting_tab(prepared)


def _render_generic_forecasting_tab(prepared: PreparedDataset) -> None:
    """Render suitability diagnostics, model comparison, forecast chart, and CSV/report exports."""
    state = init_generic_session_state()
    label = prepared.mapping.metric_label
    suitability = assess_forecast_suitability(prepared)

    st.markdown("### Dataset Suitability Assessment")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Valid Periods", f"{suitability.valid_observation_count:,}", border=True)
    s2.metric("Detected Frequency", suitability.frequency_label, border=True)
    s3.metric("Seasonal Cycles", f"{suitability.seasonal_cycles_available:.1f}", border=True)
    s4.metric("Unfilled Gaps", f"{suitability.remaining_missing_periods:,}", border=True)

    for reason in suitability.blocking_reasons:
        st.error(reason)
    for warn in suitability.warnings:
        st.warning(warn)

    if not suitability.is_suitable:
        st.error(
            "Forecasting is unavailable until the validation errors are resolved. "
            "Adjust your dataset or preparation options above."
        )
        return

    freq_cfg = FREQUENCY_CONFIG[suitability.detected_frequency]
    horizon_options = freq_cfg["horizon_options"]
    default_h = freq_cfg["default_horizon"]
    default_idx = horizon_options.index(default_h) if default_h in horizon_options else 0

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        horizon_periods = st.selectbox(
            f"Forecast horizon ({suitability.period_unit})",
            options=horizon_options,
            index=default_idx,
            format_func=lambda h: f"{h} {suitability.period_unit}",
            key=f"fc_horizon_{prepared.context_id}",
        )
    with f_col2:
        primary_metric = st.selectbox(
            "Primary selection metric",
            options=["rmse", "mae", "wape"],
            format_func=lambda m: {
                "rmse": "RMSE (Root Mean Squared Error)",
                "mae": "MAE (Mean Absolute Error)",
                "wape": "WAPE (Weighted Absolute Percentage Error)",
            }[m],
            key=f"fc_metric_{prepared.context_id}",
        )

    current_fc_sig = (prepared.context_id, int(horizon_periods), primary_metric)
    run_fc = st.button(
        "Run Forecasting & Model Comparison",
        type="primary",
        key=f"btn_forecast_{prepared.context_id}",
    )

    if run_fc:
        with st.spinner("Running chronological validation and fitting best model..."):
            cache_key = (
                prepared.file_hash,
                prepared.mapping,
                prepared.options,
                int(horizon_periods),
                primary_metric,
            )
            fc_res = _cached_run_forecast(
                cache_key=cache_key,
                _prepared=prepared,
                horizon_periods=int(horizon_periods),
                primary_metric=primary_metric,
            )
        state["forecast_result"] = fc_res
        state["forecast_signature"] = current_fc_sig

    fc_res: ForecastResult | None = state.get("forecast_result")
    if fc_res is None:
        st.info("Choose a horizon and click **Run Forecasting & Model Comparison** to evaluate models and generate forecasts.")
        return

    if state.get("forecast_signature") != current_fc_sig:
        st.info(
            "Forecast horizon or selection metric changed — click **Run Forecasting & Model Comparison** to refresh results."
        )
        return

    # Reliability tier indicator
    rel = fc_res.reliability
    if rel.tier == "Strong validation evidence":
        st.success(f"Forecast Reliability: **{rel.tier}** — {rel.summary}")
    elif rel.tier == "Limited validation evidence":
        st.warning(f"Forecast Reliability: **{rel.tier}** — {rel.summary}")
    else:
        st.error(f"Forecast Reliability: **{rel.tier}** — {rel.summary}")

    with st.expander("Reliability factors & interpretation", expanded=False):
        for factor in rel.factors:
            st.markdown(f"- {factor}")

    if fc_res.best_model_name is None or fc_res.forecast_df.empty:
        st.error("No eligible forecasting model succeeded on this dataset. Review the eligibility table below.")
    else:
        best_row = fc_res.comparison_df.loc[
            fc_res.comparison_df["model_name"] == fc_res.best_model_name
        ].iloc[0]
        score_val = best_row.get(primary_metric)
        score_str = f"{score_val:,.2f}" if pd.notna(score_val) else f"RMSE {best_row['rmse']:,.2f}"
        folds_eval = int(best_row.get("folds_evaluated", 0) or 0)
        st.success(
            f"Selected Model: **{fc_res.best_model_name}** "
            f"({primary_metric.upper()} = {score_str}, {folds_eval} chronological fold(s)) via {fc_res.validation_methodology}. "
            "Selection reflects historical validation performance among eligible candidates, not guaranteed future accuracy."
        )

        st.plotly_chart(
            plotly_generic_forecast(
                history_df=prepared.series_df,
                forecast_df=fc_res.forecast_df,
                metric_label=label,
                model_name=fc_res.best_model_name,
                horizon_periods=fc_res.horizon_periods,
                period_unit=fc_res.period_unit,
            ),
            width="stretch",
        )
        st.caption(
            "95% prediction intervals (shaded band) indicate the statistical range where future values would fall under model assumptions; "
            "they are displayed only for ARIMA/SARIMA and omitted for Naive, Seasonal Naive, and XGBoost."
        )

    st.markdown("### Model Comparison (Chronological Validation)")
    st.caption(
        f"Methodology: **{fc_res.validation_methodology}** | Primary metric: **{primary_metric.upper()}**. "
        "All candidate models were trained strictly on earlier observations and scored on later unseen periods. "
        "MAPE is left blank (`None`) when actuals include zero or near-zero values."
    )
    st.dataframe(
        fc_res.comparison_df.round({"mae": 2, "rmse": 2, "mape": 2, "wape": 2}),
        hide_index=True,
        width="stretch",
        alt="Model comparison metrics table",
    )

    evaluated_only = fc_res.comparison_df.loc[
        fc_res.comparison_df["validation_status"] == "Evaluated"
    ]
    if len(evaluated_only) >= 2:
        fig_comp = px.bar(
            evaluated_only.melt(
                id_vars=["model_name"],
                value_vars=["mae", "rmse"],
                var_name="Metric",
                value_name="Error",
            ).assign(Metric=lambda d: d["Metric"].str.upper()),
            x="model_name",
            y="Error",
            color="Metric",
            barmode="group",
            title=f"Validation Error Comparison ({label})",
            labels={"model_name": "Model"},
            template="plotly_white",
        )
        st.plotly_chart(fig_comp, width="stretch")

    # Validation Diagnostics & Residual Analysis for evaluated models
    if not fc_res.validation_predictions_df.empty and fc_res.residual_diagnostics:
        st.markdown("### Validation Diagnostics & Residual Analysis")
        eval_names = list(fc_res.residual_diagnostics.keys())
        default_diag_idx = eval_names.index(fc_res.best_model_name) if fc_res.best_model_name in eval_names else 0
        diag_model = st.selectbox(
            "Inspect validation diagnostics for model",
            options=eval_names,
            index=default_diag_idx,
            key=f"diag_model_{prepared.context_id}_{fc_res.horizon_periods}_{primary_metric}",
        )
        diag_stats = fc_res.residual_diagnostics[diag_model]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Mean Residual (Bias)", format_metric_value(diag_stats["mean_residual"], label), border=True)
        d2.metric("Residual Std Dev", format_metric_value(diag_stats["std_residual"], label), border=True)
        d3.metric("Median Abs Error", format_metric_value(diag_stats["median_abs_error"], label), border=True)
        d4.metric("Max Abs Error", format_metric_value(diag_stats["max_abs_error"], label), border=True)

        st.plotly_chart(
            plotly_validation_actual_vs_pred(fc_res.validation_predictions_df, diag_model, label),
            width="stretch",
        )
        st.plotly_chart(
            plotly_residual_diagnostics(fc_res.validation_predictions_df, diag_model, label),
            width="stretch",
        )

    with st.expander("Model eligibility & exclusion details", expanded=False):
        elig_df = pd.DataFrame(
            [
                {
                    "Model": e.model_name,
                    "Eligible": "Yes" if e.eligible else "No",
                    "Supports Intervals": "Yes" if e.supports_intervals else "No",
                    "Reason": e.reason,
                }
                for e in fc_res.eligibility
            ]
        )
        st.dataframe(elig_df, hide_index=True, width="stretch", alt="Model eligibility table")

    if not fc_res.forecast_df.empty:
        st.markdown(f"### Forecast Output & Export ({fc_res.best_model_name})")
        st.dataframe(
            fc_res.forecast_df.round({"predicted_value": 2, "lower_bound": 2, "upper_bound": 2}),
            hide_index=True,
            width="stretch",
            alt="Forecast values table",
        )

        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                label="Download Forecast CSV",
                data=fc_res.forecast_df.to_csv(index=False).encode("utf-8"),
                file_name=f"forecast_{prepared.context_id}_{fc_res.horizon_periods}{fc_res.frequency.lower()}.csv",
                mime="text/csv",
                key=f"dl_fc_{prepared.context_id}_{fc_res.horizon_periods}_{primary_metric}",
                width="stretch",
            )
        with dl2:
            st.download_button(
                label="Download Model Comparison CSV",
                data=fc_res.comparison_df.to_csv(index=False).encode("utf-8"),
                file_name=f"model_comparison_{prepared.context_id}.csv",
                mime="text/csv",
                key=f"dl_comp_{prepared.context_id}_{fc_res.horizon_periods}_{primary_metric}",
                width="stretch",
            )
        with dl3:
            st.download_button(
                label="Download Forecast Report (.md)",
                data=fc_res.report_text.encode("utf-8"),
                file_name=f"forecast_report_{prepared.context_id}.md",
                mime="text/markdown",
                key=f"dl_rep_{prepared.context_id}_{fc_res.horizon_periods}_{primary_metric}",
                width="stretch",
            )


def render_generic_upload_mode() -> None:
    """Render the complete Milestone 1 generic CSV upload, validation, and analytics workflow."""
    st.header("Upload Your Own Sales CSV")
    st.caption(
        "Upload any sales CSV to inspect data quality, map columns to a standardized schema, "
        "choose missing-period handling, and explore analytics — completely isolated from Kaggle demo data."
    )

    state = init_generic_session_state()

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="generic_csv_uploader",
        help="Your file stays in this browser session and never modifies Kaggle demo datasets.",
    )

    if uploaded is None:
        if state["file_hash"] is not None:
            reset_generic_session_state()
        st.info("Upload a `.csv` file above to begin. At minimum, your file needs a date column and a numeric target column.")
        return

    file_bytes = uploaded.getvalue()
    file_hash = compute_file_hash(file_bytes)

    # Isolate each uploaded file: wipe previous state whenever file bytes change
    if state["file_hash"] != file_hash:
        try:
            raw_df, encoding = read_uploaded_csv(file_bytes, uploaded.name)
        except ValueError as exc:
            reset_generic_session_state()
            st.error(str(exc))
            return

        state["file_hash"] = file_hash
        state["filename"] = uploaded.name
        state["encoding"] = encoding
        state["raw_df"] = raw_df
        state["prepared"] = None
        state["prepared_signature"] = None
        state["forecast_result"] = None
        state["forecast_signature"] = None

    raw_df: pd.DataFrame = state["raw_df"]
    columns = list(raw_df.columns)
    candidates = detect_column_candidates(raw_df)

    with st.expander(f"1. Raw CSV Preview — {state['filename']} ({len(raw_df):,} rows × {len(columns)} cols)", expanded=True):
        st.dataframe(raw_df.head(20), width="stretch", alt="Uploaded CSV preview")

    st.subheader("2. Map Columns & Metric Label")

    if not candidates.date_columns:
        state["prepared"] = None
        state["prepared_signature"] = None
        state["forecast_result"] = None
        state["forecast_signature"] = None
        st.error("No valid date column found.")
        st.error(
            "No valid date column detected. This dataset cannot be used for time-series forecasting. "
            "Numeric counters, IDs, and plain numbers are not treated as calendar dates."
        )
        return

    if not candidates.numeric_target_columns:
        state["prepared"] = None
        state["prepared_signature"] = None
        state["forecast_result"] = None
        state["forecast_signature"] = None
        st.error("No valid numeric target column found. Time-series forecasting requires a numeric target column.")
        return

    target_options = candidates.numeric_target_columns + candidates.other_target_columns
    optional_pool = candidates.categorical_columns + [
        c for c in columns if c not in candidates.categorical_columns and c not in candidates.date_columns
    ]
    optional_choices = ["(None)"] + optional_pool

    c_map1, c_map2, c_map3 = st.columns(3)
    with c_map1:
        date_default_idx = (
            candidates.date_columns.index(candidates.suggested_date)
            if candidates.suggested_date in candidates.date_columns
            else 0
        )
        date_col = st.selectbox(
            "Date column *",
            options=candidates.date_columns,
            index=date_default_idx,
            key=f"map_date_{file_hash}",
            help="Only columns containing genuinely parseable calendar dates across the dataset are listed.",
        )
        cat_default_idx = (
            optional_choices.index(candidates.suggested_category)
            if candidates.suggested_category in optional_choices
            else 0
        )
        cat_choice = st.selectbox(
            "Category / Product column (optional)",
            options=optional_choices,
            index=cat_default_idx,
            key=f"map_cat_{file_hash}",
        )
    with c_map2:
        sales_default_idx = (
            target_options.index(candidates.suggested_target)
            if candidates.suggested_target in target_options
            else 0
        )
        sales_col = st.selectbox(
            "Target / Metric column *",
            options=target_options,
            index=sales_default_idx,
            key=f"map_sales_{file_hash}",
            help="Numeric columns with meaningful variation are prioritized first.",
        )
        store_default_idx = (
            optional_choices.index(candidates.suggested_store)
            if candidates.suggested_store in optional_choices
            else 0
        )
        store_choice = st.selectbox(
            "Store / Location column (optional)",
            options=optional_choices,
            index=store_default_idx,
            key=f"map_store_{file_hash}",
        )
    with c_map3:
        metric_label = st.text_input(
            "Metric label *",
            value="Revenue",
            max_chars=40,
            key=f"metric_label_{file_hash}",
            help="Used in KPI cards, chart titles, and summaries (e.g., Revenue, Sales, Units Sold).",
        ).strip()

    mapping = DatasetMapping(
        date_col=date_col,
        sales_col=sales_col,
        category_col=None if cat_choice == "(None)" else cat_choice,
        store_col=None if store_choice == "(None)" else store_choice,
        metric_label=metric_label or "Sales",
    )

    st.subheader("3. Validation & Data Preparation Options")
    report = inspect_uploaded_dataset(raw_df, mapping)
    _render_validation_summary(report, mapping.metric_label)

    if report.validation_state == "Invalid":
        state["prepared"] = None
        state["prepared_signature"] = None
        state["forecast_result"] = None
        state["forecast_signature"] = None
        return

    o_col1, o_col2, o_col3, o_col4 = st.columns(4)
    with o_col1:
        invalid_strategy = st.selectbox(
            "Invalid / missing rows",
            options=["drop_invalid", "fail"],
            format_func=lambda v: "Drop invalid/missing rows" if v == "drop_invalid" else "Fail if any invalid rows",
            key=f"opt_invalid_{file_hash}",
        )
    with o_col2:
        negative_strategy = st.selectbox(
            "Negative values",
            options=["keep", "drop", "clip_zero"],
            format_func=lambda v: {"keep": "Keep as-is", "drop": "Drop negative rows", "clip_zero": "Clip negatives to 0"}[v],
            key=f"opt_neg_{file_hash}",
        )
    with o_col3:
        dup_strategy = st.selectbox(
            "Duplicate records",
            options=["sum", "mean", "keep_first"],
            format_func=lambda v: {"sum": "Sum per period/key", "mean": "Average per period/key", "keep_first": "Keep first row"}[v],
            key=f"opt_dup_{file_hash}",
        )
    with o_col4:
        missing_strategy = st.selectbox(
            "Missing time periods",
            options=["leave_gaps", "fill_zero", "forward_fill", "linear_interpolate"],
            format_func=lambda v: {
                "leave_gaps": "Leave gaps as-is (recommended)",
                "fill_zero": "Fill missing periods with 0",
                "forward_fill": "Forward-fill prior period",
                "linear_interpolate": "Linearly interpolate gaps",
            }[v],
            key=f"opt_missing_{file_hash}",
        )

    options = PreparationOptions(
        invalid_row_strategy=invalid_strategy,
        negative_strategy=negative_strategy,
        duplicate_strategy=dup_strategy,
        missing_period_strategy=missing_strategy,
    )
    current_signature = (file_hash, mapping, options)

    run_clicked = st.button(
        "Prepare & Analyze Dataset",
        type="primary",
        key=f"btn_prepare_{file_hash}",
    )

    if run_clicked:
        try:
            with st.spinner("Validating, standardizing, and computing analytics..."):
                prepared = prepare_standardized_dataset(
                    raw_df=raw_df,
                    mapping=mapping,
                    options=options,
                    file_hash=file_hash,
                    filename=state["filename"],
                )
            state["prepared"] = prepared
            state["prepared_signature"] = current_signature
            state["forecast_result"] = None
            state["forecast_signature"] = None
        except ValueError as exc:
            state["prepared"] = None
            state["prepared_signature"] = None
            state["forecast_result"] = None
            state["forecast_signature"] = None
            st.error(str(exc))
            return

    if state["prepared"] is not None:
        if state["prepared_signature"] != current_signature:
            state["forecast_result"] = None
            state["forecast_signature"] = None
            st.info(
                "Column mapping or preparation options changed — click **Prepare & Analyze Dataset** to update results."
            )
        else:
            st.divider()
            _render_generic_analytics(state["prepared"])
