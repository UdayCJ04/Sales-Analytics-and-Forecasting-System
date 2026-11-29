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
    compute_generic_kpis,
    compute_generic_seasonality,
    compute_generic_trend_views,
)
from src.data.generic_ingestion import (
    DatasetMapping,
    PreparationOptions,
    PreparedDataset,
    ValidationReport,
    compute_file_hash,
    inspect_uploaded_dataset,
    prepare_standardized_dataset,
    read_uploaded_csv,
    suggest_column_mapping,
)
from src.visualization.plots import (
    plotly_generic_dimension_bar,
    plotly_generic_trend,
)

STATE_KEY = "generic_upload_state"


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
    }


def _render_validation_summary(report: ValidationReport, metric_label: str) -> None:
    """Display non-destructive validation diagnostics and warnings."""
    if report.blocking_errors:
        for err in report.blocking_errors:
            st.error(err)
        return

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
        {"Check": "Negative values", "Count": report.negative_sales_count, "Details": "Values < 0"},
        {"Check": "Exact duplicate rows", "Count": report.exact_duplicate_rows, "Details": "Identical across mapped columns"},
        {"Check": "Duplicate key rows", "Count": report.duplicate_key_rows, "Details": "Repeated (date[, category, store])"},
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

    if report.warnings:
        for warn in report.warnings:
            st.warning(warn)
    else:
        st.success("No data-quality issues detected in the selected columns.")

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
        f"Dataset Context: `{prepared.context_id}` | "
        f"Range: `{kpis['date_min']}` to `{kpis['date_max']}` | "
        f"Frequency: **{kpis['frequency_label']}**"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"Total {label}", f"{kpis['total_value']:,.2f}", border=True)
    k2.metric(f"Average {label}", f"{kpis['mean_value']:,.2f}", border=True)
    k3.metric(f"Min / Max {label}", f"{kpis['min_value']:,.0f} / {kpis['max_value']:,.0f}", border=True)
    k4.metric("Time Periods", f"{kpis['observation_count']:,}", border=True)
    k5.metric("Standardized Records", f"{kpis['record_count']:,}", border=True)

    trends = compute_generic_trend_views(series_df, kpis["detected_frequency"])
    seasonality = compute_generic_seasonality(series_df, kpis["detected_frequency"])
    cat_df = compute_dimension_breakdown(detail_df, "category") if kpis["has_category"] else None
    store_df = compute_dimension_breakdown(detail_df, "store") if kpis["has_store"] else None

    insights = build_generic_insights(kpis, seasonality, category_df=cat_df, store_df=store_df)
    with st.container(border=True):
        st.markdown("**Observed Dataset Summary**")
        for bullet in insights:
            st.markdown(f"- {bullet}")

    tab_names = ["Trends", "Seasonality"]
    if cat_df is not None:
        tab_names.append("Categories")
    if store_df is not None:
        tab_names.append("Stores / Locations")
    tab_names.append("Standardized Data & Log")

    tabs = st.tabs(tab_names)
    tab_map = dict(zip(tab_names, tabs))

    with tab_map["Trends"]:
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

    with tab_map["Seasonality"]:
        monthly_s = seasonality["monthly_summary"]
        dow_s = seasonality["dow_summary"]
        if monthly_s.empty and dow_s.empty:
            st.info(
                "Not enough distinct calendar months or weekdays in this dataset to compute seasonal summaries."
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
        with tab_map["Stores / Locations"]:
            top_n_store = st.slider(
                "Top stores/locations to display",
                min_value=1,
                max_value=max(1, min(30, len(store_df))),
                value=min(10, len(store_df)),
                key=f"top_store_{prepared.context_id}",
            ) if len(store_df) > 1 else 1
            st.plotly_chart(
                plotly_generic_dimension_bar(store_df, "store", label, top_n=top_n_store),
                width="stretch",
            )
            st.dataframe(
                store_df.rename(
                    columns={
                        "store": f"Store ({prepared.mapping.store_col})",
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
                alt=f"Store breakdown by {label}",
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

    raw_df: pd.DataFrame = state["raw_df"]
    columns = list(raw_df.columns)
    suggestions = suggest_column_mapping(columns)

    with st.expander(f"1. Raw CSV Preview — {state['filename']} ({len(raw_df):,} rows × {len(columns)} cols)", expanded=True):
        st.dataframe(raw_df.head(20), width="stretch", alt="Uploaded CSV preview")

    st.subheader("2. Map Columns & Metric Label")
    optional_choices = ["(None)"] + columns
    c_map1, c_map2, c_map3 = st.columns(3)
    with c_map1:
        date_default_idx = columns.index(suggestions["date_col"]) if suggestions["date_col"] in columns else 0
        date_col = st.selectbox("Date column *", options=columns, index=date_default_idx, key=f"map_date_{file_hash}")
        cat_default_idx = optional_choices.index(suggestions["category_col"]) if suggestions["category_col"] in optional_choices else 0
        cat_choice = st.selectbox("Category / Product column (optional)", options=optional_choices, index=cat_default_idx, key=f"map_cat_{file_hash}")
    with c_map2:
        sales_default_idx = columns.index(suggestions["sales_col"]) if suggestions["sales_col"] in columns else 0
        sales_col = st.selectbox("Sales / Target column *", options=columns, index=sales_default_idx, key=f"map_sales_{file_hash}")
        store_default_idx = optional_choices.index(suggestions["store_col"]) if suggestions["store_col"] in optional_choices else 0
        store_choice = st.selectbox("Store / Location column (optional)", options=optional_choices, index=store_default_idx, key=f"map_store_{file_hash}")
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

    if not report.is_valid_structure:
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
        except ValueError as exc:
            state["prepared"] = None
            state["prepared_signature"] = None
            st.error(str(exc))
            return

    if state["prepared"] is not None:
        if state["prepared_signature"] != current_signature:
            st.info(
                "Column mapping or preparation options changed — click **Prepare & Analyze Dataset** to update results."
            )
        else:
            st.divider()
            _render_generic_analytics(state["prepared"])
