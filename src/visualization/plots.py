"""Reusable Matplotlib/Seaborn report charts and interactive Plotly figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

sns.set_theme(style="whitegrid", palette="deep")


def save_daily_trend_plot(daily_sales: pd.DataFrame, out_path: Path) -> Path:
    """Save daily total sales with 7-day and 30-day rolling averages."""
    df = daily_sales.sort_values("date").copy()
    df["roll_7"] = df["total_sales"].rolling(7, min_periods=1).mean()
    df["roll_30"] = df["total_sales"].rolling(30, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(df["date"], df["total_sales"], alpha=0.35, linewidth=0.9, label="Daily Total Sales")
    ax.plot(df["date"], df["roll_7"], linewidth=1.6, label="7-Day Rolling Mean")
    ax.plot(df["date"], df["roll_30"], linewidth=2.2, color="#d62728", label="30-Day Rolling Mean")
    ax.set_title("Historical Total Daily Sales Across All Stores (2013–2017)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_monthly_yearly_plot(
    monthly_df: pd.DataFrame,
    yearly_df: pd.DataFrame,
    dow_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Save a 3-panel temporal breakdown (yearly, monthly, and day-of-week)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    sns.barplot(data=yearly_df, x="year", y="mean_daily_sales", ax=axes[0], color="#1f77b4")
    axes[0].set_title("Mean Daily Sales by Year")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Mean Daily Sales")

    sns.barplot(data=monthly_df, x="month", y="mean_daily_sales", ax=axes[1], color="#2ca02c")
    axes[1].set_title("Mean Daily Sales by Month")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Mean Daily Sales")

    sns.barplot(data=dow_df, x="day_name", y="mean_daily_sales", ax=axes[2], color="#ff7f0e")
    axes[2].set_title("Mean Daily Sales by Day of Week")
    axes[2].set_xlabel("Day of Week")
    axes[2].set_ylabel("Mean Daily Sales")
    axes[2].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_decomposition_plot(decomp_df: pd.DataFrame, out_path: Path) -> Path:
    """Save additive seasonal decomposition components (observed, trend, seasonal, resid)."""
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    components = [
        ("observed", "Observed Daily Sales"),
        ("trend", "Trend Component"),
        ("seasonal", "Weekly Seasonal Component (Period=7)"),
        ("resid", "Residual Component"),
    ]
    for ax, (col, title) in zip(axes, components):
        ax.plot(decomp_df["date"], decomp_df[col], linewidth=1.0)
        ax.set_title(title)
        ax.set_ylabel("Sales")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_acf_pacf_plot(series: pd.Series, out_path: Path, lags: int = 35) -> Path:
    """Save ACF and PACF plots for autocorrelation inspection."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    plot_acf(series.dropna(), lags=lags, ax=axes[0])
    axes[0].set_title("Autocorrelation (ACF)")
    plot_pacf(series.dropna(), lags=lags, ax=axes[1], method="ywm")
    axes[1].set_title("Partial Autocorrelation (PACF)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_product_and_regional_plots(
    product_df: pd.DataFrame,
    state_df: pd.DataFrame,
    store_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Save top product families, top states, and top stores bar charts."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    top_prod = product_df.head(12).sort_values("total_sales")
    axes[0].barh(top_prod["family"], top_prod["total_sales"], color="#1f77b4")
    axes[0].set_title("Top 12 Product Families by Total Sales")
    axes[0].set_xlabel("Total Sales")

    top_states = state_df.head(12).sort_values("total_sales")
    axes[1].barh(top_states["state"], top_states["total_sales"], color="#2ca02c")
    axes[1].set_title("Top 12 States by Total Sales")
    axes[1].set_xlabel("Total Sales")

    top_stores = store_df.head(12).copy()
    top_stores["label"] = "Store " + top_stores["store_nbr"].astype(str) + " (" + top_stores["city"] + ")"
    top_stores = top_stores.sort_values("total_sales")
    axes[2].barh(top_stores["label"], top_stores["total_sales"], color="#9467bd")
    axes[2].set_title("Top 12 Stores by Total Sales")
    axes[2].set_xlabel("Total Sales")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_promotion_holiday_plots(
    daily_sales: pd.DataFrame,
    holiday_impact_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Save promotion scatter/trend and holiday impact bar plots."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    open_days = daily_sales.loc[daily_sales["is_closed_day"] == 0]
    axes[0].scatter(
        open_days["total_onpromotion"],
        open_days["total_sales"],
        alpha=0.35,
        s=15,
        color="#1f77b4",
    )
    axes[0].set_title("Daily Total Promotions vs. Daily Total Sales")
    axes[0].set_xlabel("Total Items on Promotion")
    axes[0].set_ylabel("Total Sales")

    sns.barplot(
        data=holiday_impact_df,
        x="category",
        y="mean_daily_sales",
        ax=axes[1],
        color="#ff7f0e",
    )
    axes[1].set_title("Mean Daily Sales by Calendar Day Type (Open Days)")
    axes[1].set_xlabel("Day Category")
    axes[1].set_ylabel("Mean Daily Sales")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Interactive Plotly charts shared with the Streamlit dashboard
# ---------------------------------------------------------------------------


def plotly_historical_sales(daily_sales: pd.DataFrame, show_rolling: bool = True) -> go.Figure:
    """Create an interactive Plotly line chart of historical daily sales."""
    df = daily_sales.sort_values("date").copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["total_sales"],
            mode="lines",
            name="Historical Daily Sales",
            line=dict(color="#4c78a8", width=1.4),
            opacity=0.65 if show_rolling else 0.9,
        )
    )
    if show_rolling:
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["total_sales"].rolling(30, min_periods=1).mean(),
                mode="lines",
                name="30-Day Moving Average",
                line=dict(color="#e45756", width=2.4),
            )
        )
    fig.update_layout(
        title="Historical Total Daily Sales (Observed)",
        xaxis_title="Date",
        yaxis_title="Total Sales",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def plotly_monthly_seasonality(monthly_df: pd.DataFrame) -> go.Figure:
    """Create an interactive bar chart of average daily sales by month."""
    fig = px.bar(
        monthly_df,
        x="month_name",
        y="mean_daily_sales",
        text_auto=".3s",
        title="Average Daily Sales by Month (Seasonality)",
        labels={"month_name": "Month", "mean_daily_sales": "Mean Daily Sales"},
        template="plotly_white",
    )
    fig.update_traces(marker_color="#2b8cbe")
    return fig


def plotly_top_families(product_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Create an interactive horizontal bar chart of top product families."""
    subset = product_df.head(top_n).sort_values("total_sales")
    fig = px.bar(
        subset,
        x="total_sales",
        y="family",
        orientation="h",
        title=f"Top {top_n} Product Families by Total Sales",
        labels={"total_sales": "Total Sales", "family": "Product Family"},
        template="plotly_white",
    )
    fig.update_traces(marker_color="#1b9e77")
    return fig


def plotly_regional_sales(region_df: pd.DataFrame, group_col: str = "state") -> go.Figure:
    """Create an interactive bar chart of sales by state or city."""
    subset = region_df.head(15).sort_values("total_sales")
    fig = px.bar(
        subset,
        x="total_sales",
        y=group_col,
        orientation="h",
        title=f"Top {len(subset)} {group_col.title()}s by Total Sales",
        labels={"total_sales": "Total Sales", group_col: group_col.title()},
        template="plotly_white",
    )
    fig.update_traces(marker_color="#7570b3")
    return fig


def plotly_forecast_comparison(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    model_name: str,
) -> go.Figure:
    """Plot historical sales distinctly from model-generated future forecasts."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history_df["date"],
            y=history_df["total_sales"],
            mode="lines",
            name="Historical Observed Sales",
            line=dict(color="#2c3e50", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["predicted_sales"],
            mode="lines+markers",
            name=f"{model_name} Forecast (Model-Generated)",
            line=dict(color="#e67e22", width=2.5, dash="dash"),
        )
    )
    if "lower_ci" in forecast_df.columns and "upper_ci" in forecast_df.columns:
        valid_ci = forecast_df.dropna(subset=["lower_ci", "upper_ci"])
        if not valid_ci.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([valid_ci["date"], valid_ci["date"][::-1]]),
                    y=pd.concat([valid_ci["upper_ci"], valid_ci["lower_ci"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(230, 126, 34, 0.18)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    showlegend=True,
                    name="95% Confidence Interval",
                )
            )

    fig.update_layout(
        title=f"Historical Sales vs. {model_name} Forecast",
        xaxis_title="Date",
        yaxis_title="Total Daily Sales",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def plotly_model_metrics(comparison_df: pd.DataFrame) -> go.Figure:
    """Create a grouped bar chart comparing MAE and RMSE across models."""
    melted = comparison_df.melt(
        id_vars=["model"],
        value_vars=["mae", "rmse"],
        var_name="metric",
        value_name="error",
    )
    melted["metric"] = melted["metric"].str.upper()
    fig = px.bar(
        melted,
        x="model",
        y="error",
        color="metric",
        barmode="group",
        text_auto=".2s",
        title="Model Test Error Comparison (Lower is Better)",
        labels={"model": "Model", "error": "Error", "metric": "Metric"},
        template="plotly_white",
    )
    return fig


def plotly_generic_trend(
    trend_df: pd.DataFrame,
    metric_label: str,
    rolling_label: str,
    frequency_label: str,
    show_rolling: bool = True,
) -> go.Figure:
    """Create an interactive trend chart labeled with the user's metric and frequency."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trend_df["date"],
            y=trend_df["total_sales"],
            mode="lines+markers" if len(trend_df) <= 60 else "lines",
            name=f"Observed {metric_label}",
            line=dict(color="#4c78a8", width=1.8),
            opacity=0.7 if show_rolling else 0.95,
        )
    )
    if show_rolling and "rolling_avg" in trend_df.columns and len(trend_df) >= 2:
        fig.add_trace(
            go.Scatter(
                x=trend_df["date"],
                y=trend_df["rolling_avg"],
                mode="lines",
                name=rolling_label,
                line=dict(color="#e45756", width=2.4),
            )
        )
    fig.update_layout(
        title=f"{frequency_label} {metric_label} Trend (Observed)",
        xaxis_title="Date",
        yaxis_title=metric_label,
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def plotly_generic_dimension_bar(
    dim_df: pd.DataFrame,
    dim_col: str,
    metric_label: str,
    top_n: int = 15,
) -> go.Figure:
    """Create a horizontal bar chart for category or store breakdown using metric_label."""
    subset = dim_df.head(top_n).sort_values("total_value")
    title_dim = "Category" if dim_col == "category" else "Store / Location"
    fig = px.bar(
        subset,
        x="total_value",
        y=dim_col,
        orientation="h",
        title=f"Top {len(subset)} {title_dim}s by {metric_label}",
        labels={"total_value": metric_label, dim_col: title_dim},
        template="plotly_white",
    )
    fig.update_traces(marker_color="#1b9e77" if dim_col == "category" else "#7570b3")
    return fig


def plotly_generic_forecast(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    metric_label: str,
    model_name: str,
    horizon_periods: int,
    period_unit: str,
) -> go.Figure:
    """Plot observed historical series, boundary line, forecast, and native intervals."""
    hist = history_df.sort_values("date").copy()
    hist["date"] = pd.to_datetime(hist["date"])
    fc = forecast_df.sort_values("date").copy()
    fc["date"] = pd.to_datetime(fc["date"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist["date"],
            y=hist["total_sales"],
            mode="lines",
            name=f"Historical Observed {metric_label}",
            line=dict(color="#2c3e50", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc["date"],
            y=fc["predicted_value"],
            mode="lines+markers",
            name=f"{model_name} Forecast",
            line=dict(color="#e67e22", width=2.5, dash="dash"),
        )
    )

    if "lower_bound" in fc.columns and "upper_bound" in fc.columns:
        valid_ci = fc.dropna(subset=["lower_bound", "upper_bound"])
        if not valid_ci.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([valid_ci["date"], valid_ci["date"][::-1]]),
                    y=pd.concat([valid_ci["upper_bound"], valid_ci["lower_bound"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(230, 126, 34, 0.18)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    showlegend=True,
                    name="95% Prediction Interval",
                )
            )

    if not hist.empty:
        boundary_iso = hist["date"].max().strftime("%Y-%m-%d")
        fig.add_shape(
            type="line",
            x0=boundary_iso,
            x1=boundary_iso,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color="#7f8c8d", dash="dot", width=1.6),
        )
        fig.add_annotation(
            x=boundary_iso,
            y=1.04,
            yref="paper",
            text="Forecast Start",
            showarrow=False,
            font=dict(size=11, color="#555555"),
        )

    fig.update_layout(
        title=f"{metric_label}: Historical vs. {horizon_periods}-{period_unit.title()} {model_name} Forecast",
        xaxis_title="Date",
        yaxis_title=metric_label,
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def plotly_dimension_trends(
    trend_df: pd.DataFrame,
    dim_col: str,
    metric_label: str,
) -> go.Figure:
    """Plot time-series trajectories for top categories or locations."""
    title_dim = "Category" if dim_col == "category" else "Location"
    fig = px.line(
        trend_df,
        x="date",
        y="total_sales",
        color=dim_col,
        title=f"Top {title_dim} Trends Over Time ({metric_label})",
        labels={"date": "Date", "total_sales": metric_label, dim_col: title_dim},
        template="plotly_white",
    )
    fig.update_layout(hovermode="x unified")
    return fig


def plotly_validation_actual_vs_pred(
    val_preds_df: pd.DataFrame,
    model_name: str,
    metric_label: str,
) -> go.Figure:
    """Plot actual vs. predicted values across chronological validation periods."""
    subset = val_preds_df.loc[val_preds_df["model_name"] == model_name].sort_values("date")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=subset["date"],
            y=subset["actual_value"],
            mode="lines+markers",
            name=f"Actual {metric_label}",
            line=dict(color="#2c3e50", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=subset["date"],
            y=subset["predicted_value"],
            mode="lines+markers",
            name=f"{model_name} Validation Prediction",
            line=dict(color="#e67e22", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"Chronological Validation: Actual vs. Predicted ({model_name})",
        xaxis_title="Validation Date",
        yaxis_title=metric_label,
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def plotly_residual_diagnostics(
    val_preds_df: pd.DataFrame,
    model_name: str,
    metric_label: str,
) -> go.Figure:
    """Plot validation residuals over time alongside the residual distribution histogram."""
    subset = val_preds_df.loc[val_preds_df["model_name"] == model_name].sort_values("date")
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Validation Residuals Over Time ({model_name})",
            "Residual Distribution (Actual - Predicted)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=subset["date"],
            y=subset["residual"],
            mode="lines+markers",
            name="Residual",
            line=dict(color="#4c78a8", width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#7f8c8d", row=1, col=1)
    fig.add_trace(
        go.Histogram(
            x=subset["residual"],
            nbinsx=min(20, max(5, len(subset) // 2)),
            name="Error Distribution",
            marker_color="#1b9e77",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Validation Date", row=1, col=1)
    fig.update_yaxes(title_text=f"Residual ({metric_label})", row=1, col=1)
    fig.update_xaxes(title_text=f"Residual ({metric_label})", row=1, col=2)
    fig.update_yaxes(title_text="Frequency", row=1, col=2)
    fig.update_layout(showlegend=False, template="plotly_white", height=380)
    return fig
