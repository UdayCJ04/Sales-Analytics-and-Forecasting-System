"""End-to-end adaptive forecasting engine for generic user-uploaded datasets."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import numpy as np
import pandas as pd

from src.data.generic_ingestion import PreparedDataset
from src.forecasting.model_selection import (
    ModelEligibility,
    build_candidate_forecaster,
    determine_eligible_models,
)
from src.forecasting.validation import (
    FREQUENCY_CONFIG,
    SuitabilityReport,
    assess_forecast_suitability,
    build_chronological_cv_splits,
    compute_forecast_metrics,
)

logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    """Complete output from Milestone 2 forecasting, validation, and model selection."""

    context_id: str
    filename: str
    metric_label: str
    frequency: str
    frequency_label: str
    period_unit: str
    horizon_periods: int
    primary_metric: str
    suitability: SuitabilityReport
    eligibility: list[ModelEligibility]
    validation_methodology: str
    comparison_df: pd.DataFrame
    best_model_name: str | None
    forecast_df: pd.DataFrame
    all_forecasts_df: pd.DataFrame
    report_text: str


def generate_future_dates(
    last_date: pd.Timestamp,
    horizon_periods: int,
    freq: str,
    historical_dates: pd.Series | None = None,
) -> pd.DatetimeIndex:
    """Generate future timestamps matching the dataset's detected frequency."""
    if horizon_periods <= 0:
        raise ValueError("horizon_periods must be positive.")

    anchor_dt = pd.Timestamp(last_date)
    if freq == "D":
        return pd.date_range(anchor_dt + pd.DateOffset(days=1), periods=horizon_periods, freq="D")
    if freq == "W":
        return pd.date_range(anchor_dt + pd.DateOffset(days=7), periods=horizon_periods, freq="7D")
    if freq == "M":
        # Preserve month-end convention if historical dates consistently land on month-end
        if historical_dates is not None and not historical_dates.empty:
            hist_ts = pd.to_datetime(historical_dates)
            if bool(hist_ts.dt.is_month_end.all()):
                return pd.date_range(anchor_dt + pd.offsets.MonthEnd(1), periods=horizon_periods, freq="ME")
            if bool(hist_ts.dt.is_month_start.all()):
                return pd.date_range(anchor_dt + pd.offsets.MonthBegin(1), periods=horizon_periods, freq="MS")
        return pd.DatetimeIndex([anchor_dt + pd.DateOffset(months=step) for step in range(1, horizon_periods + 1)])

    raise ValueError(f"Cannot generate future timestamps for unsupported frequency '{freq}'.")


def _fit_and_predict_model(
    model_name: str,
    suitability: SuitabilityReport,
    train_df: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a candidate model on train_df and forecast over future_dates."""
    steps = len(future_dates)
    model = build_candidate_forecaster(model_name, suitability)

    if model_name in ("Naive", "Seasonal Naive"):
        model.fit(train_df["total_sales"])
        preds = model.predict(steps)
        nan_arr = np.full(steps, np.nan, dtype=float)
        return preds, nan_arr, nan_arr

    if model_name in ("ARIMA", "SARIMA"):
        model.fit(train_df)
        return model.predict(steps)

    if model_name == "XGBoost":
        model.fit(train_df)
        preds = model.predict(future_dates)
        nan_arr = np.full(steps, np.nan, dtype=float)
        return preds, nan_arr, nan_arr

    raise ValueError(f"Unsupported model: {model_name}")


def _build_standardized_forecast_frame(
    future_dates: pd.DatetimeIndex,
    preds: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """Create the standardized output schema for forecasts."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(future_dates),
            "predicted_value": np.asarray(preds, dtype=float),
            "lower_bound": np.asarray(lower, dtype=float),
            "upper_bound": np.asarray(upper, dtype=float),
            "model_name": model_name,
        }
    )


def _format_summary_report(result: ForecastResult) -> str:
    """Create a plain-text / Markdown forecast summary report for download."""
    lines = [
        "# Adaptive Sales Forecast Report",
        "",
        f"- **Dataset:** {result.filename}",
        f"- **Context ID:** {result.context_id}",
        f"- **Metric Label:** {result.metric_label}",
        f"- **Detected Frequency:** {result.frequency_label} (`{result.frequency}`)",
        f"- **Forecast Horizon:** {result.horizon_periods} {result.period_unit}",
        f"- **Validation Methodology:** {result.validation_methodology}",
        f"- **Primary Selection Metric:** {result.primary_metric.upper()}",
        f"- **Selected Best Model:** {result.best_model_name or 'None'}",
        "",
        "## Model Comparison",
        "",
    ]
    if not result.comparison_df.empty:
        lines.append(result.comparison_df.to_string(index=False))
    else:
        lines.append("No eligible models were evaluated.")

    lines.extend(["", "## Suitability & Limitations", ""])
    for msg in result.suitability.blocking_reasons + result.suitability.warnings:
        lines.append(f"- {msg}")
    lines.extend(
        [
            "- Forecasts are statistical estimates derived strictly from historical patterns and do not guarantee future sales.",
            "- Prediction intervals (`lower_bound`, `upper_bound`) are populated only for models that natively compute them (ARIMA/SARIMA).",
        ]
    )
    return "\n".join(lines)


def run_generic_forecasting(
    prepared: PreparedDataset,
    horizon_periods: int | None = None,
    primary_metric: str = "rmse",
) -> ForecastResult:
    """Assess suitability, validate eligible models chronologically, and forecast future periods."""
    metric_key = primary_metric.lower()
    if metric_key not in ("rmse", "mae", "wape"):
        raise ValueError(f"primary_metric must be one of 'rmse', 'mae', 'wape'; got '{primary_metric}'.")

    suitability = assess_forecast_suitability(prepared)
    freq = suitability.detected_frequency
    default_h = FREQUENCY_CONFIG[freq]["default_horizon"] if freq in FREQUENCY_CONFIG else 12
    horizon = int(horizon_periods) if horizon_periods is not None else int(default_h)
    if horizon <= 0:
        raise ValueError("horizon_periods must be a positive integer.")

    series_df = prepared.series_df.sort_values("date").reset_index(drop=True).copy()
    series_df["date"] = pd.to_datetime(series_df["date"])

    if not suitability.is_suitable:
        eligibility = determine_eligible_models(suitability, min_train_obs=0)
        empty_comp = pd.DataFrame(
            [
                {
                    "model_name": e.model_name,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "mape": np.nan,
                    "wape": np.nan,
                    "validation_status": "Excluded",
                    "folds_evaluated": 0,
                    "notes": e.reason,
                }
                for e in eligibility
            ]
        )
        res = ForecastResult(
            context_id=prepared.context_id,
            filename=prepared.filename,
            metric_label=prepared.mapping.metric_label,
            frequency=freq,
            frequency_label=suitability.frequency_label,
            period_unit=suitability.period_unit,
            horizon_periods=horizon,
            primary_metric=metric_key,
            suitability=suitability,
            eligibility=eligibility,
            validation_methodology="Not run (dataset failed suitability checks)",
            comparison_df=empty_comp,
            best_model_name=None,
            forecast_df=pd.DataFrame(columns=["date", "predicted_value", "lower_bound", "upper_bound", "model_name"]),
            all_forecasts_df=pd.DataFrame(columns=["date", "predicted_value", "lower_bound", "upper_bound", "model_name"]),
            report_text="",
        )
        res.report_text = _format_summary_report(res)
        return res

    splits, val_desc = build_chronological_cv_splits(len(series_df), horizon=horizon)
    min_train_obs = splits[0][0]
    eligibility = determine_eligible_models(suitability, min_train_obs=min_train_obs)

    comparison_rows: list[dict[str, Any]] = []
    successful_models: list[str] = []

    for item in eligibility:
        if not item.eligible:
            comparison_rows.append(
                {
                    "model_name": item.model_name,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "mape": np.nan,
                    "wape": np.nan,
                    "validation_status": "Excluded",
                    "folds_evaluated": 0,
                    "notes": item.reason,
                }
            )
            continue

        fold_actuals: list[np.ndarray] = []
        fold_preds: list[np.ndarray] = []
        failure_msg: str | None = None
        folds_done = 0

        for train_end, val_end in splits:
            train_fold = series_df.iloc[:train_end].copy()
            val_fold = series_df.iloc[train_end:val_end].copy()
            val_dates = pd.DatetimeIndex(val_fold["date"])

            try:
                preds, _, _ = _fit_and_predict_model(
                    item.model_name, suitability, train_fold, val_dates
                )
                if len(preds) != len(val_fold) or not np.all(np.isfinite(preds)):
                    raise ValueError("Model produced invalid or mismatched prediction length.")
                fold_actuals.append(val_fold["total_sales"].to_numpy(dtype=float))
                fold_preds.append(preds)
                folds_done += 1
            except Exception as exc:
                failure_msg = str(exc)
                logger.warning("Model %s failed on chronological fold: %s", item.model_name, exc)
                break

        if failure_msg is not None or folds_done == 0:
            comparison_rows.append(
                {
                    "model_name": item.model_name,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "mape": np.nan,
                    "wape": np.nan,
                    "validation_status": "Failed",
                    "folds_evaluated": folds_done,
                    "notes": f"Training/validation failed: {failure_msg}",
                }
            )
            continue

        all_y_true = np.concatenate(fold_actuals)
        all_y_pred = np.concatenate(fold_preds)
        m = compute_forecast_metrics(all_y_true, all_y_pred)
        successful_models.append(item.model_name)
        comparison_rows.append(
            {
                "model_name": item.model_name,
                "mae": m["mae"],
                "rmse": m["rmse"],
                "mape": m["mape"] if m["mape"] is not None else np.nan,
                "wape": m["wape"] if m["wape"] is not None else np.nan,
                "validation_status": "Evaluated",
                "folds_evaluated": folds_done,
                "notes": m["mape_note"] if m["mape"] is None else item.reason,
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)

    # Rank evaluated models by primary metric (fallback to RMSE if primary is NaN, e.g. WAPE on all-zero series)
    evaluated = comparison_df.loc[comparison_df["validation_status"] == "Evaluated"].copy()
    rank_col = metric_key
    if evaluated.empty or evaluated[rank_col].isna().all():
        rank_col = "rmse"

    best_model_name: str | None = None
    future_dates = generate_future_dates(
        last_date=series_df["date"].max(),
        horizon_periods=horizon,
        freq=freq,
        historical_dates=series_df["date"],
    )

    all_forecast_frames: list[pd.DataFrame] = []
    if not evaluated.empty:
        evaluated_sorted = evaluated.sort_values([rank_col, "rmse", "mae"], na_position="last")
        # Fit all evaluated models on full history, picking the highest-ranked model that succeeds
        for cand_name in evaluated_sorted["model_name"].tolist():
            try:
                preds, lower, upper = _fit_and_predict_model(
                    cand_name, suitability, series_df, future_dates
                )
                fc_frame = _build_standardized_forecast_frame(
                    future_dates, preds, lower, upper, cand_name
                )
                all_forecast_frames.append(fc_frame)
                if best_model_name is None:
                    best_model_name = cand_name
            except Exception as exc:
                logger.warning("Full-history refit failed for %s: %s", cand_name, exc)
                comparison_df.loc[
                    comparison_df["model_name"] == cand_name, "validation_status"
                ] = "Refit Failed"
                comparison_df.loc[
                    comparison_df["model_name"] == cand_name, "notes"
                ] = f"Full-history fit failed: {exc}"

    all_forecasts_df = (
        pd.concat(all_forecast_frames, ignore_index=True)
        if all_forecast_frames
        else pd.DataFrame(columns=["date", "predicted_value", "lower_bound", "upper_bound", "model_name"])
    )
    best_forecast_df = (
        all_forecasts_df.loc[all_forecasts_df["model_name"] == best_model_name]
        .reset_index(drop=True)
        if best_model_name is not None
        else pd.DataFrame(columns=["date", "predicted_value", "lower_bound", "upper_bound", "model_name"])
    )

    # Order comparison table: Evaluated models sorted by metric first, then Excluded/Failed
    eval_part = comparison_df.loc[comparison_df["validation_status"] == "Evaluated"].sort_values(
        [rank_col, "rmse"], na_position="last"
    )
    other_part = comparison_df.loc[comparison_df["validation_status"] != "Evaluated"]
    comparison_df = pd.concat([eval_part, other_part], ignore_index=True)

    result = ForecastResult(
        context_id=prepared.context_id,
        filename=prepared.filename,
        metric_label=prepared.mapping.metric_label,
        frequency=freq,
        frequency_label=suitability.frequency_label,
        period_unit=suitability.period_unit,
        horizon_periods=horizon,
        primary_metric=metric_key,
        suitability=suitability,
        eligibility=eligibility,
        validation_methodology=val_desc,
        comparison_df=comparison_df,
        best_model_name=best_model_name,
        forecast_df=best_forecast_df,
        all_forecasts_df=all_forecasts_df,
        report_text="",
    )
    result.report_text = _format_summary_report(result)
    return result
