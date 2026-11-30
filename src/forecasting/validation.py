"""Dataset suitability assessment, chronological splits, and forecast metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.data.generic_ingestion import FrequencyCode, PreparedDataset, ValidationState
from src.evaluation.metrics import compute_regression_metrics

SUPPORTED_FREQUENCIES = ("D", "W", "M")

FREQUENCY_CONFIG: dict[str, dict[str, Any]] = {
    "D": {
        "label": "Daily",
        "period_unit": "days",
        "seasonal_period": 7,
        "default_horizon": 30,
        "horizon_options": [7, 14, 30, 60, 90],
    },
    "W": {
        "label": "Weekly",
        "period_unit": "weeks",
        "seasonal_period": 52,
        "default_horizon": 12,
        "horizon_options": [4, 8, 12, 26, 52],
    },
    "M": {
        "label": "Monthly",
        "period_unit": "months",
        "seasonal_period": 12,
        "default_horizon": 6,
        "horizon_options": [3, 6, 12, 18, 24],
    },
}

MIN_FORECAST_OBSERVATIONS = 8


@dataclass
class SuitabilityReport:
    """Comprehensive diagnostic report determining whether a prepared series can be forecast."""

    is_suitable: bool
    suitability_state: ValidationState
    observation_count: int
    valid_observation_count: int
    detected_frequency: FrequencyCode | str
    frequency_label: str
    period_unit: str
    seasonal_period: int | None
    is_subdaily: bool = False
    has_duplicate_timestamps: bool = False
    remaining_missing_periods: int = 0
    missing_period_ratio: float = 0.0
    imputed_period_count: int = 0
    irregular_interval_count: int = 0
    is_constant: bool = False
    has_negative_values: bool = False
    has_zero_values: bool = False
    seasonal_cycles_available: float = 0.0
    blocking_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _count_series_gaps(dates: pd.Series, freq: str) -> tuple[int, int, bool]:
    """Check actual spacing in prepared series_df without modifying it."""
    ordered = pd.Series(pd.to_datetime(dates)).sort_values().reset_index(drop=True)
    if len(ordered) < 2:
        return 0, 0, False

    deltas = ordered.diff().dropna()
    is_subdaily = bool((deltas.dt.total_seconds() < 86400).any() and deltas.dt.total_seconds().median() < 86400)
    if is_subdaily:
        return 0, 0, True

    min_d, max_d = ordered.iloc[0], ordered.iloc[-1]
    if freq == "D":
        expected = pd.date_range(min_d, max_d, freq="D")
        missing = len(expected.difference(pd.DatetimeIndex(ordered)))
        irregular = int((deltas.dt.days != 1).sum())
        return missing, irregular, False
    if freq == "W":
        anchor = min_d.day_name()[:3].upper()
        expected = pd.date_range(min_d, max_d, freq=f"W-{anchor}")
        obs_w = pd.DatetimeIndex(ordered).to_period("W").unique()
        exp_w = expected.to_period("W").unique()
        missing = len(exp_w.difference(obs_w))
        irregular = int(((deltas.dt.days < 6) | (deltas.dt.days > 8)).sum())
        return missing, irregular, False
    if freq == "M":
        obs_m = pd.DatetimeIndex(ordered).to_period("M").unique()
        exp_m = pd.period_range(min_d.to_period("M"), max_d.to_period("M"), freq="M")
        missing = len(exp_m.difference(obs_m))
        irregular = int(((deltas.dt.days < 28) | (deltas.dt.days > 31)).sum())
        return missing, irregular, False
    return 0, int(len(deltas)), False


def assess_forecast_suitability(prepared: PreparedDataset) -> SuitabilityReport:
    """Assess whether a standardized PreparedDataset is suitable for reliable forecasting."""
    series_df = prepared.series_df.sort_values("date").reset_index(drop=True)
    val_report = prepared.validation_report
    n_obs = int(len(series_df))

    if series_df.empty:
        return SuitabilityReport(
            is_suitable=False,
            suitability_state="Invalid",
            observation_count=0,
            valid_observation_count=0,
            detected_frequency="Unknown",
            frequency_label="Unknown",
            period_unit="periods",
            seasonal_period=None,
            blocking_reasons=["Prepared time series is empty."],
        )

    vals = series_df["total_sales"].astype(float)
    valid_count = int(vals.notna().sum())
    has_dups = bool(series_df["date"].duplicated().any())
    imputed_count = int(series_df["is_imputed_period"].sum()) if "is_imputed_period" in series_df.columns else 0

    freq = val_report.detected_frequency
    missing_gaps, irregular_gaps, is_subdaily = _count_series_gaps(series_df["date"], freq)

    if is_subdaily:
        freq_label = "Sub-daily"
        cfg = None
    elif freq in FREQUENCY_CONFIG:
        cfg = FREQUENCY_CONFIG[freq]
        freq_label = cfg["label"]
    else:
        cfg = None
        freq_label = "Irregular" if freq == "Irregular" else "Unknown"

    seasonal_period = cfg["seasonal_period"] if cfg else None
    period_unit = cfg["period_unit"] if cfg else "periods"
    expected_total = n_obs + missing_gaps
    missing_ratio = float(missing_gaps / expected_total) if expected_total > 0 else 0.0

    std_val = float(vals.std()) if valid_count > 1 else 0.0
    mean_abs = float(vals.abs().mean()) if valid_count > 0 else 0.0
    is_constant = bool(vals.nunique(dropna=True) <= 1 or (mean_abs > 0 and std_val / mean_abs < 1e-9) or std_val == 0.0)
    has_neg = bool((vals < 0).any())
    has_zero = bool((vals == 0).any())
    seasonal_cycles = round(valid_count / seasonal_period, 2) if seasonal_period else 0.0

    blocking: list[str] = []
    warnings: list[str] = []

    if not val_report.is_valid_structure:
        blocking.extend(val_report.blocking_errors)

    if is_subdaily:
        blocking.append(
            "Sub-daily timestamps detected (intervals < 1 day). Sub-daily forecasting is not supported in this version; aggregate to daily or weekly totals first."
        )
    elif freq not in SUPPORTED_FREQUENCIES:
        blocking.append(
            f"Detected time frequency '{freq_label}' is not sufficiently regular. Only Daily, Weekly, and Monthly series are supported."
        )

    if has_dups:
        blocking.append("Prepared series still contains duplicate timestamps.")

    if valid_count < MIN_FORECAST_OBSERVATIONS:
        blocking.append(
            f"Only {valid_count} unique time periods were detected. More historical observations (at least {MIN_FORECAST_OBSERVATIONS} periods) are required for forecasting."
        )

    if is_constant:
        blocking.append(
            "Selected target has constant or near-constant values (zero variance) and cannot be forecasted."
        )

    if val_report.is_binary_target:
        warnings.append(
            f"The selected target '{prepared.mapping.sales_col}' appears to be binary (2 unique values). Consider choosing a continuous numeric target."
        )
    elif val_report.is_low_cardinality_target:
        warnings.append(
            f"The selected target '{prepared.mapping.sales_col}' has low cardinality ({val_report.target_unique_count} unique values) and may be unsuitable for forecasting."
        )

    if missing_ratio > 0.20:
        blocking.append(
            f"{missing_gaps} missing {freq_label.lower()} periods ({missing_ratio * 100:.1f}% of span) remain unfilled. "
            "Select a missing-period handling option in Step 3 or upload a denser series before forecasting."
        )
    elif missing_gaps > 0:
        warnings.append(
            f"{missing_gaps} missing {freq_label.lower()} periods ({missing_ratio * 100:.1f}%) were left as gaps per your preparation choice; lag-based models assume consecutive observed periods."
        )

    if irregular_gaps > 0 and not blocking:
        warnings.append(
            f"{irregular_gaps} irregular time steps remain in the series; interval regularity may affect seasonal alignment."
        )

    if imputed_count > 0:
        warnings.append(
            f"{imputed_count} periods in this series were imputed during preparation ({prepared.options.missing_period_strategy})."
        )

    if has_zero:
        warnings.append(
            "Series contains zero values; MAPE is undefined when actuals are zero and WAPE is used for scale-independent comparison."
        )

    if seasonal_period and valid_count < 2 * seasonal_period and not is_constant:
        warnings.append(
            f"Fewer than 2 full seasonal cycles ({valid_count} < {2 * seasonal_period} {period_unit}); seasonal models require longer history."
        )

    is_suitable = len(blocking) == 0
    suit_state: ValidationState = "Invalid" if not is_suitable else ("Warning" if warnings else "Valid")

    return SuitabilityReport(
        is_suitable=is_suitable,
        suitability_state=suit_state,
        observation_count=n_obs,
        valid_observation_count=valid_count,
        detected_frequency="Sub-daily" if is_subdaily else freq,
        frequency_label=freq_label,
        period_unit=period_unit,
        seasonal_period=seasonal_period,
        is_subdaily=is_subdaily,
        has_duplicate_timestamps=has_dups,
        remaining_missing_periods=missing_gaps,
        missing_period_ratio=round(missing_ratio, 4),
        imputed_period_count=imputed_count,
        irregular_interval_count=irregular_gaps,
        is_constant=is_constant,
        has_negative_values=has_neg,
        has_zero_values=has_zero,
        seasonal_cycles_available=seasonal_cycles,
        blocking_reasons=blocking,
        warnings=warnings,
    )


def build_chronological_cv_splits(
    n_obs: int,
    horizon: int,
    max_folds: int = 3,
    min_train_size: int = 6,
) -> tuple[list[tuple[int, int]], str]:
    """Generate expanding-window rolling-origin folds, falling back to single holdout on short series.

    Returns a list of ``(train_end_idx, val_end_idx)`` slices (0-based, half-open) and
    a human-readable description of the validation strategy.
    """
    if n_obs < MIN_FORECAST_OBSERVATIONS:
        raise ValueError(f"At least {MIN_FORECAST_OBSERVATIONS} observations required, got {n_obs}.")

    # Try expanding-window rolling-origin CV when enough history exists (>= 20 periods)
    if n_obs >= 20:
        fold_size = max(3, min(horizon, max(3, n_obs // 5)))
        possible_folds = (n_obs - min_train_size) // fold_size
        n_folds = min(max_folds, possible_folds)
        while n_folds >= 2 and (n_obs - n_folds * fold_size) < max(min_train_size, n_obs // 2):
            n_folds -= 1

        if n_folds >= 2:
            splits: list[tuple[int, int]] = []
            start_val = n_obs - n_folds * fold_size
            for fold_idx in range(n_folds):
                train_end = start_val + fold_idx * fold_size
                val_end = train_end + fold_size
                splits.append((train_end, val_end))
            desc = f"Expanding-window chronological CV ({len(splits)} folds × {fold_size} periods)"
            return splits, desc

    # Short-series fallback: single chronological holdout
    holdout = max(2, min(horizon, max(2, n_obs // 4), n_obs - min_train_size))
    train_end = n_obs - holdout
    return [(train_end, n_obs)], f"Chronological holdout (last {holdout} of {n_obs} periods)"


def compute_forecast_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Compute MAE, RMSE, zero-safe WAPE, and honest MAPE without fabricating undefined values."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    base = compute_regression_metrics(actual, pred)

    sum_abs_actual = float(np.sum(np.abs(actual)))
    if sum_abs_actual > 1e-9:
        wape: float | None = round(float(np.sum(np.abs(actual - pred)) / sum_abs_actual * 100.0), 2)
    else:
        wape = None

    # MAPE is mathematically undefined or misleading when any actual is zero or near-zero
    has_near_zero = bool(np.any(np.abs(actual) <= 1e-6))
    if has_near_zero:
        mape: float | None = None
        mape_note = "Undefined (actuals contain zero or near-zero values)"
    else:
        mape = round(float(np.mean(np.abs((actual - pred) / actual)) * 100.0), 2)
        mape_note = "OK"

    return {
        "mae": base["mae"],
        "rmse": base["rmse"],
        "wape": wape,
        "mape": mape,
        "mape_note": mape_note,
        "n_obs": int(len(actual)),
    }


@dataclass
class ReliabilityAssessment:
    """Transparent assessment of how much confidence to place in validation rankings."""

    tier: Literal["Strong validation evidence", "Limited validation evidence", "Insufficient historical information"]
    factors: list[str] = field(default_factory=list)
    summary: str = ""


def assess_forecast_reliability(
    suitability: SuitabilityReport,
    comparison_df: pd.DataFrame,
    best_model_name: str | None,
    horizon_periods: int,
) -> ReliabilityAssessment:
    """Assess forecast reliability from history length, folds, gaps, horizon ratio, and WAPE."""
    if not suitability.is_suitable or best_model_name is None or comparison_df.empty:
        return ReliabilityAssessment(
            tier="Insufficient historical information",
            factors=list(suitability.blocking_reasons) or ["No eligible forecasting model could be validated."],
            summary="Insufficient historical or valid time-series evidence to support a reliable forecast.",
        )

    best_rows = comparison_df.loc[comparison_df["model_name"] == best_model_name]
    if best_rows.empty:
        return ReliabilityAssessment(
            tier="Insufficient historical information",
            factors=["Selected model metrics are unavailable."],
            summary="Insufficient validation evidence.",
        )

    row = best_rows.iloc[0]
    folds = int(row.get("folds_evaluated", 0) or 0)
    wape = row.get("wape")
    n_obs = suitability.valid_observation_count
    horizon_ratio = horizon_periods / max(1, n_obs)

    factors: list[str] = [
        f"Historical length: {n_obs:,} {suitability.period_unit} ({suitability.seasonal_cycles_available:.1f} seasonal cycles).",
        f"Validation folds evaluated: {folds}.",
        f"Forecast horizon vs. history ratio: {horizon_periods}/{n_obs} ({horizon_ratio:.0%}).",
    ]
    if suitability.remaining_missing_periods > 0 or suitability.imputed_period_count > 0:
        factors.append(
            f"Data completeness: {suitability.remaining_missing_periods} unfilled gaps, "
            f"{suitability.imputed_period_count} imputed periods."
        )
    if pd.notna(wape):
        factors.append(f"Best validation WAPE: {float(wape):.2f}%.")

    reasons_limited: list[str] = []
    if n_obs < 15 or folds == 0:
        return ReliabilityAssessment(
            tier="Insufficient historical information",
            factors=factors + ["Fewer than 15 periods or 0 completed validation folds."],
            summary=(
                "Insufficient historical information for reliable model ranking; treat predictions as exploratory only."
            ),
        )

    if folds < 2:
        reasons_limited.append("only 1 chronological holdout fold was available")
    if horizon_ratio > 0.5:
        reasons_limited.append(f"forecast horizon ({horizon_periods}) exceeds 50% of history ({n_obs})")
    if suitability.seasonal_period and suitability.seasonal_cycles_available < 2.0:
        reasons_limited.append("fewer than 2 full seasonal cycles observed")
    if suitability.missing_period_ratio > 0.05 or (suitability.imputed_period_count / max(1, n_obs)) > 0.10:
        reasons_limited.append("notable missing or imputed observations exist")
    if pd.notna(wape) and float(wape) > 25.0:
        reasons_limited.append(f"validation WAPE is elevated ({float(wape):.1f}%)")

    if reasons_limited:
        return ReliabilityAssessment(
            tier="Limited validation evidence",
            factors=factors + [f"Limiting factors: {'; '.join(reasons_limited)}."],
            summary=(
                "Limited validation evidence (" + "; ".join(reasons_limited) + "). "
                "Monitor errors closely as new observations arrive."
            ),
        )

    return ReliabilityAssessment(
        tier="Strong validation evidence",
        factors=factors,
        summary=(
            "Strong chronological validation evidence across multiple expanding folds and low relative error; "
            "still not a guarantee of future performance."
        ),
    )
