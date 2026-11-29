"""Generic user-uploaded CSV ingestion, validation, standardization, and isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
from typing import Literal
import uuid

import numpy as np
import pandas as pd

FrequencyCode = Literal["D", "W", "M", "Irregular", "Unknown"]
InvalidRowStrategy = Literal["drop_invalid", "fail"]
NegativeStrategy = Literal["keep", "drop", "clip_zero"]
DuplicateStrategy = Literal["sum", "mean", "keep_first"]
MissingPeriodStrategy = Literal["leave_gaps", "fill_zero", "forward_fill", "linear_interpolate"]

MIN_RECOMMENDED_OBSERVATIONS = 10


@dataclass(frozen=True)
class DatasetMapping:
    """Maps user CSV column names onto the standardized internal schema."""

    date_col: str
    sales_col: str
    category_col: str | None = None
    store_col: str | None = None
    metric_label: str = "Sales"


@dataclass(frozen=True)
class PreparationOptions:
    """User-selected strategies for handling detected data-quality issues."""

    invalid_row_strategy: InvalidRowStrategy = "drop_invalid"
    negative_strategy: NegativeStrategy = "keep"
    duplicate_strategy: DuplicateStrategy = "sum"
    missing_period_strategy: MissingPeriodStrategy = "leave_gaps"


@dataclass
class ValidationReport:
    """Non-destructive diagnostic report for a user-uploaded CSV."""

    raw_rows: int
    raw_columns: int
    blocking_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_date_count: int = 0
    invalid_date_count: int = 0
    invalid_date_examples: list[str] = field(default_factory=list)
    missing_sales_count: int = 0
    non_numeric_sales_count: int = 0
    non_numeric_sales_examples: list[str] = field(default_factory=list)
    negative_sales_count: int = 0
    exact_duplicate_rows: int = 0
    duplicate_dates_count: int = 0
    duplicate_key_rows: int = 0
    valid_row_count: int = 0
    unique_dates_count: int = 0
    date_min: str | None = None
    date_max: str | None = None
    detected_frequency: FrequencyCode = "Unknown"
    median_interval_days: float | None = None
    min_interval_days: float | None = None
    max_interval_days: float | None = None
    irregular_interval_count: int = 0
    missing_periods_count: int = 0
    missing_periods_preview: list[str] = field(default_factory=list)
    insufficient_observations: bool = False

    @property
    def is_valid_structure(self) -> bool:
        """Return True if mapping and columns are valid enough for processing."""
        return len(self.blocking_errors) == 0


@dataclass
class PreparedDataset:
    """Isolated, standardized internal representation for a user-uploaded CSV."""

    context_id: str
    file_hash: str
    filename: str
    mapping: DatasetMapping
    options: PreparationOptions
    validation_report: ValidationReport
    detail_df: pd.DataFrame
    series_df: pd.DataFrame
    processing_log: list[str] = field(default_factory=list)


def compute_file_hash(file_bytes: bytes) -> str:
    """Return a short SHA-256 fingerprint for uploaded file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def create_dataset_context_id(file_hash: str) -> str:
    """Generate a unique per-upload context identifier for session isolation."""
    return f"upload_{file_hash}_{uuid.uuid4().hex[:8]}"


def read_uploaded_csv(file_bytes: bytes, filename: str = "uploaded.csv") -> tuple[pd.DataFrame, str]:
    """Parse CSV bytes safely with encoding fallback and clear error messages."""
    if not file_bytes or len(file_bytes.strip()) == 0:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            if df.empty or len(df.columns) == 0:
                raise ValueError(f"Uploaded file '{filename}' contains no data rows.")
            # Strip outer whitespace from column headers to avoid invisible mismatch errors
            df.columns = [str(c).strip() for c in df.columns]
            return df, encoding
        except UnicodeDecodeError as exc:
            last_exc = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"Uploaded file '{filename}' has no readable CSV columns.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse '{filename}' as a valid CSV: {exc}") from exc

    raise ValueError(f"Unable to decode '{filename}' with UTF-8 or Latin-1 encoding: {last_exc}")


def suggest_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """Heuristically suggest default column selections without locking the user in."""
    lower_map = {col.lower(): col for col in columns}

    def _pick(candidates: tuple[str, ...]) -> str | None:
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for col in columns:
            cl = col.lower()
            if any(cand in cl for cand in candidates):
                return col
        return None

    date_guess = _pick(("date", "datetime", "timestamp", "order_date", "ds", "period", "month", "day"))
    sales_guess = _pick(("sales", "revenue", "amount", "total", "units", "quantity", "qty", "value", "y"))
    cat_guess = _pick(("family", "category", "product", "item", "sku", "department", "segment"))
    store_guess = _pick(("store", "store_nbr", "location", "branch", "region", "shop", "outlet"))

    if date_guess is None and columns:
        date_guess = columns[0]
    if sales_guess is None and len(columns) > 1:
        sales_guess = next((c for c in columns if c != date_guess), columns[0])
    if cat_guess in {date_guess, sales_guess}:
        cat_guess = None
    if store_guess in {date_guess, sales_guess, cat_guess}:
        store_guess = None

    return {
        "date_col": date_guess,
        "sales_col": sales_guess,
        "category_col": cat_guess,
        "store_col": store_guess,
    }


def _parse_numeric_series(series: pd.Series) -> tuple[pd.Series, int, int, list[str]]:
    """Parse target values to float while separating true missing vs. non-numeric values."""
    is_missing = series.isna()
    if pd.api.types.is_bool_dtype(series):
        return pd.Series(np.nan, index=series.index, dtype="float64"), int(is_missing.sum()), int((~is_missing).sum()), ["boolean"]

    if pd.api.types.is_numeric_dtype(series):
        parsed = series.astype("float64")
        return parsed, int(is_missing.sum()), 0, []

    cleaned_str = series.astype(str).str.strip()
    # Treat blank/whitespace strings as missing rather than non-numeric text
    blank_mask = (~is_missing) & (cleaned_str == "")
    missing_mask = is_missing | blank_mask

    normalized = cleaned_str.str.replace(",", "", regex=False)
    parsed = pd.to_numeric(normalized.where(~missing_mask), errors="coerce").astype("float64")
    bad_mask = (~missing_mask) & parsed.isna()
    bad_examples = cleaned_str.loc[bad_mask].unique()[:5].tolist()
    return parsed, int(missing_mask.sum()), int(bad_mask.sum()), bad_examples


def _detect_frequency_and_gaps(unique_dates: pd.Series) -> tuple[FrequencyCode, float | None, float | None, float | None, int, list[str], int]:
    """Infer likely time-series frequency and detect irregular intervals & missing periods."""
    sorted_dates = pd.Series(unique_dates.dropna().unique()).sort_values().reset_index(drop=True)
    if len(sorted_dates) < 2:
        return "Unknown", None, None, None, 0, [], 0

    diffs = sorted_dates.diff().dropna().dt.days
    median_gap = float(diffs.median())
    min_gap = float(diffs.min())
    max_gap = float(diffs.max())

    min_d = sorted_dates.iloc[0]
    max_d = sorted_dates.iloc[-1]

    if median_gap == 1:
        freq: FrequencyCode = "D"
        expected = pd.date_range(min_d, max_d, freq="D")
        irregular_cnt = int((diffs != 1).sum())
        missing_dates = expected.difference(pd.DatetimeIndex(sorted_dates))
        missing_preview = [str(d.date()) for d in missing_dates[:10]]
        missing_count = int(len(missing_dates))
    elif 6 <= median_gap <= 8:
        freq = "W"
        irregular_cnt = int(((diffs < 6) | (diffs > 8)).sum())
        # Anchor expected weekly periods to the start date's weekday
        anchor = min_d.day_name()[:3].upper()
        expected = pd.date_range(min_d, max_d, freq=f"W-{anchor}")
        observed_weeks = pd.DatetimeIndex(sorted_dates).to_period("W").unique()
        expected_weeks = expected.to_period("W").unique()
        missing_weeks = expected_weeks.difference(observed_weeks)
        missing_preview = [str(p.start_time.date()) for p in missing_weeks[:10]]
        missing_count = int(len(missing_weeks))
    elif 28 <= median_gap <= 31:
        freq = "M"
        irregular_cnt = int(((diffs < 28) | (diffs > 31)).sum())
        observed_months = pd.DatetimeIndex(sorted_dates).to_period("M").unique()
        expected_months = pd.period_range(min_d.to_period("M"), max_d.to_period("M"), freq="M")
        missing_months = expected_months.difference(observed_months)
        missing_preview = [str(p) for p in missing_months[:10]]
        missing_count = int(len(missing_months))
    else:
        freq = "Irregular"
        irregular_cnt = int((diffs != median_gap).sum())
        missing_preview = []
        missing_count = 0

    return freq, round(median_gap, 2), round(min_gap, 2), round(max_gap, 2), irregular_cnt, missing_preview, missing_count


def inspect_uploaded_dataset(raw_df: pd.DataFrame, mapping: DatasetMapping) -> ValidationReport:
    """Validate mapped columns, types, duplicates, and time-series continuity without mutating data."""
    report = ValidationReport(raw_rows=int(len(raw_df)), raw_columns=int(len(raw_df.columns)))

    if not mapping.metric_label or not mapping.metric_label.strip():
        report.blocking_errors.append("Metric label cannot be empty.")

    selected = [
        ("Date column", mapping.date_col),
        ("Sales/Target column", mapping.sales_col),
    ]
    if mapping.category_col:
        selected.append(("Category column", mapping.category_col))
    if mapping.store_col:
        selected.append(("Store column", mapping.store_col))

    for label, col in selected:
        if col not in raw_df.columns:
            report.blocking_errors.append(f"{label} '{col}' was not found in the uploaded CSV.")

    chosen_names = [col for _, col in selected]
    if len(chosen_names) != len(set(chosen_names)):
        report.blocking_errors.append("Selected columns (Date, Sales, Category, Store) must be distinct.")

    if report.blocking_errors:
        return report

    # Date checks
    date_raw = raw_df[mapping.date_col]
    missing_date_mask = date_raw.isna() | (date_raw.astype(str).str.strip() == "")
    parsed_dates = pd.to_datetime(date_raw.where(~missing_date_mask), errors="coerce")
    invalid_date_mask = (~missing_date_mask) & parsed_dates.isna()

    report.missing_date_count = int(missing_date_mask.sum())
    report.invalid_date_count = int(invalid_date_mask.sum())
    if report.invalid_date_count > 0:
        report.invalid_date_examples = (
            date_raw.loc[invalid_date_mask].astype(str).unique()[:5].tolist()
        )

    # Numeric sales checks
    parsed_sales, miss_sales, bad_sales, bad_examples = _parse_numeric_series(raw_df[mapping.sales_col])
    report.missing_sales_count = miss_sales
    report.non_numeric_sales_count = bad_sales
    report.non_numeric_sales_examples = bad_examples

    valid_mask = parsed_dates.notna() & parsed_sales.notna()
    report.valid_row_count = int(valid_mask.sum())
    if report.valid_row_count == 0:
        report.blocking_errors.append(
            f"No rows contain both a valid date in '{mapping.date_col}' and a numeric value in '{mapping.sales_col}'."
        )
        return report

    valid_sales = parsed_sales.loc[valid_mask]
    report.negative_sales_count = int((valid_sales < 0).sum())

    # Exact duplicate & key duplicate checks on valid subset
    check_cols = [mapping.date_col, mapping.sales_col]
    key_cols = ["__date__"]
    valid_frame = pd.DataFrame({"__date__": parsed_dates.loc[valid_mask], "__sales__": valid_sales})
    if mapping.category_col:
        valid_frame["__cat__"] = raw_df.loc[valid_mask, mapping.category_col].astype(str).str.strip()
        key_cols.append("__cat__")
        check_cols.append(mapping.category_col)
    if mapping.store_col:
        valid_frame["__store__"] = raw_df.loc[valid_mask, mapping.store_col].astype(str).str.strip()
        key_cols.append("__store__")
        check_cols.append(mapping.store_col)

    report.exact_duplicate_rows = int(raw_df.duplicated(subset=check_cols).sum())
    date_counts = valid_frame["__date__"].value_counts()
    report.duplicate_dates_count = int((date_counts > 1).sum())
    report.duplicate_key_rows = int(valid_frame.duplicated(subset=key_cols).sum())

    # Frequency and missing time period checks
    unique_dates = valid_frame["__date__"]
    report.unique_dates_count = int(unique_dates.nunique())
    report.date_min = str(unique_dates.min().date())
    report.date_max = str(unique_dates.max().date())

    (
        report.detected_frequency,
        report.median_interval_days,
        report.min_interval_days,
        report.max_interval_days,
        report.irregular_interval_count,
        report.missing_periods_preview,
        report.missing_periods_count,
    ) = _detect_frequency_and_gaps(unique_dates)

    report.insufficient_observations = report.unique_dates_count < MIN_RECOMMENDED_OBSERVATIONS

    # Human-readable warnings
    if report.missing_date_count or report.invalid_date_count:
        report.warnings.append(
            f"Date column has {report.missing_date_count} missing and {report.invalid_date_count} invalid date rows."
        )
    if report.missing_sales_count or report.non_numeric_sales_count:
        report.warnings.append(
            f"Metric column has {report.missing_sales_count} missing and {report.non_numeric_sales_count} non-numeric rows."
        )
    if report.negative_sales_count > 0:
        report.warnings.append(
            f"Detected {report.negative_sales_count} negative values (e.g., returns/refunds or adjustments)."
        )
    if report.duplicate_key_rows > 0:
        report.warnings.append(
            f"Detected {report.duplicate_key_rows} duplicate key rows ({', '.join(k.strip('_') for k in key_cols)})."
        )
    elif report.duplicate_dates_count > 0 and not (mapping.category_col or mapping.store_col):
        report.warnings.append(
            f"{report.duplicate_dates_count} dates appear multiple times; choose how to aggregate duplicate dates."
        )
    if report.missing_periods_count > 0:
        report.warnings.append(
            f"Detected {report.missing_periods_count} missing {report.detected_frequency} time periods between {report.date_min} and {report.date_max}."
        )
    if report.detected_frequency == "Irregular" or report.irregular_interval_count > 0:
        report.warnings.append(
            f"Irregular date intervals detected (median={report.median_interval_days}d, min={report.min_interval_days}d, max={report.max_interval_days}d)."
        )
    if report.insufficient_observations:
        report.warnings.append(
            f"Only {report.unique_dates_count} unique time periods found (recommended >= {MIN_RECOMMENDED_OBSERVATIONS} for reliable trend/seasonal analysis)."
        )

    return report


def prepare_standardized_dataset(
    raw_df: pd.DataFrame,
    mapping: DatasetMapping,
    options: PreparationOptions,
    file_hash: str,
    filename: str,
) -> PreparedDataset:
    """Apply explicit user-chosen cleaning/aggregation options and standardize schema."""
    report = inspect_uploaded_dataset(raw_df, mapping)
    if not report.is_valid_structure:
        raise ValueError("Cannot process dataset: " + " | ".join(report.blocking_errors))

    log: list[str] = [
        f"Loaded '{filename}' ({len(raw_df):,} rows x {len(raw_df.columns)} cols).",
        f"Mapped '{mapping.date_col}' -> date, '{mapping.sales_col}' -> total_sales (label: '{mapping.metric_label}').",
    ]
    if mapping.category_col:
        log.append(f"Mapped optional category column '{mapping.category_col}' -> category.")
    if mapping.store_col:
        log.append(f"Mapped optional store column '{mapping.store_col}' -> store.")

    work = pd.DataFrame()
    date_raw = raw_df[mapping.date_col]
    missing_date_mask = date_raw.isna() | (date_raw.astype(str).str.strip() == "")
    work["date"] = pd.to_datetime(date_raw.where(~missing_date_mask), errors="coerce")
    parsed_sales, _, _, _ = _parse_numeric_series(raw_df[mapping.sales_col])
    work["total_sales"] = parsed_sales

    if mapping.category_col:
        work["category"] = (
            raw_df[mapping.category_col].fillna("Missing").astype(str).str.strip().replace("", "Missing")
        )
    if mapping.store_col:
        work["store"] = (
            raw_df[mapping.store_col].fillna("Missing").astype(str).str.strip().replace("", "Missing")
        )

    invalid_mask = work["date"].isna() | work["total_sales"].isna()
    n_invalid = int(invalid_mask.sum())
    if n_invalid > 0:
        if options.invalid_row_strategy == "fail":
            raise ValueError(
                f"Strict validation selected: found {n_invalid} rows with missing/invalid date or sales."
            )
        work = work.loc[~invalid_mask].copy()
        log.append(f"Dropped {n_invalid:,} rows with missing or invalid date/sales values.")

    if work.empty:
        raise ValueError("No valid rows remain after applying invalid-row handling.")

    # Negative value handling
    n_neg = int((work["total_sales"] < 0).sum())
    if n_neg > 0:
        if options.negative_strategy == "drop":
            work = work.loc[work["total_sales"] >= 0].copy()
            log.append(f"Dropped {n_neg:,} rows with negative values.")
        elif options.negative_strategy == "clip_zero":
            work["total_sales"] = work["total_sales"].clip(lower=0.0)
            log.append(f"Clipped {n_neg:,} negative values to 0.0.")
        else:
            log.append(f"Retained {n_neg:,} negative values as recorded.")

    if work.empty:
        raise ValueError("No rows remain after negative-value filtering.")

    # Duplicate handling at the finest mapped grain
    grain_cols = ["date"]
    if "category" in work.columns:
        grain_cols.append("category")
    if "store" in work.columns:
        grain_cols.append("store")

    before_dup = len(work)
    if options.duplicate_strategy == "sum":
        detail_df = work.groupby(grain_cols, as_index=False)["total_sales"].sum()
        if len(detail_df) < before_dup:
            log.append(f"Summed duplicate records by {grain_cols} ({before_dup:,} -> {len(detail_df):,} rows).")
    elif options.duplicate_strategy == "mean":
        detail_df = work.groupby(grain_cols, as_index=False)["total_sales"].mean()
        if len(detail_df) < before_dup:
            log.append(f"Averaged duplicate records by {grain_cols} ({before_dup:,} -> {len(detail_df):,} rows).")
    else:
        detail_df = work.drop_duplicates(subset=grain_cols, keep="first").copy()
        if len(detail_df) < before_dup:
            log.append(f"Kept first occurrence for duplicate {grain_cols} ({before_dup:,} -> {len(detail_df):,} rows).")

    detail_df = detail_df.sort_values(grain_cols).reset_index(drop=True)

    # Build time-series aggregate across all categories/stores per date
    series_df = (
        detail_df.groupby("date", as_index=False)
        .agg(
            total_sales=("total_sales", "sum"),
            record_count=("total_sales", "size"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    series_df["is_imputed_period"] = False

    # Missing period handling (only if regular frequency detected & user requests filling)
    freq = report.detected_frequency
    if options.missing_period_strategy != "leave_gaps" and freq in ("D", "W", "M") and len(series_df) >= 2:
        min_d, max_d = series_df["date"].min(), series_df["date"].max()
        if freq == "D":
            full_dates = pd.date_range(min_d, max_d, freq="D")
            grid = pd.DataFrame({"date": full_dates})
            merged = grid.merge(series_df, on="date", how="left")
        elif freq == "W":
            anchor = min_d.day_name()[:3].upper()
            full_dates = pd.date_range(min_d, max_d, freq=f"W-{anchor}")
            # Snap observed dates to the same weekly period to align
            obs = series_df.copy()
            obs["__period__"] = obs["date"].dt.to_period("W")
            grid = pd.DataFrame({"date": full_dates, "__period__": full_dates.to_period("W")})
            merged = grid.merge(obs.drop(columns=["date"]), on="__period__", how="left").drop(columns=["__period__"])
        else:  # "M"
            obs = series_df.copy()
            obs["__period__"] = obs["date"].dt.to_period("M")
            full_periods = pd.period_range(min_d.to_period("M"), max_d.to_period("M"), freq="M")
            grid = pd.DataFrame({"date": full_periods.to_timestamp(), "__period__": full_periods})
            merged = grid.merge(obs.drop(columns=["date"]), on="__period__", how="left").drop(columns=["__period__"])

        missing_mask = merged["total_sales"].isna()
        n_filled = int(missing_mask.sum())
        merged["is_imputed_period"] = missing_mask
        merged["record_count"] = merged["record_count"].fillna(0).astype("int64")

        if options.missing_period_strategy == "fill_zero":
            merged["total_sales"] = merged["total_sales"].fillna(0.0)
        elif options.missing_period_strategy == "forward_fill":
            merged["total_sales"] = merged["total_sales"].ffill()
        elif options.missing_period_strategy == "linear_interpolate":
            merged["total_sales"] = merged["total_sales"].interpolate(method="linear")

        series_df = merged.sort_values("date").reset_index(drop=True)
        if n_filled > 0:
            log.append(
                f"Applied '{options.missing_period_strategy}' across {n_filled} missing {freq} periods."
            )
    else:
        log.append("Preserved observed time intervals without filling missing periods.")

    return PreparedDataset(
        context_id=create_dataset_context_id(file_hash),
        file_hash=file_hash,
        filename=filename,
        mapping=mapping,
        options=options,
        validation_report=report,
        detail_df=detail_df,
        series_df=series_df,
        processing_log=log,
    )
