"""Generic user-uploaded CSV ingestion, validation, standardization, and isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import re
from typing import Literal
import uuid

import numpy as np
import pandas as pd

FrequencyCode = Literal["D", "W", "M", "Sub-daily", "Irregular", "Unknown"]
ValidationState = Literal["Valid", "Warning", "Invalid"]
InvalidRowStrategy = Literal["drop_invalid", "fail"]
NegativeStrategy = Literal["keep", "drop", "clip_zero"]
DuplicateStrategy = Literal["sum", "mean", "keep_first"]
MissingPeriodStrategy = Literal["leave_gaps", "fill_zero", "forward_fill", "linear_interpolate"]

MIN_RECOMMENDED_OBSERVATIONS = 8
MAX_UPLOAD_BYTES = 300 * 1024 * 1024  # 300 MB safety cap for interactive in-memory uploads
_PURE_NUMERIC_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_DATE_HINT_RE = re.compile(r"[-/.:]|[A-Za-z]{3}")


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
class ColumnCandidates:
    """Categorized column suggestions evaluated across the full uploaded DataFrame."""

    date_columns: list[str] = field(default_factory=list)
    numeric_target_columns: list[str] = field(default_factory=list)
    other_target_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    suggested_date: str | None = None
    suggested_target: str | None = None
    suggested_category: str | None = None
    suggested_store: str | None = None
    target_profiles: dict[str, dict[str, object]] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Non-destructive diagnostic report for a user-uploaded CSV."""

    raw_rows: int
    raw_columns: int
    validation_state: ValidationState = "Invalid"
    blocking_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_date_count: int = 0
    invalid_date_count: int = 0
    invalid_date_examples: list[str] = field(default_factory=list)
    missing_sales_count: int = 0
    non_numeric_sales_count: int = 0
    non_numeric_sales_examples: list[str] = field(default_factory=list)
    negative_sales_count: int = 0
    target_unique_count: int = 0
    is_binary_target: bool = False
    is_low_cardinality_target: bool = False
    is_constant_target: bool = False
    exact_duplicate_rows: int = 0
    duplicate_dates_count: int = 0
    duplicate_key_rows: int = 0
    multi_obs_same_date_distinct_keys: int = 0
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
        """Return True if mapping and columns have no blocking errors."""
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
    """Parse CSV bytes safely with size check, encoding fallback, and clear error messages."""
    if not file_bytes or len(file_bytes.strip()) == 0:
        raise ValueError(f"Uploaded file '{filename}' is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        limit_label = (
            f"{MAX_UPLOAD_BYTES / (1024 * 1024):.0f} MB"
            if MAX_UPLOAD_BYTES >= 1024 * 1024
            else f"{MAX_UPLOAD_BYTES:,} bytes"
        )
        raise ValueError(
            f"Uploaded file '{filename}' ({size_mb:.1f} MB) exceeds the {limit_label} interactive limit."
        )

    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            if df.empty or len(df.columns) == 0:
                raise ValueError(f"Uploaded file '{filename}' contains no data rows.")
            df.columns = [str(c).strip() for c in df.columns]
            return df, encoding
        except UnicodeDecodeError as exc:
            last_exc = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"Uploaded file '{filename}' has no readable CSV columns.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse '{filename}' as a valid CSV: {exc}") from exc

    raise ValueError(f"Unable to decode '{filename}' with UTF-8 or Latin-1 encoding: {last_exc}")


def _parse_date_series(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Parse genuine calendar dates while rejecting numeric/boolean columns as dates.

    In pandas, ``pd.to_datetime(numeric_series)`` interprets integers like ``0, 1, 2``
    as nanoseconds since 1970-01-01. This function explicitly rejects numeric, boolean,
    and plain numeric-string values so arbitrary numeric columns (e.g., ``Maids_Room``,
    ``ID``, ``Price``) are never misclassified as dates.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        missing_mask = series.isna()
        return pd.to_datetime(series, errors="coerce"), missing_mask, pd.Series(False, index=series.index)

    is_missing = series.isna()
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
        return parsed, is_missing, ~is_missing

    cleaned = series.astype(str).str.strip()
    blank_mask = (~is_missing) & (cleaned == "")
    missing_mask = is_missing | blank_mask
    non_missing = cleaned.where(~missing_mask)

    # Reject pure numbers (e.g. "0", "1", "2024", "45.5") and require date separators or month names
    looks_numeric = non_missing.fillna("").str.match(_PURE_NUMERIC_RE)
    has_date_hint = non_missing.fillna("").str.contains(_DATE_HINT_RE)
    candidate_mask = (~missing_mask) & (~looks_numeric) & has_date_hint

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if candidate_mask.any():
        parsed_vals = pd.to_datetime(non_missing.loc[candidate_mask], errors="coerce", format="mixed")
        # Guard against implausible parsed years (e.g., epoch artifact < 1900 or > 2100)
        year_ok = parsed_vals.dt.year.between(1900, 2100)
        parsed.loc[candidate_mask] = parsed_vals.where(year_ok, pd.NaT)

    invalid_mask = (~missing_mask) & parsed.isna()
    return parsed, missing_mask, invalid_mask


def _parse_numeric_series(series: pd.Series) -> tuple[pd.Series, int, int, list[str]]:
    """Parse target values to float while separating true missing vs. non-numeric values."""
    is_missing = series.isna()
    if pd.api.types.is_bool_dtype(series):
        return pd.Series(np.nan, index=series.index, dtype="float64"), int(is_missing.sum()), int((~is_missing).sum()), ["boolean"]

    if pd.api.types.is_numeric_dtype(series):
        parsed = series.astype("float64")
        return parsed, int(is_missing.sum()), 0, []

    cleaned_str = series.astype(str).str.strip()
    blank_mask = (~is_missing) & (cleaned_str == "")
    missing_mask = is_missing | blank_mask

    normalized = cleaned_str.str.replace(",", "", regex=False)
    parsed = pd.to_numeric(normalized.where(~missing_mask), errors="coerce").astype("float64")
    bad_mask = (~missing_mask) & parsed.isna()
    bad_examples = cleaned_str.loc[bad_mask].unique()[:5].tolist()
    return parsed, int(missing_mask.sum()), int(bad_mask.sum()), bad_examples


def detect_column_candidates(raw_df: pd.DataFrame) -> ColumnCandidates:
    """Inspect all columns across the full dataset to identify suitable date, target, and grouping columns."""
    candidates = ColumnCandidates()
    n_rows = len(raw_df)
    if n_rows == 0 or raw_df.empty:
        return candidates

    date_scores: list[tuple[int, float, int, str]] = []
    target_scores: list[tuple[int, int, int, str]] = []

    for col in raw_df.columns:
        ser = raw_df[col]
        col_l = col.lower()

        # 1. Evaluate date suitability across the entire column
        parsed_dt, miss_dt, _ = _parse_date_series(ser)
        non_miss_dt = int((~miss_dt).sum())
        valid_dt = int(parsed_dt.notna().sum())
        valid_ratio_dt = (valid_dt / non_miss_dt) if non_miss_dt > 0 else 0.0
        unique_dt = int(parsed_dt.dropna().nunique())

        if non_miss_dt > 0 and valid_ratio_dt >= 0.75 and valid_dt >= min(2, non_miss_dt):
            candidates.date_columns.append(col)
            name_bonus = 1 if any(k in col_l for k in ("date", "time", "ds", "period", "day", "month")) else 0
            date_scores.append((name_bonus, valid_ratio_dt, unique_dt, col))

        # 2. Evaluate numeric target suitability across the entire column
        parsed_num, miss_num, bad_num, _ = _parse_numeric_series(ser)
        valid_num_vals = parsed_num.dropna()
        valid_num_cnt = int(len(valid_num_vals))
        non_miss_num = int(n_rows - miss_num)
        num_ratio = (valid_num_cnt / non_miss_num) if non_miss_num > 0 else 0.0
        unique_num = int(valid_num_vals.nunique()) if valid_num_cnt > 0 else 0
        is_const = valid_num_cnt > 0 and unique_num <= 1
        is_binary = unique_num == 2
        is_low_card = 2 < unique_num <= 5 and valid_num_cnt >= 20

        candidates.target_profiles[col] = {
            "is_numeric": bool(non_miss_num > 0 and num_ratio >= 0.80 and valid_num_cnt > 0),
            "valid_count": valid_num_cnt,
            "unique_count": unique_num,
            "is_constant": is_const,
            "is_binary": is_binary,
            "is_low_cardinality": is_low_card,
        }

        if non_miss_num > 0 and num_ratio >= 0.80 and valid_num_cnt > 0 and col not in candidates.date_columns:
            candidates.numeric_target_columns.append(col)
            # Prefer non-constant, non-binary, higher-cardinality numeric columns without hardcoding domain names
            quality_tier = 0 if is_const else (1 if (is_binary or is_low_card) else 2)
            id_penalty = 0 if any(tok in col_l for tok in ("id", "_id", "code", "zip")) and col_l != "id" else 1
            if col_l == "id":
                id_penalty = 0
            target_scores.append((quality_tier, id_penalty, unique_num, col))
        elif col not in candidates.date_columns:
            candidates.other_target_columns.append(col)

    # Sort date candidates best-first
    date_scores.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    candidates.date_columns = [t[3] for t in date_scores]
    candidates.suggested_date = candidates.date_columns[0] if candidates.date_columns else None

    # Sort numeric target candidates best-first
    target_scores.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    candidates.numeric_target_columns = [t[3] for t in target_scores]
    candidates.suggested_target = (
        candidates.numeric_target_columns[0] if candidates.numeric_target_columns else None
    )

    # 3. Evaluate optional categorical / grouping columns
    cat_scores: list[tuple[int, int, str]] = []
    for col in raw_df.columns:
        if col in {candidates.suggested_date, candidates.suggested_target} or col in candidates.date_columns:
            continue
        ser = raw_df[col]
        if pd.api.types.is_float_dtype(ser):
            continue
        non_null = ser.dropna()
        if non_null.empty:
            continue
        nunique = int(non_null.astype(str).str.strip().nunique())
        # Suitable discrete grouping column: 2..max(100, 25% of rows), and not unique row IDs
        max_card = max(100, int(n_rows * 0.25))
        is_text_cat = pd.api.types.is_object_dtype(ser) or pd.api.types.is_string_dtype(ser) or isinstance(ser.dtype, pd.CategoricalDtype)
        is_discrete_int = pd.api.types.is_integer_dtype(ser) and 2 <= nunique <= min(100, max(2, n_rows // 3))
        if (is_text_cat and 2 <= nunique <= max_card) or is_discrete_int:
            candidates.categorical_columns.append(col)
            cat_scores.append((1 if is_text_cat else 0, nunique, col))

    # Prioritize categorical columns for optional Category & Store/Location suggestions
    def _pick_optional(keywords: tuple[str, ...], exclude: set[str]) -> str | None:
        for col in candidates.categorical_columns:
            if col not in exclude and any(k in col.lower() for k in keywords):
                return col
        return None

    candidates.suggested_category = _pick_optional(
        ("family", "category", "product", "item", "segment", "type", "department"),
        exclude=set(),
    )
    used = {c for c in (candidates.suggested_category,) if c}
    candidates.suggested_store = _pick_optional(
        ("store", "location", "branch", "region", "city", "state", "shop", "outlet", "area"),
        exclude=used,
    )
    return candidates


def suggest_column_mapping(columns: list[str], raw_df: pd.DataFrame | None = None) -> dict[str, str | None]:
    """Suggest column selections using full-data profiling when DataFrame is provided."""
    if raw_df is not None:
        cands = detect_column_candidates(raw_df)
        return {
            "date_col": cands.suggested_date,
            "sales_col": cands.suggested_target,
            "category_col": cands.suggested_category,
            "store_col": cands.suggested_store,
        }

    # Backwards-compatible name-only helper when only column names are passed
    lower_map = {col.lower(): col for col in columns}

    def _pick(candidates: tuple[str, ...]) -> str | None:
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for col in columns:
            if any(cand in col.lower() for cand in candidates):
                return col
        return None

    date_guess = _pick(("date", "datetime", "timestamp", "order_date", "ds", "period", "month", "day"))
    sales_guess = _pick(("sales", "revenue", "amount", "total", "units", "quantity", "qty", "value", "y"))
    cat_guess = _pick(("family", "category", "product", "item", "sku", "department", "segment"))
    store_guess = _pick(("store", "store_nbr", "location", "branch", "region", "shop", "outlet"))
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


def _detect_frequency_and_gaps(unique_dates: pd.Series) -> tuple[FrequencyCode, float | None, float | None, float | None, int, list[str], int]:
    """Infer likely time-series frequency and detect irregular intervals & missing periods."""
    sorted_dates = pd.Series(unique_dates.dropna().unique()).sort_values().reset_index(drop=True)
    if len(sorted_dates) < 2:
        return "Unknown", None, None, None, 0, [], 0

    deltas = sorted_dates.diff().dropna()
    seconds = deltas.dt.total_seconds()
    if float(seconds.median()) < 86400:
        median_days = round(float(seconds.median()) / 86400.0, 4)
        min_days = round(float(seconds.min()) / 86400.0, 4)
        max_days = round(float(seconds.max()) / 86400.0, 4)
        return "Sub-daily", median_days, min_days, max_days, int((seconds != seconds.median()).sum()), [], 0

    diffs = deltas.dt.days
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
    """Validate mapped columns, types, duplicates, and continuity with explicit Valid/Warning/Invalid states."""
    report = ValidationReport(raw_rows=int(len(raw_df)), raw_columns=int(len(raw_df.columns)))

    if not mapping.metric_label or not mapping.metric_label.strip():
        report.blocking_errors.append("Metric label cannot be empty.")

    if not mapping.date_col:
        report.blocking_errors.append("No valid date column selected.")
    if not mapping.sales_col:
        report.blocking_errors.append("No valid numeric target column selected.")

    selected = []
    if mapping.date_col:
        selected.append(("Date column", mapping.date_col))
    if mapping.sales_col:
        selected.append(("Sales/Target column", mapping.sales_col))
    if mapping.category_col:
        selected.append(("Category column", mapping.category_col))
    if mapping.store_col:
        selected.append(("Store/Location column", mapping.store_col))

    for label, col in selected:
        if col not in raw_df.columns:
            report.blocking_errors.append(f"{label} '{col}' was not found in the uploaded CSV.")

    chosen_names = [col for _, col in selected]
    if len(chosen_names) != len(set(chosen_names)):
        report.blocking_errors.append("Selected columns (Date, Target, Category, Store/Location) must be distinct.")

    if report.blocking_errors:
        report.validation_state = "Invalid"
        return report

    # Date checks (rejecting numeric/epoch artifacts)
    date_raw = raw_df[mapping.date_col]
    parsed_dates, missing_date_mask, invalid_date_mask = _parse_date_series(date_raw)

    report.missing_date_count = int(missing_date_mask.sum())
    report.invalid_date_count = int(invalid_date_mask.sum())
    if report.invalid_date_count > 0:
        report.invalid_date_examples = (
            date_raw.loc[invalid_date_mask].astype(str).unique()[:5].tolist()
        )

    if int(parsed_dates.notna().sum()) == 0:
        report.blocking_errors.append(
            f"No valid date column detected: column '{mapping.date_col}' contains no parseable calendar dates."
        )

    # Numeric target checks
    parsed_sales, miss_sales, bad_sales, bad_examples = _parse_numeric_series(raw_df[mapping.sales_col])
    report.missing_sales_count = miss_sales
    report.non_numeric_sales_count = bad_sales
    report.non_numeric_sales_examples = bad_examples

    if int(parsed_sales.notna().sum()) == 0:
        report.blocking_errors.append(
            f"Selected target column '{mapping.sales_col}' contains no valid numeric values."
        )

    if report.blocking_errors:
        report.validation_state = "Invalid"
        return report

    valid_mask = parsed_dates.notna() & parsed_sales.notna()
    report.valid_row_count = int(valid_mask.sum())
    if report.valid_row_count == 0:
        report.blocking_errors.append(
            f"No rows contain both a valid date in '{mapping.date_col}' and a numeric value in '{mapping.sales_col}'."
        )
        report.validation_state = "Invalid"
        return report

    valid_sales = parsed_sales.loc[valid_mask]
    report.negative_sales_count = int((valid_sales < 0).sum())
    report.target_unique_count = int(valid_sales.nunique())
    report.is_constant_target = bool(
        report.valid_row_count >= 2
        and (report.target_unique_count <= 1 or float(valid_sales.std()) == 0.0)
    )
    report.is_binary_target = report.target_unique_count == 2
    report.is_low_cardinality_target = 2 < report.target_unique_count <= 5 and report.valid_row_count >= 20

    if report.is_constant_target:
        const_val = valid_sales.iloc[0]
        report.blocking_errors.append(
            f"Selected target '{mapping.sales_col}' is constant (all valid values equal {const_val:g}) and has no variation to forecast."
        )
        report.validation_state = "Invalid"
        return report

    # Duplicate vs. legitimate multi-observation checks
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
    if len(key_cols) > 1 and report.duplicate_dates_count > 0:
        dedup_keys = valid_frame.drop_duplicates(subset=key_cols)
        multi_counts = dedup_keys["__date__"].value_counts()
        report.multi_obs_same_date_distinct_keys = int((multi_counts > 1).sum())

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

    # Human-readable warnings (never mistaken for clean "Valid")
    if report.is_binary_target:
        report.warnings.append(
            f"The selected target '{mapping.sales_col}' appears to be binary (2 unique values). Consider choosing a continuous numeric target."
        )
    elif report.is_low_cardinality_target:
        report.warnings.append(
            f"The selected target '{mapping.sales_col}' has low cardinality ({report.target_unique_count} unique values across {report.valid_row_count:,} rows) and may be unsuitable for continuous forecasting."
        )
    if report.missing_date_count or report.invalid_date_count:
        report.warnings.append(
            f"Date column has {report.missing_date_count} missing and {report.invalid_date_count} invalid date rows."
        )
    if report.missing_sales_count or report.non_numeric_sales_count:
        report.warnings.append(
            f"Target column has {report.missing_sales_count} missing and {report.non_numeric_sales_count} non-numeric rows."
        )
    if report.negative_sales_count > 0:
        report.warnings.append(
            f"Detected {report.negative_sales_count} negative values (e.g., returns/refunds or adjustments)."
        )
    if report.duplicate_key_rows > 0:
        key_names = [mapping.date_col]
        if mapping.category_col:
            key_names.append(mapping.category_col)
        if mapping.store_col:
            key_names.append(mapping.store_col)
        report.warnings.append(
            f"Detected {report.duplicate_key_rows} duplicate ({', '.join(key_names)}) combinations; confirm an aggregation method below."
        )
    elif report.duplicate_dates_count > 0 and not (mapping.category_col or mapping.store_col):
        report.warnings.append(
            f"{report.duplicate_dates_count} dates appear multiple times without a grouping column; confirm how to aggregate duplicate dates."
        )
    if report.missing_periods_count > 0:
        report.warnings.append(
            f"Detected {report.missing_periods_count} missing {report.detected_frequency} time periods between {report.date_min} and {report.date_max}."
        )
    if report.detected_frequency in ("Irregular", "Sub-daily") or report.irregular_interval_count > 0:
        report.warnings.append(
            f"Time intervals are {report.detected_frequency.lower()} (median={report.median_interval_days}d, min={report.min_interval_days}d, max={report.max_interval_days}d)."
        )
    if report.insufficient_observations:
        report.warnings.append(
            f"Only {report.unique_dates_count} unique time periods were detected. More historical observations (>= {MIN_RECOMMENDED_OBSERVATIONS}) are required for forecasting."
        )

    report.validation_state = "Warning" if report.warnings else "Valid"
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
        log.append(f"Mapped optional store/location column '{mapping.store_col}' -> store.")

    work = pd.DataFrame()
    parsed_dates, _, _ = _parse_date_series(raw_df[mapping.date_col])
    work["date"] = parsed_dates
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
                f"Strict validation selected: found {n_invalid} rows with missing/invalid date or target values."
            )
        work = work.loc[~invalid_mask].copy()
        log.append(f"Dropped {n_invalid:,} rows with missing or invalid date/target values.")

    if work.empty:
        raise ValueError("No valid rows remain after applying invalid-row handling.")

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
            obs = series_df.copy()
            obs["__period__"] = obs["date"].dt.to_period("W")
            grid = pd.DataFrame({"date": full_dates, "__period__": full_dates.to_period("W")})
            merged = grid.merge(obs.drop(columns=["date"]), on="__period__", how="left").drop(columns=["__period__"])
        else:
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
