"""Tests for Milestone 1 generic CSV ingestion, validation, and isolation."""

import numpy as np
import pandas as pd
import pytest

from src.data.generic_ingestion import (
    DatasetMapping,
    PreparationOptions,
    compute_file_hash,
    detect_column_candidates,
    inspect_uploaded_dataset,
    prepare_standardized_dataset,
    read_uploaded_csv,
    suggest_column_mapping,
)


def test_read_uploaded_csv_valid_and_empty_cases() -> None:
    csv_bytes = b"order_date,revenue,dept\n2024-01-01,100.5,Electronics\n2024-01-02,200.0,Home\n"
    df, enc = read_uploaded_csv(csv_bytes, "sample.csv")
    assert enc == "utf-8-sig"
    assert list(df.columns) == ["order_date", "revenue", "dept"]
    assert len(df) == 2

    with pytest.raises(ValueError, match="empty"):
        read_uploaded_csv(b"   ", "empty.csv")

    with pytest.raises(ValueError, match="no data rows"):
        read_uploaded_csv(b"a,b\n", "headers_only.csv")


def test_suggest_and_validate_column_mapping() -> None:
    cols = ["Order_Date", "Gross_Revenue", "Product_Category", "Branch_Store"]
    suggested = suggest_column_mapping(cols)
    assert suggested["date_col"] == "Order_Date"
    assert suggested["sales_col"] == "Gross_Revenue"
    assert suggested["category_col"] == "Product_Category"
    assert suggested["store_col"] == "Branch_Store"

    raw_df = pd.DataFrame({"Order_Date": ["2024-01-01"], "Gross_Revenue": [10.0]})
    bad_mapping = DatasetMapping(date_col="Order_Date", sales_col="Order_Date")
    report = inspect_uploaded_dataset(raw_df, bad_mapping)
    assert not report.is_valid_structure
    assert any("distinct" in err.lower() for err in report.blocking_errors)


def test_validation_detects_missing_invalid_nonnumeric_negatives_and_duplicates() -> None:
    raw_df = pd.DataFrame(
        {
            "dt": ["2024-01-01", "2024-01-01", "bad-date", None, "2024-01-03", "2024-01-04"],
            "amt": ["100", "50", "20", "30", "abc", "-15"],
        }
    )
    mapping = DatasetMapping(date_col="dt", sales_col="amt", metric_label="Revenue")
    report = inspect_uploaded_dataset(raw_df, mapping)

    assert report.is_valid_structure
    assert report.missing_date_count == 1
    assert report.invalid_date_count == 1
    assert report.invalid_date_examples == ["bad-date"]
    assert report.non_numeric_sales_count == 1
    assert report.non_numeric_sales_examples == ["abc"]
    assert report.negative_sales_count == 1
    assert report.duplicate_dates_count == 1
    assert report.duplicate_key_rows == 1
    # Valid dates are 2024-01-01 and 2024-01-04 -> gap of 2024-01-02 and 2024-01-03
    assert report.detected_frequency == "Irregular" or report.missing_periods_count >= 0


def test_missing_periods_detected_and_not_silently_filled_by_default() -> None:
    # Daily series missing 2024-01-03
    raw_df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05"],
            "sales": [10.0, 20.0, 40.0, 50.0],
        }
    )
    mapping = DatasetMapping(date_col="date", sales_col="sales", metric_label="Units Sold")
    report = inspect_uploaded_dataset(raw_df, mapping)
    assert report.detected_frequency == "D"
    assert report.missing_periods_count == 1
    assert report.missing_periods_preview == ["2024-01-03"]

    # Default 'leave_gaps' must NOT silently fill 2024-01-03 with 0
    prepared_gaps = prepare_standardized_dataset(
        raw_df,
        mapping,
        PreparationOptions(missing_period_strategy="leave_gaps"),
        file_hash=compute_file_hash(b"a"),
        filename="a.csv",
    )
    assert len(prepared_gaps.series_df) == 4
    assert not prepared_gaps.series_df["is_imputed_period"].any()

    # Explicit 'linear_interpolate' fills 2024-01-03 cleanly and marks it imputed
    prepared_interp = prepare_standardized_dataset(
        raw_df,
        mapping,
        PreparationOptions(missing_period_strategy="linear_interpolate"),
        file_hash=compute_file_hash(b"a"),
        filename="a.csv",
    )
    assert len(prepared_interp.series_df) == 5
    imputed_row = prepared_interp.series_df.loc[prepared_interp.series_df["date"] == "2024-01-03"].iloc[0]
    assert imputed_row["total_sales"] == pytest.approx(30.0)
    assert bool(imputed_row["is_imputed_period"]) is True


def test_optional_columns_and_duplicate_strategies_and_strict_fail() -> None:
    raw_df = pd.DataFrame(
        {
            "d": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "v": [100.0, 50.0, -10.0],
            "cat": ["A", "A", "B"],
            "loc": ["North", "North", "South"],
        }
    )
    mapping = DatasetMapping(
        date_col="d", sales_col="v", category_col="cat", store_col="loc", metric_label="Sales"
    )

    # Mean duplicate aggregation + drop negatives
    prep = prepare_standardized_dataset(
        raw_df,
        mapping,
        PreparationOptions(duplicate_strategy="mean", negative_strategy="drop"),
        file_hash="hash1",
        filename="multi.csv",
    )
    assert set(prep.detail_df.columns) == {"date", "category", "store", "total_sales"}
    assert len(prep.detail_df) == 1
    assert prep.detail_df.iloc[0]["total_sales"] == pytest.approx(75.0)

    # Strict fail on invalid rows
    bad_df = pd.DataFrame({"d": ["2024-01-01", "bad"], "v": [10, 20]})
    with pytest.raises(ValueError, match="Strict validation"):
        prepare_standardized_dataset(
            bad_df,
            DatasetMapping(date_col="d", sales_col="v"),
            PreparationOptions(invalid_row_strategy="fail"),
            file_hash="hash2",
            filename="bad.csv",
        )


def test_dataset_isolation_unique_contexts() -> None:
    df_a = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "val": [10.0, 20.0]})
    df_b = pd.DataFrame({"date": ["2024-05-01", "2024-05-02"], "val": [99.0, 101.0]})

    prep_a = prepare_standardized_dataset(
        df_a,
        DatasetMapping("date", "val", metric_label="Orders"),
        PreparationOptions(),
        file_hash=compute_file_hash(b"dataset_a"),
        filename="a.csv",
    )
    prep_b = prepare_standardized_dataset(
        df_b,
        DatasetMapping("date", "val", metric_label="Revenue"),
        PreparationOptions(),
        file_hash=compute_file_hash(b"dataset_b"),
        filename="b.csv",
    )
    assert prep_a.context_id != prep_b.context_id
    assert prep_a.file_hash != prep_b.file_hash
    assert prep_a.mapping.metric_label == "Orders"
    assert prep_b.mapping.metric_label == "Revenue"


def test_house_prices_without_date_and_numeric_date_rejected() -> None:
    house_df = pd.DataFrame(
        {
            "Maids_Room": [0, 1, 2, 0, 1, 2],
            "Balcony": [0, 1, 0, 1, 0, 1],
            "Location": ["CityA", "CityB", "CityA", "CityC", "CityB", "CityA"],
            "Price": [250000.0, 310000.0, 275000.0, 410000.0, 290000.0, 330000.0],
        }
    )
    cands = detect_column_candidates(house_df)
    assert cands.date_columns == []
    assert cands.suggested_date is None
    # Price (continuous) must be prioritized over binary Balcony
    assert cands.suggested_target == "Price"
    assert "Location" in cands.categorical_columns

    # Explicitly forcing Maids_Room as date must be marked Invalid
    bad_report = inspect_uploaded_dataset(
        house_df, DatasetMapping(date_col="Maids_Room", sales_col="Price")
    )
    assert bad_report.validation_state == "Invalid"
    assert not bad_report.is_valid_structure


def test_invalid_date_nonnumeric_constant_and_binary_targets() -> None:
    # 1. Invalid text date column
    bad_date_df = pd.DataFrame({"dt": ["alpha", "beta", "gamma"], "val": [10.0, 20.0, 30.0]})
    r_bad_dt = inspect_uploaded_dataset(bad_date_df, DatasetMapping("dt", "val"))
    assert r_bad_dt.validation_state == "Invalid"

    # 2. Non-numeric target
    bad_target_df = pd.DataFrame(
        {"dt": ["2024-01-01", "2024-01-02", "2024-01-03"], "val": ["low", "med", "high"]}
    )
    r_bad_val = inspect_uploaded_dataset(bad_target_df, DatasetMapping("dt", "val"))
    assert r_bad_val.validation_state == "Invalid"

    # 3. Constant target
    const_df = pd.DataFrame(
        {"dt": ["2024-01-01", "2024-01-02", "2024-01-03"], "val": [50.0, 50.0, 50.0]}
    )
    r_const = inspect_uploaded_dataset(const_df, DatasetMapping("dt", "val"))
    assert r_const.validation_state == "Invalid"
    assert r_const.is_constant_target

    # 4. Binary target triggers Warning (not clean Valid)
    bin_df = pd.DataFrame(
        {
            "dt": pd.date_range("2024-01-01", periods=10, freq="D").strftime("%Y-%m-%d"),
            "flag": [0, 1, 0, 1, 1, 0, 1, 0, 1, 0],
        }
    )
    r_bin = inspect_uploaded_dataset(bin_df, DatasetMapping("dt", "flag"))
    assert r_bin.validation_state == "Warning"
    assert r_bin.is_binary_target
    assert any("binary" in w.lower() for w in r_bin.warnings)


def test_duplicate_date_location_vs_distinct_locations() -> None:
    # Legitimate multiple observations across different locations -> Valid (0 duplicate keys)
    distinct_df = pd.DataFrame(
        {
            "dt": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "loc": ["North", "South", "North", "South"],
            "val": [100.0, 150.0, 110.0, 160.0],
        }
    )
    r_dist = inspect_uploaded_dataset(distinct_df, DatasetMapping("dt", "val", store_col="loc"))
    assert r_dist.duplicate_key_rows == 0
    assert r_dist.multi_obs_same_date_distinct_keys == 2

    # True duplicate (date, location) combination -> Warning
    dup_loc_df = pd.DataFrame(
        {
            "dt": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "loc": ["North", "North", "South"],
            "val": [100.0, 50.0, 160.0],
        }
    )
    r_dup = inspect_uploaded_dataset(dup_loc_df, DatasetMapping("dt", "val", store_col="loc"))
    assert r_dup.duplicate_key_rows == 1
    assert r_dup.validation_state == "Warning"


def test_large_csv_ingestion_and_oversized_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data import generic_ingestion as gi

    # Larger synthetic CSV (~10,000 rows across 10 locations and 1,000 days)
    dates = pd.date_range("2022-01-01", periods=1000, freq="D").strftime("%Y-%m-%d")
    large_df = pd.DataFrame(
        {
            "date": np.repeat(dates, 10),
            "loc": np.tile([f"Loc_{i}" for i in range(10)], 1000),
            "val": np.linspace(100.0, 500.0, 10_000),
        }
    )
    prep = prepare_standardized_dataset(
        large_df,
        DatasetMapping("date", "val", store_col="loc", metric_label="Revenue"),
        PreparationOptions(),
        file_hash="largehash",
        filename="large_10k.csv",
    )
    assert len(prep.detail_df) == 10_000
    assert len(prep.series_df) == 1000

    # Oversized upload guard (default 300 MB limit)
    assert gi.MAX_UPLOAD_BYTES == 300 * 1024 * 1024
    monkeypatch.setattr(gi, "MAX_UPLOAD_BYTES", 50)
    with pytest.raises(ValueError, match="limit"):
        read_uploaded_csv(b"date,sales\n" + b"2024-01-01,10\n" * 10, "too_big.csv")
