"""Unit tests for Stage 3 data preprocessing utilities."""

from pathlib import Path
import pandas as pd
import pytest

from src.data.preprocessing import (
    build_daily_sales,
    clean_holidays,
    clean_oil,
    clean_stores,
    validate_sales_frame,
)
from src.utils.config import get_project_root


def test_clean_oil_fills_gaps_without_lookahead() -> None:
    raw_oil = pd.DataFrame(
        {
            "date": ["2013-01-01", "2013-01-02", "2013-01-04"],
            "dcoilwtico": [None, 93.14, 95.00],
        }
    )
    cleaned = clean_oil(
        raw_oil,
        start_date=pd.Timestamp("2013-01-01"),
        end_date=pd.Timestamp("2013-01-05"),
    )
    assert len(cleaned) == 5
    assert cleaned["dcoilwtico"].isna().sum() == 0
    # 2013-01-03 missing day must forward-fill from 2013-01-02 (93.14), not 2013-01-04 (95.00).
    assert cleaned.loc[cleaned["date"] == "2013-01-03", "dcoilwtico"].iloc[0] == pytest.approx(93.14)
    # 2013-01-05 weekend must forward-fill from 2013-01-04 (95.00).
    assert cleaned.loc[cleaned["date"] == "2013-01-05", "dcoilwtico"].iloc[0] == pytest.approx(95.00)


def test_clean_holidays_deduplicates_and_excludes_transferred() -> None:
    raw_holidays = pd.DataFrame(
        {
            "date": ["2016-05-01", "2016-05-01", "2017-01-01", "2017-01-02"],
            "type": ["Holiday", "Event", "Holiday", "Transfer"],
            "locale": ["National", "National", "National", "National"],
            "locale_name": ["Ecuador", "Ecuador", "Ecuador", "Ecuador"],
            "description": ["Dia del Trabajo", "Terremoto+15", "Primer dia", "Traslado Primer dia"],
            "transferred": [False, False, True, False],
        }
    )
    daily_hol = clean_holidays(raw_holidays)
    # 2017-01-01 was transferred=True so only 2016-05-01 and 2017-01-02 remain.
    assert len(daily_hol) == 2
    assert daily_hol["date"].is_unique
    row_may1 = daily_hol.loc[daily_hol["date"] == "2016-05-01"].iloc[0]
    assert row_may1["is_holiday"] == 1
    assert row_may1["is_event"] == 1
    assert row_may1["holiday_event_count"] == 2


def test_build_daily_sales_reindexes_closed_days() -> None:
    train = validate_sales_frame(
        pd.DataFrame(
            {
                "id": [0, 1, 2, 3],
                "date": ["2013-12-24", "2013-12-24", "2013-12-26", "2013-12-26"],
                "store_nbr": [1, 2, 1, 2],
                "family": ["GROCERY I", "GROCERY I", "GROCERY I", "GROCERY I"],
                "sales": [100.0, 0.0, 120.0, 80.0],
                "onpromotion": [2, 0, 3, 1],
            }
        ),
        is_train=True,
    )
    oil = clean_oil(
        pd.DataFrame({"date": ["2013-12-24", "2013-12-26"], "dcoilwtico": [98.0, 99.0]}),
        pd.Timestamp("2013-12-24"),
        pd.Timestamp("2013-12-26"),
    )
    holidays = clean_holidays(
        pd.DataFrame(
            {
                "date": ["2013-12-25"],
                "type": ["Holiday"],
                "locale": ["National"],
                "locale_name": ["Ecuador"],
                "description": ["Navidad"],
                "transferred": [False],
            }
        )
    )
    daily = build_daily_sales(train, oil, holidays)
    assert len(daily) == 3
    dec25 = daily.loc[daily["date"] == "2013-12-25"].iloc[0]
    assert dec25["total_sales"] == 0.0
    assert dec25["is_closed_day"] == 1
    assert dec25["is_holiday"] == 1
    assert dec25["active_stores"] == 0


def test_clean_stores_rejects_duplicates() -> None:
    dup_stores = pd.DataFrame(
        {
            "store_nbr": [1, 1],
            "city": ["Quito", "Quito"],
            "state": ["Pichincha", "Pichincha"],
            "type": ["D", "D"],
            "cluster": [13, 13],
        }
    )
    with pytest.raises(ValueError, match="Duplicate store_nbr"):
        clean_stores(dup_stores)


def test_processed_daily_sales_exists_if_pipeline_ran() -> None:
    processed_file = get_project_root() / "data" / "processed" / "daily_sales.csv"
    if processed_file.exists():
        df = pd.read_csv(processed_file)
        assert len(df) == 1688
        assert df["total_sales"].isna().sum() == 0
