"""Data loading, validation, cleaning, and merging for the Store Sales dataset.

Preserves all files in ``data/raw/`` untouched and writes cleaned datasets to
``data/processed/``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import load_settings

logger = logging.getLogger(__name__)


def load_raw_datasets(raw_dir: Path, files_cfg: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Load all raw CSV files defined in configuration without modifying them."""
    datasets: dict[str, pd.DataFrame] = {}
    for key, filename in files_cfg.items():
        filepath = raw_dir / filename
        if not filepath.is_file():
            raise FileNotFoundError(
                f"Required raw dataset '{key}' not found at: {filepath}"
            )
        datasets[key] = pd.read_csv(filepath)
        logger.info("Loaded %s (%s): %s rows, %s cols", key, filename, *datasets[key].shape)
    return datasets


def inspect_dataframe(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Return a structured quality summary for a DataFrame."""
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    missing_pct = {col: round(float(pct * 100), 4) for col, pct in df.isna().mean().items()}
    summary: dict[str, Any] = {
        "name": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_counts": missing_counts,
        "missing_pct": missing_pct,
    }
    if "date" in df.columns:
        dt = pd.to_datetime(df["date"], errors="coerce")
        summary["date_min"] = str(dt.min().date()) if dt.notna().any() else None
        summary["date_max"] = str(dt.max().date()) if dt.notna().any() else None
        summary["unique_dates"] = int(dt.nunique())
    return summary


def clean_stores(stores: pd.DataFrame) -> pd.DataFrame:
    """Validate store metadata and strip whitespace from categorical fields."""
    df = stores.copy()
    if df["store_nbr"].duplicated().any():
        raise ValueError("Duplicate store_nbr values detected in stores.csv")
    if df.isna().any().any():
        raise ValueError("Unexpected missing values detected in stores.csv")

    for col in ("city", "state", "type"):
        df[col] = df[col].astype(str).str.strip()
    df["store_nbr"] = df["store_nbr"].astype("int64")
    df["cluster"] = df["cluster"].astype("int64")
    return df.sort_values("store_nbr").reset_index(drop=True)


def clean_oil(
    oil: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Reindex daily WTI oil prices onto a continuous calendar and impute causally.

    Missing non-trading days and NaNs are forward-filled so no future prices leak
    backward. Only a leading NaN on the very first date (e.g., 2013-01-01) is
    filled from the first subsequent trading day so downstream models receive no NaNs.
    """
    df = oil.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")

    full_dates = pd.DataFrame({"date": pd.date_range(start_date, end_date, freq="D")})
    merged = full_dates.merge(df, on="date", how="left")
    merged["oil_was_missing"] = merged["dcoilwtico"].isna().astype("int8")

    # Forward-fill causally; backfill only leading NaNs at the series start.
    merged["dcoilwtico"] = merged["dcoilwtico"].ffill().bfill()
    return merged


def clean_holidays(holidays: pd.DataFrame) -> pd.DataFrame:
    """Filter transferred holidays and aggregate to exactly one row per date."""
    df = holidays.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    for col in ("type", "locale", "locale_name", "description"):
        df[col] = df[col].astype(str).str.strip()
    df["transferred"] = df["transferred"].astype(bool)

    # Transferred holidays were legally moved to a 'Transfer' row on another date.
    active = df.loc[~df["transferred"]].copy()

    # Work Day rows represent makeup Saturday workdays rather than store holidays.
    active["is_work_day_flag"] = (active["type"] == "Work Day").astype("int8")
    active["is_national_flag"] = (
        (active["locale"] == "National") & (active["type"] != "Work Day")
    ).astype("int8")
    active["is_regional_flag"] = (
        (active["locale"] == "Regional") & (active["type"] != "Work Day")
    ).astype("int8")
    active["is_local_flag"] = (
        (active["locale"] == "Local") & (active["type"] != "Work Day")
    ).astype("int8")
    active["is_event_flag"] = (active["type"] == "Event").astype("int8")
    active["is_holiday_flag"] = (
        active["type"].isin(["Holiday", "Transfer", "Bridge", "Additional"])
    ).astype("int8")

    daily = (
        active.groupby("date", as_index=False)
        .agg(
            holiday_event_count=("type", "size"),
            is_holiday=("is_holiday_flag", "max"),
            is_national_holiday=("is_national_flag", "max"),
            is_regional_holiday=("is_regional_flag", "max"),
            is_local_holiday=("is_local_flag", "max"),
            is_event=("is_event_flag", "max"),
            is_work_day=("is_work_day_flag", "max"),
            holiday_descriptions=("description", lambda s: " | ".join(dict.fromkeys(s))),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    return daily


def clean_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """Parse dates and validate key uniqueness and non-negative counts."""
    df = transactions.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df = df.drop_duplicates(subset=["date", "store_nbr"], keep="last")
    if (df["transactions"] < 0).any():
        raise ValueError("Negative transaction counts detected in transactions.csv")
    df["store_nbr"] = df["store_nbr"].astype("int64")
    df["transactions"] = df["transactions"].astype("int64")
    return df.sort_values(["date", "store_nbr"]).reset_index(drop=True)


def validate_sales_frame(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Parse dates, strip family labels, remove exact duplicates, and validate values."""
    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], format="%Y-%m-%d")
    cleaned["family"] = cleaned["family"].astype(str).str.strip()
    cleaned["store_nbr"] = cleaned["store_nbr"].astype("int64")
    cleaned["onpromotion"] = cleaned["onpromotion"].astype("int64")

    before_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["date", "store_nbr", "family"], keep="last")
    dropped = before_rows - len(cleaned)
    if dropped > 0:
        logger.warning("Dropped %s duplicate (date, store_nbr, family) rows", dropped)

    if (cleaned["onpromotion"] < 0).any():
        raise ValueError("Negative onpromotion values detected")

    if is_train:
        cleaned["sales"] = cleaned["sales"].astype("float64")
        if (cleaned["sales"] < 0).any():
            raise ValueError("Negative sales values detected in train.csv")

    return cleaned.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)


def build_daily_sales(
    train_clean: pd.DataFrame,
    oil_clean: pd.DataFrame,
    holidays_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate granular store-family sales to continuous total daily sales.

    Missing calendar days (specifically Dec 25 each year when stores closed) are
    explicitly reindexed with 0.0 total_sales and ``is_closed_day = 1`` so the
    resulting daily series has an unbroken ``D`` frequency.
    """
    store_daily = (
        train_clean.groupby(["date", "store_nbr"], as_index=False)["sales"]
        .sum()
        .assign(store_active=lambda d: (d["sales"] > 0).astype("int64"))
        .groupby("date", as_index=False)["store_active"]
        .sum()
        .rename(columns={"store_active": "active_stores"})
    )

    daily = (
        train_clean.groupby("date", as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            total_onpromotion=("onpromotion", "sum"),
            row_count=("sales", "size"),
            zero_sales_rows=("sales", lambda s: int((s == 0).sum())),
        )
        .merge(store_daily, on="date", how="left")
    )

    full_calendar = pd.DataFrame(
        {"date": pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")}
    )
    daily = full_calendar.merge(daily, on="date", how="left")
    daily["is_closed_day"] = daily["row_count"].isna().astype("int8")

    daily["total_sales"] = daily["total_sales"].fillna(0.0).astype("float64")
    for int_col in ("total_onpromotion", "row_count", "zero_sales_rows", "active_stores"):
        daily[int_col] = daily[int_col].fillna(0).astype("int64")

    daily = _attach_calendar_context(daily, oil_clean, holidays_daily)
    return daily.sort_values("date").reset_index(drop=True)


def build_test_daily_exog(
    test_clean: pd.DataFrame,
    oil_clean: pd.DataFrame,
    holidays_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate future test.csv exogenous features (promotions, oil, holidays) by date."""
    daily = (
        test_clean.groupby("date", as_index=False)
        .agg(
            total_onpromotion=("onpromotion", "sum"),
            row_count=("onpromotion", "size"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily["is_closed_day"] = 0
    return _attach_calendar_context(daily, oil_clean, holidays_daily)


def _attach_calendar_context(
    daily_df: pd.DataFrame,
    oil_clean: pd.DataFrame,
    holidays_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Merge 1:1 daily oil prices and deduplicated holiday flags onto a daily table."""
    merged = daily_df.merge(
        oil_clean[["date", "dcoilwtico", "oil_was_missing"]],
        on="date",
        how="left",
    ).merge(holidays_daily, on="date", how="left")

    flag_cols = [
        "holiday_event_count",
        "is_holiday",
        "is_national_holiday",
        "is_regional_holiday",
        "is_local_holiday",
        "is_event",
        "is_work_day",
    ]
    for col in flag_cols:
        merged[col] = merged[col].fillna(0).astype("int8")
    merged["holiday_descriptions"] = merged["holiday_descriptions"].fillna("None")
    return merged


def build_eda_aggregates(
    train_clean: pd.DataFrame,
    stores_clean: pd.DataFrame,
    transactions_clean: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Create compact pre-aggregated tables for fast EDA and dashboard rendering."""
    store_daily = (
        train_clean.groupby(["date", "store_nbr"], as_index=False)
        .agg(sales=("sales", "sum"), onpromotion=("onpromotion", "sum"))
        .merge(stores_clean, on="store_nbr", how="left")
        .merge(transactions_clean, on=["date", "store_nbr"], how="left")
    )
    store_daily["transactions_missing"] = store_daily["transactions"].isna().astype("int8")
    store_daily["transactions"] = store_daily["transactions"].fillna(0).astype("int64")

    family_daily = (
        train_clean.groupby(["date", "family"], as_index=False)
        .agg(sales=("sales", "sum"), onpromotion=("onpromotion", "sum"))
    )

    store_family_summary = (
        train_clean.groupby(["store_nbr", "family"], as_index=False)
        .agg(
            total_sales=("sales", "sum"),
            mean_sales=("sales", "mean"),
            total_onpromotion=("onpromotion", "sum"),
            zero_days=("sales", lambda s: int((s == 0).sum())),
            total_days=("sales", "size"),
        )
        .merge(stores_clean, on="store_nbr", how="left")
    )

    return {
        "store_daily_sales": store_daily,
        "family_daily_sales": family_daily,
        "store_family_summary": store_family_summary,
    }


def run_preprocessing_pipeline(settings_path: Path | None = None) -> dict[str, Path]:
    """Execute the full Stage 3 preprocessing pipeline and write processed artifacts."""
    settings = load_settings(settings_path)
    raw_dir: Path = settings["resolved_paths"]["raw_data_dir"]
    processed_dir: Path = settings["resolved_paths"]["processed_data_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_datasets(raw_dir, settings["dataset"]["files"])

    train_clean = validate_sales_frame(raw["train"], is_train=True)
    test_clean = validate_sales_frame(raw["test"], is_train=False)
    stores_clean = clean_stores(raw["stores"])
    transactions_clean = clean_transactions(raw["transactions"])

    cal_start = min(train_clean["date"].min(), pd.to_datetime(raw["oil"]["date"]).min())
    cal_end = max(test_clean["date"].max(), pd.to_datetime(raw["oil"]["date"]).max())
    oil_clean = clean_oil(raw["oil"], start_date=cal_start, end_date=cal_end)
    holidays_daily = clean_holidays(raw["holidays"])

    daily_sales = build_daily_sales(train_clean, oil_clean, holidays_daily)
    test_daily_exog = build_test_daily_exog(test_clean, oil_clean, holidays_daily)
    eda_aggs = build_eda_aggregates(train_clean, stores_clean, transactions_clean)

    outputs: dict[str, Path] = {}

    csv_artifacts = {
        "daily_sales": (daily_sales, processed_dir / "daily_sales.csv"),
        "test_daily_exog": (test_daily_exog, processed_dir / "test_daily_exog.csv"),
        "stores_clean": (stores_clean, processed_dir / "stores_clean.csv"),
        "oil_clean": (oil_clean, processed_dir / "oil_clean.csv"),
        "holidays_daily": (holidays_daily, processed_dir / "holidays_daily.csv"),
    }
    for name, (df, out_path) in csv_artifacts.items():
        df.to_csv(out_path, index=False)
        outputs[name] = out_path

    for name, df in eda_aggs.items():
        out_path = processed_dir / f"{name}.parquet"
        df.to_parquet(out_path, index=False)
        outputs[name] = out_path

    logger.info("Preprocessing complete. Saved %s artifacts to %s", len(outputs), processed_dir)
    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    saved = run_preprocessing_pipeline()
    for artifact, path in saved.items():
        print(f"{artifact}: {path}")
