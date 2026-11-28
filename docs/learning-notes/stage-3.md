# Learning Notes — Stage 3: Data Loading & Preprocessing

---

## 1. What the Module Does

`src/data/preprocessing.py` (supported by `src/utils/config.py`) loads all 6 raw CSV files from `data/raw/`, validates schemas and data types, handles missing values and calendar gaps without lookahead leakage, deduplicates holiday events to 1 row per date, aggregates granular store-family sales into a continuous **1,688-day total daily sales** table (`data/processed/daily_sales.csv`), and builds compact `.parquet` aggregate tables for fast EDA and dashboard loading.

---

## 2. Why It Is Required

* **Raw data stays immutable:** Downstream modules read from `data/processed/` instead of repeatedly parsing 3,000,888 rows of `train.csv` (116 MB).
* **Continuous daily index:** Time-series models (ARIMA, SARIMA) and lag features (`lag_1`, `lag_7`) require evenly spaced daily dates. Explicitly reindexing the 4 missing Christmas days (`2013–2016`) as `0.0` with `is_closed_day = 1` keeps the calendar unbroken.
* **Leak-free oil & holiday alignment:** Forward-filling `oil.csv` guarantees day *t* never uses future market prices, while deduplicating `holidays_events.csv` prevents row multiplication during merges.

---

## 3. Libraries & Key Functions

* **`pandas`**: `pd.read_csv`, `pd.to_datetime`, `pd.date_range`, `.groupby().agg()`, `.merge(..., how="left")`, `.ffill()`, `.to_parquet()`.
* **`pyyaml`**: `yaml.safe_load` in `src/utils/config.py` resolves all paths relative to the repository root (`Path(__file__).resolve().parent.parent.parent`).
* **Key functions in `src/data/preprocessing.py`:**
  * `clean_oil(oil, start_date, end_date)` — daily reindexing + causal forward-fill (`bfill()` only for leading `2013-01-01` `NaN`).
  * `clean_holidays(holidays)` — excludes `transferred == True` rows, separates `Work Day` from holidays, aggregates multiple events per date into binary flags (`is_holiday`, `is_national_holiday`, `is_event`, etc.).
  * `build_daily_sales(train_clean, oil_clean, holidays_daily)` — sums `sales` and `onpromotion` per date, counts `active_stores`, reindexes to 1,688 days, and attaches oil/holiday context.
  * `build_eda_aggregates(...)` — writes `store_daily_sales.parquet`, `family_daily_sales.parquet`, and `store_family_summary.parquet`.

---

## 4. Data Flow & Outputs

```text
data/raw/*.csv ──▶ validate & clean ──▶ data/processed/daily_sales.csv (1,688 rows)
                                    ├──▶ data/processed/test_daily_exog.csv (16 rows)
                                    ├──▶ data/processed/oil_clean.csv (1,704 rows)
                                    ├──▶ data/processed/holidays_daily.csv (301 active dates)
                                    └──▶ data/processed/*_{sales,summary}.parquet
```

---

## 5. Common Errors & Debugging

* **`FileNotFoundError` when running from another working directory:** Always load paths via `src.utils.config.load_settings()`, which anchors to `get_project_root()`.
* **Row count explosion after merging holidays:** Verify `holidays_daily["date"].is_unique` (`True`).
* **Unexpected `NaN`s in `total_sales` after reindexing:** Check `is_closed_day == 1` — those 4 rows correspond to Dec 25 store closures (`0.0` filled).
