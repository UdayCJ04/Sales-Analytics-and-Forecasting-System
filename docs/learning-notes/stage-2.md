# Learning Notes — Stage 2: Dataset Acquisition & Initial Inspection

---

## 1. What Stage 2 Does

Stage 2 verifies that all raw CSV files from the Kaggle *Store Sales - Time Series Forecasting* dataset are present in `data/raw/`, profiles every column, checks primary/foreign keys across tables, and inspects our forecasting target (`sales`) both at row level and aggregated to **total daily sales across all stores**.

---

## 2. Why This Stage Is Required

Jumping straight into cleaning or modeling without inspecting raw data leads to silent bugs in time-series projects:
* **Row duplication during merges:** Discovering *now* that `holidays_events.csv` has multiple events on `31` dates prevents accidentally doubling daily sales during a merge later.
* **Broken time-series frequency:** Discovering *now* that `train.csv` omits Christmas Day (`Dec 25`) each year prevents ARIMA/SARIMA and `lag_7` calculations from silently shifting by a day across year-end.
* **Future-data unavailability:** Discovering *now* that `transactions.csv` stops on `2017-08-15` prevents building a model that relies on same-day `transactions` it won't have at forecast time.

---

## 3. Libraries & Tools Used

* **`pandas`**: Reading CSVs (`pd.read_csv`), inspecting schemas/nulls/duplicates (`.info`, `.isna()`, `.duplicated()`, `.describe()`), date-range checking (`pd.to_datetime`, `pd.date_range`), and aggregating (`groupby`).
* **`pyyaml`**: Reading `config/settings.yaml` so file paths stay centralized and relative rather than hardcoded.

---

## 4. Important Functions & Concepts Applied

* **`pd.date_range(min_date, max_date, freq="D").difference(unique_dates)`**: Compares actual observed dates against a continuous daily calendar. This immediately revealed the 4 missing Christmas dates in `train.csv` and the 486 non-trading days in `oil.csv`.
* **`df.duplicated(subset=[...]).sum()`**: Tests whether candidate primary keys (`id`, `(date, store_nbr, family)`, `(date, store_nbr)`, `date`) are truly unique before joining tables.
* **Set differences (`set_a - set_b`)**: Verifies referential integrity (e.g., confirming all `store_nbr` values in `train` exist in `stores`, and checking how many `(date, store_nbr)` pairs in `train` are missing from `transactions`).

---

## 5. How Data Flows & Relates Across Files

1. **`train.csv` (`3,000,888` rows)** is the core fact table at `(date, store_nbr, family)` grain: `1,684` dates × `54` stores × `33` families.
2. **Lookup / context tables** attach to it:
   * `stores.csv` joins on `store_nbr` (`54` rows, 1:1 per store).
   * `oil.csv` joins on `date` (`1,218` rows; needs daily reindexing & imputation in Stage 3).
   * `holidays_events.csv` joins on `date` (`350` rows over `312` dates; must be aggregated to 1 row per date first, and `transferred == True` handled carefully).
   * `transactions.csv` joins on `(date, store_nbr)` (`83,488` rows; historical only — absent in `test.csv`).
3. **Target aggregation (`total daily sales`)**: Summing `sales` across all `1,782` store-family rows per date reduces `3,000,888` granular rows to a **`1,684`-day** univariate/multivariate daily series (`mean = 637,556`, `min = 2,512`, `max = 1,463,084`).

---

## 6. Key Outputs & What They Mean

* **`31.30%` zero values in `train.csv` `sales`:** Normal for retail data at store × family grain — some stores didn't open until 2014–2017, some stores close on Jan 1, and niche categories (e.g., `BOOKS`, `BABY CARE`) don't sell every day in every store.
* **Strong weekly seasonality:** Sunday (`825k` average) and Saturday (`772k`) are roughly 50–63% higher than Thursday (`505k`). Any daily forecasting model (SARIMA with period `7`, or XGBoost with `day_of_week` & `lag_7`) must capture this 7-day cycle.
* **Non-stationarity (upward trend):** Mean daily sales rose from `386k` (2013) to `856k` (2017). ARIMA/SARIMA will require differencing (`d >= 1`) or trend modeling, and tree models like XGBoost cannot extrapolate an upward trend beyond training range without careful handling (e.g., differencing, rolling baselines, or trend features — revisited in Stages 5–7).

---

## 7. Common Pitfalls & How to Debug Them

| Pitfall | Symptom | How to Catch / Debug |
| :--- | :--- | :--- |
| Merging directly with `holidays_events.csv` | Total daily sales suddenly jump on certain holidays | Compare `len(df)` before and after `merge()`, or check `holidays["date"].duplicated().sum()`. |
| Assuming daily rows = continuous calendar | `lag_7` shifts to 8 days ago across Christmas | Check `pd.date_range(start, end, freq="D").difference(df["date"])`. |
| Using `oil.csv` without handling `2013-01-01` `NaN` | First row stays `NaN` after forward-fill (`ffill`) | Inspect `oil.head()` — `2013-01-01` is `NaN`, so `ffill()` alone leaves day 1 missing unless backfilled at the start only. |
| Using `transactions` as a model feature for future forecasts | Pipeline crashes or receives all `NaN`s on `test.csv` | Check key overlap between `test` and `transactions` (`0` rows). |
