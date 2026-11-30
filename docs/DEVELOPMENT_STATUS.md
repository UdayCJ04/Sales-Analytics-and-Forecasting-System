# Development Status — Sales Forecasting & Analytics System

> **Active Branch:** `generalize`  
> **Latest Focus:** Column Mapping, Dataset Validation & Forecast Eligibility Hardening

---

## 1. Changes Implemented

### Date & Target Column Detection (`src/data/generic_ingestion.py`)
* Added `_parse_date_series()` to validate date parsing across the entire column while explicitly rejecting numeric, boolean, and plain numeric-string columns (preventing pandas from interpreting integer columns such as `Maids_Room` or IDs as nanosecond timestamps since `1970-01-01`).
* Added `detect_column_candidates()` to profile every column across the full DataFrame:
  * Filters **Date** options to genuinely parseable calendar date columns (`>= 75%` valid dates).
  * Prioritizes continuous numeric columns for **Target** without hardcoding column names like `Price`, `Sales`, or `Revenue`.
  * Identifies binary (`2` unique values) and low-cardinality (`<= 5` unique values on `>= 20` rows) numeric targets with explicit warnings.
  * Prioritizes discrete/categorical columns for optional **Category / Product** and **Store / Location** selectors without assuming every location is a physical retail store.

### Explicit Validation States & Duplicate / Frequency Diagnostics (`src/data/generic_ingestion.py`, `src/forecasting/validation.py`)
* Added explicit `ValidationState` (`"Valid"`, `"Warning"`, `"Invalid"`) to both `ValidationReport` (`validation_state`) and `SuitabilityReport` (`suitability_state`).
* Rejects completely empty, non-numeric, or constant targets (`Invalid`).
* Distinguishes duplicate `(date, [category], [store])` combinations (`duplicate_key_rows`) from legitimate multi-observation dates across distinct categories or locations (`multi_obs_same_date_distinct_keys`).
* Explicitly detects `"Sub-daily"` intervals in addition to `"D"`, `"W"`, `"M"`, and `"Irregular"` without forcing daily frequency or silently filling gaps.
* Blocks forecasting whenever no valid date column exists, no valid numeric target exists, fewer than `8` unique periods are present, frequency is sub-daily/irregular, target is constant, or unfilled gaps exceed `20%`.

### Streamlit Interface & Stale-State Prevention (`dashboard/generic_mode.py`)
* Restricts the Date dropdown to `candidates.date_columns`; displays `"No valid date column found."` and blocks preparation/forecasting when none exist (e.g., cross-sectional tabular datasets such as House Prices).
* Displays explicit `"Valid"` / `"Warning"` / `"Invalid"` status banners and prevents warnings from appearing as clean validation.
* Immediately clears `prepared` and `forecast_result` whenever the uploaded file, column mapping, preparation options, horizon, or primary metric changes, preventing stale or cross-dataset forecasts.

---

## 2. Files Modified / Added

* [generic_ingestion.py](file:///c:/Users/udayj/Documents/Project/src/data/generic_ingestion.py)
* [validation.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/validation.py)
* [generic_mode.py](file:///c:/Users/udayj/Documents/Project/dashboard/generic_mode.py)
* [test_generic_ingestion.py](file:///c:/Users/udayj/Documents/Project/tests/test_generic_ingestion.py)
* [test_forecast_validation.py](file:///c:/Users/udayj/Documents/Project/tests/test_forecast_validation.py)
* [test_forecast_engine.py](file:///c:/Users/udayj/Documents/Project/tests/test_forecast_engine.py)
* [test_dashboard.py](file:///c:/Users/udayj/Documents/Project/tests/test_dashboard.py)
* [DEVELOPMENT_STATUS.md](file:///c:/Users/udayj/Documents/Project/docs/DEVELOPMENT_STATUS.md)

---

## 3. Automated Test Summary

* **Command:** `.venv\Scripts\pytest.exe -v`
* **Result:** **`45 passed in 31.15s`** (`0` failures; `102` non-failing third-party warnings from `statsmodels` rank-deficiency/log checks and `pandas` `resample` `Timedelta` deprecation).
* **Added coverage:** valid time-series CSV, CSV without a date column (House Prices scenario), invalid/numeric date column rejection, non-numeric target rejection, constant target rejection, binary target warning, duplicate `(date, location)` vs. distinct locations, missing time periods, insufficient unique periods (`2` periods), mapping changes after forecasting, Kaggle Demo ↔ Upload switching, and target scale verification.

---

## 4. Known Limitations & Remaining Issues

* **Sub-daily & irregular series:** Intentionally blocked from forecasting (`SuitabilityReport.is_suitable = False`); users must aggregate sub-daily timestamps to daily or weekly granularity before forecasting.
* **Compact `YYYYMMDD` integer dates:** Pure integer columns (such as `20240101` without separators) are treated as numeric rather than dates to avoid false-positive epoch parsing of numeric IDs/counts; string formatting such as `2024-01-01` is recommended.
* **Session-only persistence:** Uploaded datasets and forecasts remain in browser session memory and reset on page refresh or server restart.
