# Data Quality Report — Store Sales Dataset

> **Stage:** 2 (Dataset Acquisition & Initial Inspection)  
> **Scope:** Read-only diagnostic audit of `data/raw/*.csv`. No cleaning or modification has been performed yet.

---

## 1. Missing Values & Completeness Summary

| Dataset | Column-level `NaN`s | Calendar / Key Gaps |
| :--- | :--- | :--- |
| `train.csv` | **0** `NaN`s across all 6 columns | **4 missing calendar dates** (`2013-12-25`, `2014-12-25`, `2015-12-25`, `2016-12-25`) out of `1,688` calendar days (`2013-01-01` to `2017-08-15`) |
| `test.csv` | **0** `NaN`s across all 5 columns | `0` missing dates (`16` consecutive days: `2017-08-16` to `2017-08-31`) |
| `stores.csv` | **0** `NaN`s across all 5 columns | `0` missing `store_nbr` IDs (`1–54` complete) |
| `oil.csv` | **`43` `NaN`s** in `dcoilwtico` (`3.5304%`) — `40` on `train` dates, `0` on `test` dates | **`486` missing calendar dates** out of `1,704` days (`2013-01-01` to `2017-08-31`), largely weekends/non-trading days (`481` `train` dates and `4` `test` dates have no row in `oil.csv`) |
| `holidays_events.csv` | **0** `NaN`s across all 6 columns | Event-only sparse calendar (`312` unique dates in `2012-03-02` to `2017-12-26`) |
| `transactions.csv` | **0** `NaN`s across all 3 columns | **`7,448` `(date, store_nbr)` pairs** present in `train.csv` (`90,936` pairs) are absent from `transactions.csv` (`83,488` rows). Also missing `2016-01-01` and `2016-01-03` completely (`1,682` dates vs `1,684` in `train`) |

---

## 2. Duplicate Rows & Key Integrity Risks

* **Exact row duplicates:** `0` across all 6 files (`train`, `test`, `stores`, `oil`, `holidays_events`, `transactions`).
* **Primary/Natural key duplicates:** `0` in `train`, `test`, `stores`, `oil`, and `transactions`.
* **Non-unique join key in `holidays_events.csv` (CRITICAL):**
  * `holidays_events.csv` has `350` rows over `312` unique dates — **`31` dates appear multiple times** (`38` extra rows).
  * **Risk:** A naive `df.merge(holidays, on="date", how="left")` will **duplicate daily rows** and inflate aggregate sales totals if not aggregated/deduplicated to one row per date first!
* **`transferred == True` rows in `holidays_events.csv`:**
  * `12` rows have `transferred = True`, meaning the holiday was legally observed on a later `Transfer` row rather than the original date. Treating `transferred == True` rows as active holidays without filtering will mislabel normal workdays as holidays.

---

## 3. Structural & Domain Inconsistencies

1. **Christmas Day Closure Gaps (`train.csv`):**
   * `2013-12-25`, `2014-12-25`, `2015-12-25`, and `2016-12-25` are completely omitted from `train.csv`.
   * **Impact on Time Series:** Aggregating `train.csv` by `date` yields `1,684` rows instead of a regular `1,688`-day `D` frequency index. Classical models (ARIMA/SARIMA) and lag features (`lag_1`, `lag_7`, rolling windows) will misalign across December 24 → December 26 unless the calendar is explicitly reindexed to daily frequency (e.g., filling Dec 25 closed days with `0.0`).
2. **Staggered Store Openings (`31.30%` Zero Sales):**
   * `train.csv` contains all `54` stores from `2013-01-01`, even though **8 stores** recorded zero sales until later opening dates:
     * Store `36` (`2013-05-09`), `53` (`2014-05-29`), `20` (`2015-02-13`), `29` (`2015-03-20`), `21` (`2015-07-24`), `42` (`2015-08-21`), `22` (`2015-10-09`), and `52` (`2017-04-20`).
   * **Impact:** Part of the multi-year upward trend in total aggregate daily sales comes from store network expansion (46 active stores in early 2013 → 54 by mid-2017), not just same-store growth.
3. **Unmatched `transactions.csv` Records with Positive Sales:**
   * Of the `7,448` `(date, store_nbr)` pairs missing in `transactions.csv`, `7,330` correspond to store-days with `total_sales == 0` (store closed or not yet open), which is expected.
   * However, **`118` store-days have `sales > 0` in `train.csv` while missing a `transactions` entry** (including `2016-01-01` and `2016-01-03` across active stores).
4. **External Shock Outlier (April 2016 Earthquake):**
   * On `2016-04-16`, `holidays_events.csv` logs `Terremoto Manabi` followed by 30 consecutive daily event rows (`+1` to `+30`). Aggregate daily sales surged to `1,271,834` (`2016-04-17`) and `1,345,921` (`2016-04-18`) — roughly double typical levels — which can distort trend/variance estimates if unflagged.
5. **New Year's Day Near-Zero Drops:**
   * Every `January 1` (`2013–2017`) drops by ~98% compared to surrounding days (`2,512` to `16,433` vs `~637k` overall mean) because nearly all stores close except a few (e.g. Store 25).
6. **Data Type Parsing Needed:**
   * `date` is stored as `object` (string) in all 5 time-indexed CSVs (`train`, `test`, `oil`, `holidays_events`, `transactions`) and must be parsed to `datetime64[ns]` in Stage 3.
   * `sales` contains both integer unit counts (`84.60%`) and decimal weights (`15.40%`); float precision must be preserved.

---

## 4. Recommended Actions for Stage 3 (Preprocessing)

1. Parse `date` to `datetime64[ns]` and sort chronologically across all tables.
2. Build the **aggregate daily total sales series** (`date` → sum of `sales` and sum of `onpromotion`), reindex onto a complete daily calendar (`2013-01-01` to `2017-08-15`, `1,688` days), and explicitly handle the 4 closed Christmas days (`0.0` sales + closed indicator) so daily frequency is unbroken.
3. Reindex `oil.csv` onto the full `2013-01-01` to `2017-08-31` daily calendar and impute market-closed days / `NaN`s without lookahead leakage (e.g. forward-fill with initial backfill only for `2013-01-01`, or causal interpolation/ffill documented carefully).
4. Aggregate `holidays_events.csv` to **1 row per date** (excluding `transferred == True` rows, and separating `National` vs `Local`/`Regional` counts or active holiday flags) before any merge to prevent row multiplication.
5. Keep `transactions.csv` for historical EDA only (or strictly lagged) since it has no rows in the `test.csv` horizon.
6. Preserve `data/raw/*.csv` untouched and save cleaned outputs into `data/processed/`.
