# Dataset Overview — Store Sales (Time Series Forecasting)

> **Stage:** 2 (Dataset Acquisition & Initial Inspection)  
> **Source:** Kaggle Competition — *Store Sales - Time Series Forecasting* (Corporación Favorita, Ecuador)  
> **Raw Location:** `data/raw/` (all original CSV files remain unmodified)

---

## 1. File Inventory

All 6 expected CSV files (plus Kaggle's `sample_submission.csv`) are present in `data/raw/`:

| File | Size (MB) | Rows | Columns | Purpose |
| :--- | ---: | ---: | ---: | :--- |
| `train.csv` | 116.158 | 3,000,888 | 6 | Historical daily unit/dollar sales and promotion counts by store and product family |
| `test.csv` | 0.975 | 28,512 | 5 | Future 16-day evaluation grid (`id`, `date`, `store_nbr`, `family`, `onpromotion`) without `sales` |
| `stores.csv` | 0.001 | 54 | 5 | Store metadata (city, state, store format type, cluster) |
| `oil.csv` | 0.020 | 1,218 | 2 | Daily WTI crude oil prices (`dcoilwtico`) — macroeconomic context for oil-dependent Ecuador |
| `holidays_events.csv` | 0.021 | 350 | 6 | National, regional, and local holidays, bridge days, transfers, work days, and special events |
| `transactions.csv` | 1.481 | 83,488 | 3 | Daily customer transaction counts per active store |
| `sample_submission.csv` | — | 28,512 | 2 | Competition submission template (`id`, `sales`) matching `test.csv` |

---

## 2. Schema & Summary per Dataset

### 2.1 `train.csv`
* **Date range:** `2013-01-01` to `2017-08-15` (`1,684` unique dates across `1,688` calendar days; missing Dec 25 in 2013, 2014, 2015, and 2016).
* **Grid structure:** Exactly `1,782` rows per date (`54 stores × 33 families`).

| Column | Dtype | Nulls | Description & Stats |
| :--- | :--- | ---: | :--- |
| `id` | `int64` | 0 | Unique row identifier (`0` to `3,000,887`) |
| `date` | `object` | 0 | Observation date (`YYYY-MM-DD`, needs datetime parsing in Stage 3) |
| `store_nbr` | `int64` | 0 | Store ID (`1` to `54`) |
| `family` | `object` | 0 | Product category (`33` unique families, `90,936` rows each) |
| `sales` | `float64` | 0 | Target variable; `mean=357.78`, `median=11.00`, `std=1,102.00`, `min=0.0`, `max=124,717.0` |
| `onpromotion` | `int64` | 0 | Count of items on promotion in that store-family-date (`mean=2.60`, `median=0`, `max=741`) |

### 2.2 `test.csv`
* **Date range:** `2017-08-16` to `2017-08-31` (`16` consecutive calendar days; `0` overlap with `train.csv`, starting 1 day after `train.csv` ends).
* **Grid structure:** Exactly `1,782` rows per date (`54 stores × 33 families`).
* **Columns:** Same as `train.csv` except `sales` is omitted (`id` runs `3,000,888` to `3,029,399`; `onpromotion` ranges `0` to `646`, `mean=6.97`).

### 2.3 `stores.csv`
* **Rows:** `54` stores (`store_nbr` `1` to `54`), `0` nulls.

| Column | Dtype | Unique Values | Details |
| :--- | :--- | ---: | :--- |
| `store_nbr` | `int64` | 54 | Primary key (`1` to `54`) |
| `city` | `object` | 22 | Top cities: Quito (18), Guayaquil (8), Cuenca (3), Santo Domingo (3) |
| `state` | `object` | 16 | Top states: Pichincha (19), Guayas (11), Azuay/Manabi/Santo Domingo de los Tsachilas (3 each) |
| `type` | `object` | 5 | Store format: D (18), C (15), A (9), B (8), E (4) |
| `cluster` | `int64` | 17 | Store similarity grouping (`1` to `17`) |

### 2.4 `oil.csv`
* **Date range:** `2013-01-01` to `2017-08-31` (`1,218` rows across `1,704` calendar days; `486` calendar days absent — primarily weekends).

| Column | Dtype | Nulls | Details |
| :--- | :--- | ---: | :--- |
| `date` | `object` | 0 | Trading day (`YYYY-MM-DD`) |
| `dcoilwtico` | `float64` | 43 (3.53%) | Daily WTI oil price (`min=26.19`, `median=53.19`, `mean=67.71`, `max=110.62`) |

### 2.5 `holidays_events.csv`
* **Date range:** `2012-03-02` to `2017-12-26` (`350` rows across `312` unique dates; `252` dates fall in `train` range, `1` in `test` range).

| Column | Dtype | Unique Values | Details |
| :--- | :--- | ---: | :--- |
| `date` | `object` | 312 | Calendar date (multiple events can share one date) |
| `type` | `object` | 6 | `Holiday` (221), `Event` (56), `Additional` (51), `Transfer` (12), `Bridge` (5), `Work Day` (5) |
| `locale` | `object` | 3 | `National` (174), `Local` (152), `Regional` (24) |
| `locale_name` | `object` | 24 | `"Ecuador"`, a city matching `stores.city`, or a state matching `stores.state` |
| `description` | `object` | 103 | Event/holiday label (e.g., `Carnaval`, `Navidad`, `Terremoto Manabi`) |
| `transferred` | `bool` | 2 | `False` (338), `True` (12 — original date was moved to a `Transfer` row) |

### 2.6 `transactions.csv`
* **Date range:** `2013-01-01` to `2017-08-15` (`1,682` unique dates; `83,488` rows vs `90,936` store-days in `train.csv`; no rows exist for `test.csv` dates).

| Column | Dtype | Nulls | Details |
| :--- | :--- | ---: | :--- |
| `date` | `object` | 0 | Transaction date |
| `store_nbr` | `int64` | 0 | Store ID (`1` to `54`) |
| `transactions` | `int64` | 0 | Total customer receipts (`min=5`, `median=1,393`, `mean=1,694.60`, `max=8,359`) |

---

## 3. Dataset Relationships & Key Integrity

```text
  stores.csv (store_nbr [PK])
       ▲
       │ M:1 (store_nbr)
  train.csv / test.csv  (id [PK], (date, store_nbr, family) [composite natural key])
       │
       ├──▶ oil.csv (date [PK], left join on date; weekends & 43 NaNs missing)
       ├──▶ holidays_events.csv (date [non-unique!], many-to-many unless aggregated/filtered)
       └──▶ transactions.csv ((date, store_nbr) [PK], historical-only — unavailable in test)
```

Verified integrity checks:
* **Uniqueness:** Zero duplicate primary or composite keys in `train` (`id` and `(date, store_nbr, family)`), `test`, `stores` (`store_nbr`), `oil` (`date`), and `transactions` (`(date, store_nbr)`).
* **Referential match:** All `store_nbr` values (`1–54`) and all `33` product `family` labels match 100% across `train`, `test`, and `stores`.
* **Holiday locale match:** Every `Local` `locale_name` exists in `stores.city` and every `Regional` `locale_name` exists in `stores.state`.
* **Forecasting constraint on `transactions.csv`:** `transactions` has 0 rows during the `test.csv` horizon (`2017-08-16` to `2017-08-31`), so raw contemporaneous `transactions` cannot be used directly as a future predictor without forecasting it separately or lagging it strictly past the horizon.

---

## 4. Target Variable (`sales`) & Daily Aggregate Findings

Our initial modeling target is **total daily sales across all 54 stores**:

* **Granular row-level `sales` (`3,000,888` rows):**
  * **Sum:** `1,073,644,952.20` | **Mean:** `357.78` | **Median:** `11.00` | **Min:** `0.0` | **Max:** `124,717.0`
  * **Zero/Negative values:** `939,130` exact zeros (`31.30%`), `0` negative rows, `2,061,758` positive rows (`68.70%`).
  * **Value precision:** `84.60%` integer values (unit counts) and `15.40%` fractional values (items sold by weight, e.g. `PRODUCE`, `MEATS`, `POULTRY`).
  * **Heavy right skew:** `skewness = 7.36`, `kurtosis = 154.56`.
* **Aggregate daily sales across all stores (`1,684` observed days):**
  * **Mean:** `637,556.38` | **Median:** `632,188.90` | **Std:** `234,410.22` | **Min:** `2,511.62` | **Max:** `1,463,084.0`
  * **Strong upward trend across years (mean daily total sales):**
    * `2013`: `385,767` → `2014`: `575,479` → `2015`: `661,759` → `2016`: `790,834` → `2017 (through Aug 15)`: `855,582`.
    * *(Driven both by organic/economic growth and by 8 new stores opening between May 2013 and April 2017.)*
  * **Clear weekly seasonality:** Weekends peak sharply — **Sunday** (`825,218` mean) and **Saturday** (`772,206` mean) vs **Thursday** (`505,269` mean) and **Tuesday** (`569,926` mean).
  * **Monthly seasonality:** **December** has the highest mean daily sales (`808,565`), while **February** has the lowest (`571,895`).
  * **Extreme anomalies:**
    * Lowest days: **Jan 1** across all 5 years (`2,512` to `16,433`) when almost all stores are closed (`~1,732–1,765` of `1,782` series are `0`).
    * Spike anomalies: **April 17–18, 2016** (`1,271,834` and `1,345,921`) immediately following the `2016-04-16` `Terremoto Manabi` earthquake (emergency supply buying).
