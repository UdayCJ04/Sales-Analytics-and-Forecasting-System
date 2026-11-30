# Sales Forecasting & Analytics System

An end-to-end, dual-mode retail analytics and time-series forecasting application built with Python, Statsmodels, XGBoost, Plotly, and Streamlit.

---

## 1. Problem Statement

Retailers and analysts frequently need both:
1. A reproducible benchmarking pipeline to evaluate statistical and machine learning models on multi-year store-level retail data without data leakage.
2. A self-service analytics and forecasting workspace where arbitrary sales CSV files can be validated, cleaned transparently, analyzed across categories and locations, and forecasted safely without silent assumptions or misleading metrics.

This project addresses both needs in one unified, modular Streamlit application.

---

## 2. Key Features

* **Dual Operating Modes**
  * **Kaggle Demo Mode:** Complete 5-page analytics, backtesting, and 30/60/90-day forecasting showcase built on the Kaggle *Store Sales - Time Series Forecasting* dataset (Corporación Favorita, Ecuador).
  * **Upload Your CSV Mode:** General-purpose, session-isolated ingestion, validation, analytics, adaptive forecasting, and export workflow for user-supplied CSV files.
* **Strict Data Validation & Smart Column Mapping**
  * Rejects numeric counters/IDs (e.g., room counts or integer codes) from being misclassified as calendar dates.
  * Emits explicit **Valid / Warning / Invalid** validation states, warns on binary or low-cardinality targets, distinguishes duplicate `(date, location)` records from legitimate multi-location records, and blocks forecasting on unsuitable datasets.
* **Advanced Business Analytics**
  * Readable KPI cards (`K`, `M`, `B` formatting with exact values in tooltips), growth & trend direction, rolling mean and rolling volatility, weekly/monthly/YoY seasonality (only when supported by history), category/location breakdowns with top/bottom contributors, and factual calculation-backed insights.
* **Adaptive Forecasting, Diagnostics & Export**
  * Evaluates eligible models (`Naive`, `Seasonal Naive`, `ARIMA`, `SARIMA`, `XGBoost`) using chronological expanding-window or holdout validation (`MAE`, `RMSE`, `WAPE`, zero-safe `MAPE`).
  * Surfaces forecast reliability tiers (`Strong`, `Limited`, `Insufficient`), residual diagnostics (actual vs. predicted, residuals over time, residual distribution), native 95% prediction intervals (for ARIMA/SARIMA only), and downloadable CSV/Markdown exports.

---

## 3. Application Visuals & Dashboard Pages

* **Kaggle Demo Mode (5 Pages):** *Overview*, *Sales Analysis*, *Forecasting*, *Model Comparison*, and *Business Insights*.
* **Upload Your CSV Mode:** *Raw Preview*, *Column Mapping*, *Validation & Preparation Controls*, *Trends*, *Seasonality*, *Categories*, *Locations*, *Forecasting & Export*, and *Standardized Data & Log*.
* **Appearance:** Supports native Streamlit **Light** and **Dark** themes with adaptive Plotly chart styling across both operating modes.
* Running the local EDA and evaluation scripts generates 7 diagnostic PNG figures under `reports/figures/` (`01_daily_sales_trend.png` through `07_model_test_comparison.png`).

### Dashboard Screenshots (To Capture Before Publishing)

Live UI screenshots have not yet been captured and committed to the repository. Once captured from `.venv\Scripts\streamlit.exe run dashboard/app.py`, save them under `docs/screenshots/` using the prepared relative paths below:

* `docs/screenshots/kaggle-demo-overview-light.png` — Kaggle Demo *Overview* page (Light theme)
* `docs/screenshots/generic-csv-analytics-light.png` — *Upload Your CSV* column mapping & business analytics tabs
* `docs/screenshots/generic-csv-forecasting-dark.png` — *Upload Your CSV* forecasting diagnostics & export view (Dark theme)

```markdown
<!-- Uncomment after capturing screenshots under docs/screenshots/
![Kaggle Demo Overview](docs/screenshots/kaggle-demo-overview-light.png)
![Generic CSV Analytics](docs/screenshots/generic-csv-analytics-light.png)
![Generic CSV Forecasting (Dark Mode)](docs/screenshots/generic-csv-forecasting-dark.png)
-->
```

---

## 4. Technology Stack

* **Language:** Python 3.12
* **Data & Numerics:** `pandas`, `numpy`, `pyarrow`, `pyyaml`
* **Time Series & ML:** `statsmodels` (`ARIMA`, `SARIMAX`, `seasonal_decompose`, `adfuller`, `kpss`), `xgboost`, `scikit-learn`
* **Visualization & UI:** `streamlit`, `plotly`, `matplotlib`, `seaborn`
* **Testing & Notebooks:** `pytest`, `streamlit.testing.v1.AppTest`, `jupyter`, `nbformat`

---

## 5. Architecture Overview

```text
├── .streamlit/config.toml              # Theme & server upload configuration
├── config/settings.yaml                # Relative paths and Kaggle forecasting settings
├── dashboard/
│   ├── app.py                          # Dual-mode Streamlit entrypoint (Kaggle + Upload)
│   └── generic_mode.py                 # Isolated CSV upload, analytics, and forecasting UI
├── src/
│   ├── data/
│   │   ├── preprocessing.py            # Kaggle ingestion, cleaning & parquet exports
│   │   └── generic_ingestion.py        # Generic CSV parsing, mapping, validation & isolation
│   ├── analysis/
│   │   ├── eda.py                      # Kaggle exploratory analytics
│   │   └── generic_analytics.py        # Generic KPIs, growth, seasonality, dimension trends
│   ├── features/
│   │   └── feature_engineering.py      # Leak-free shifted lag & rolling features (Kaggle)
│   ├── models/                         # Kaggle ARIMA, SARIMA & recursive XGBoost models
│   ├── forecasting/
│   │   ├── baselines.py                # Naive & Seasonal Naive baselines
│   │   ├── validation.py               # Suitability, chronological CV, metrics & reliability
│   │   ├── model_selection.py          # Eligibility rules & generic ARIMA/SARIMA/XGBoost
│   │   └── forecast_engine.py          # Orchestration, diagnostics & standardized exports
│   ├── evaluation/                     # Kaggle chronological metrics & model comparison
│   ├── visualization/plots.py          # Matplotlib/Seaborn figures & interactive Plotly charts
│   └── utils/                          # Config loader & KPI formatting helpers
├── docs/                               # Architecture, dataset audit, status & learning notes
├── notebooks/                          # Exploration, cleaning, EDA & experiment notebooks
└── tests/                              # Automated pytest suite
```

---

## 6. Kaggle Demo Mode & Benchmark Results

The Kaggle pipeline operates on `3,000,888` historical rows (`2013-01-01` to `2017-08-15`) across `54` stores and `33` product families, aggregated to a continuous `1,688`-day total daily sales series (`4` closed Dec 25 dates modeled as `0.0` sales).

* **Chronological Split:** Train `2013-01-01`–`2017-02-16` | Validation `2017-02-17`–`2017-05-17` | Holdout Test `2017-05-18`–`2017-08-15` (`90` days)
* **Observed Kaggle Holdout Metrics:**

| Model | 30d RMSE | 60d RMSE | 90d MAE | 90d RMSE | 90d MAPE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SARIMA `(2,1,2)(1,1,1,7)`** | 100,191.60 | **91,836.83** | **73,357.02** | **93,364.55** | **8.53%** |
| **XGBoost (Recursive)** | **90,784.32** | 94,619.67 | 80,472.97 | 94,892.25 | 9.14% |
| **ARIMA `(7,1,2)`** | 150,628.02 | 156,910.09 | 116,707.54 | 146,390.34 | 13.52% |

---

## 7. Generic CSV Workflow (`Upload Your CSV`)

1. **Upload & Preview:** Upload a `.csv` file (up to 100 MB, stored strictly in session memory).
2. **Column Mapping:** Choose from validated calendar Date columns, prioritized numeric Target columns, optional Category/Location columns, and a custom metric label.
3. **Validation & Preparation:** Inspect missing/invalid values, duplicates, frequency (`Daily`, `Weekly`, `Monthly`, `Sub-daily`, `Irregular`), and missing periods; choose explicit strategies (defaulting missing periods to **Leave gaps as-is**).
4. **Analytics:** Explore Trends, Rolling Volatility, Seasonality/YoY, Categories, and Locations.
5. **Forecasting & Export:** Review dataset suitability, select horizon (in periods) and primary metric (`RMSE`, `MAE`, `WAPE`), inspect validation diagnostics & reliability, and download Forecast CSV, Model Comparison CSV, and Forecast Report (`.md`).

---

## 8. Forecasting & Evaluation Methodology

* **Eligibility Gating:** Models are enabled only when history length, variance, frequency, and gap ratio satisfy requirements (e.g., SARIMA requires `>= 3` seasonal cycles for `s in {7, 12}`; XGBoost requires frequency-appropriate lag history; constant, sub-daily, irregular, and `< 8`-period series are blocked or restricted).
* **Temporal Validation:** Never shuffles time-series data. Uses expanding-window chronological CV (up to 3 folds) on longer series and a single trailing chronological holdout on shorter series (`8–19` periods). All lag/rolling features use `.shift(1)`+ and recursive multi-step prediction.
* **Metrics:** Computes `MAE`, `RMSE`, `WAPE` (scale-independent, safe on zero actuals when `sum(|y|) > 0`), and `MAPE` (explicitly marked undefined `None` when any actual value is zero or near-zero).
* **Prediction Intervals:** Populated solely for `ARIMA` and `SARIMA` (native parametric 95% intervals validated for `lower_bound <= predicted_value <= upper_bound`); omitted (`NaN`) for `Naive`, `Seasonal Naive`, and `XGBoost`.

---

## 9. Installation, Running & Testing

### Installation (Python 3.12)

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

*(Or with standard Python `venv`: `python -m venv .venv`, activate, then `pip install -r requirements.txt`.)*

### Optional: Regenerate Kaggle Pipeline Artifacts

Place the Kaggle *Store Sales* CSV files (`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`) in `data/raw/` and run:

```powershell
.venv\Scripts\python.exe -m src.data.preprocessing
.venv\Scripts\python.exe -m src.analysis.eda
.venv\Scripts\python.exe -m src.features.feature_engineering
.venv\Scripts\python.exe -m src.evaluation.evaluate_models
```

### Launch the Streamlit Application

```powershell
.venv\Scripts\streamlit.exe run dashboard/app.py
```

### Run the Test Suite

```powershell
.venv\Scripts\pytest.exe -v
```

---

## 10. Streamlit Community Cloud Deployment Notes

* **Entrypoint:** `dashboard/app.py`
* **Configuration:** [.streamlit/config.toml](.streamlit/config.toml) sets upload limits (`100 MB`), paired Light and Dark themes (`[theme.light]` and `[theme.dark]`, paired with adaptive Plotly chart styling across both themes), and disables telemetry.
* **Note on Kaggle Demo in Cloud Deployments:** Large `data/raw/*.csv`, `data/processed/`, `models/*.joblib`, and `reports/` are excluded from Git via [.gitignore](.gitignore). In a clean cloud clone without Kaggle artifacts, **`Upload Your CSV`** mode works out of the box, while **`Kaggle Demo`** displays a friendly setup message unless precomputed Kaggle artifacts are bundled or generated.

---

## 11. Known Limitations & Future Improvements

* **Known Limitations:**
  * Sub-daily (hourly/minute) and irregular-interval datasets are blocked from forecasting until aggregated to regular daily/weekly/monthly periods.
  * Pure integer date formats without separators (e.g., `20240101`) are treated as numeric rather than dates to prevent misclassifying IDs/counts.
  * Weekly `SARIMA(s=52)` is excluded for interactive responsiveness (`Seasonal Naive` and `XGBoost` remain available).
  * Uploaded datasets reside in browser session memory and clear on page refresh.
* **Future Improvements:**
  * Optional sub-daily resampling (hourly → daily) during CSV preparation.
  * Optional per-category or per-location batch forecasting for uploaded datasets.
  * Exogenous regressor support (promotions/holidays) for generic CSV uploads.
