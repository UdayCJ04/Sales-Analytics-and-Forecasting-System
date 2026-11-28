# Sales Forecasting & Analytics System

A modular, end-to-end retail sales analytics and forecasting application built on the Kaggle **Store Sales - Time Series Forecasting** dataset (Corporación Favorita, Ecuador).

---

## Key Highlights & Findings

* **Dataset Scale:** `3,000,888` historical records (`2013-01-01` to `2017-08-15`) across `54` stores and `33` product families, aggregated into a continuous `1,688`-day total daily sales series (`4` closed Christmas days explicitly modeled as `0` sales).
* **Seasonality & Drivers:** Sunday (`825,218` avg) and Saturday (`772,206` avg) peak strongly over mid-week; **December** (`808,565` avg) is the top month; **GROCERY I** (`32.0%`), **BEVERAGES** (`20.2%`), and **PRODUCE** (`11.4%`) generate `63.6%` of total sales.
* **Model Comparison (90-Day Chronological Holdout: `2017-05-18` to `2017-08-15`):**

| Model | 30d RMSE | 60d RMSE | 90d MAE | 90d RMSE | 90d MAPE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SARIMA `(2,1,2)(1,1,1,7)`** | 100,191.60 | **91,836.83** | **73,357.02** | **93,364.55** | **8.53%** |
| **XGBoost (Recursive)** | **90,784.32** | 94,619.67 | 80,472.97 | 94,892.25 | 9.14% |
| **ARIMA `(7,1,2)`** | 150,628.02 | 156,910.09 | 116,707.54 | 146,390.34 | 13.52% |

*(XGBoost leads at 30-day short-term horizon; SARIMA is most stable at 60- and 90-day horizons.)*

---

## Directory Structure

```text
.
├── config/settings.yaml           # Relative paths and forecasting parameters
├── data/
│   ├── raw/                       # Original Kaggle CSVs (unmodified)
│   └── processed/                 # Cleaned daily series, features, and .parquet aggregates
├── dashboard/app.py               # 5-page interactive Streamlit dashboard
├── docs/
│   ├── PROJECT_ARCHITECTURE.md    # End-to-end architecture and data flow
│   ├── DATASET_OVERVIEW.md        # Dataset schemas, keys, and target inspection
│   ├── DATA_QUALITY_REPORT.md     # Missing values, calendar gaps, and anomalies
│   └── learning-notes/            # Reverse-engineering guides (stage-2..stage-10)
├── models/                        # Serialized ARIMA, SARIMA, and XGBoost (.joblib)
├── notebooks/                     # Exploration, cleaning, EDA, and experiment notebooks
├── reports/
│   ├── figures/                   # Generated Matplotlib/Seaborn PNG charts
│   └── *.csv / *.json             # EDA summary, evaluation metrics, and 90-day forecasts
├── src/                           # Modular Python source packages
└── tests/                         # Automated pytest suite
```

---

## Setup & Running Instructions

### 1. Environment Setup (Python 3.12 + `uv`)

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

### 2. Place Raw Kaggle Data

Download the CSV files from [Kaggle Store Sales Competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) and place `train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, and `transactions.csv` directly in `data/raw/`.

### 3. Run the Full Pipeline

```powershell
.venv\Scripts\python.exe -m src.data.preprocessing
.venv\Scripts\python.exe -m src.analysis.eda
.venv\Scripts\python.exe -m src.features.feature_engineering
.venv\Scripts\python.exe -m src.evaluation.evaluate_models
```

### 4. Launch the Streamlit Dashboard

```powershell
.venv\Scripts\streamlit.exe run dashboard/app.py
```

### 5. Run All Tests

```powershell
.venv\Scripts\pytest.exe -v
```

---

## Development Stages

- [x] **Stage 1:** Environment inspection & project structure setup
- [x] **Stage 2:** Dataset acquisition & initial inspection
- [x] **Stage 3:** Data loading & preprocessing
- [x] **Stage 4:** Exploratory data analysis
- [x] **Stage 5:** Feature engineering
- [x] **Stage 6:** ARIMA & SARIMA forecasting models
- [x] **Stage 7:** XGBoost forecasting model
- [x] **Stage 8:** Model evaluation & comparison
- [x] **Stage 9:** Streamlit dashboard
- [x] **Stage 10:** End-to-end testing & documentation
