# Project Architecture

> **Status:** All Stages (1–10) Complete

---

## 1. End-to-End System Architecture & Data Flow

```text
data/raw/ (*.csv, immutable)
   │
   ▼  src/data/preprocessing.py  (+ src/utils/config.py, config/settings.yaml)
data/processed/
   ├── daily_sales.csv               (1,688-day continuous series + oil & holiday context)
   ├── test_daily_exog.csv           (16-day Kaggle test calendar exogenous features)
   ├── stores_clean.csv / oil_clean.csv / holidays_daily.csv
   └── *.parquet                     (store_daily_sales, family_daily_sales, store_family_summary)
   │
   ├──▶ src/analysis/eda.py  (+ src/visualization/plots.py)
   │       └── reports/eda_summary.json & reports/figures/01..06_*.png
   │
   └──▶ src/features/feature_engineering.py
           └── data/processed/daily_features.csv (1,658 rows x 44 leak-free features)
                  │
                  ▼  src/evaluation/evaluate_models.py (+ src/evaluation/metrics.py)
         ┌────────┴────────┬──────────────────┐
         ▼                 ▼                  ▼
   arima_model.py    sarima_model.py    xgboost_model.py
         │                 │                  │
         └────────┬────────┴──────────────────┘
                  ▼
         models/*.joblib  &  reports/{model_comparison*.csv, test_predictions.csv, future_forecasts_90d.csv, evaluation_summary.json}
                  │
                  ▼
           dashboard/app.py  (5-page interactive Streamlit + Plotly web app)
```

---

## 2. Module Responsibilities

| Path | Responsibility |
| :--- | :--- |
| [settings.yaml](file:///c:/Users/udayj/Documents/Project/config/settings.yaml) | Relative paths, dataset filenames, random seed, and forecasting horizons (`[30, 60, 90]`, `seasonal_period=7`). |
| [config.py](file:///c:/Users/udayj/Documents/Project/src/utils/config.py) | Repository root discovery and YAML path resolution without hardcoded paths. |
| [preprocessing.py](file:///c:/Users/udayj/Documents/Project/src/data/preprocessing.py) | Loads raw CSVs, checks schemas/types, reindexes closed Christmas days, forward-fills oil prices causally, deduplicates holidays, and exports processed `.csv`/`.parquet` datasets. |
| [eda.py](file:///c:/Users/udayj/Documents/Project/src/analysis/eda.py) | Computes temporal, product-family, store, regional, promotion, holiday, and seasonal decomposition summaries (`reports/eda_summary.json`). |
| [plots.py](file:///c:/Users/udayj/Documents/Project/src/visualization/plots.py) | Shared Matplotlib/Seaborn static figure exporters and interactive Plotly charts for the dashboard. |
| [feature_engineering.py](file:///c:/Users/udayj/Documents/Project/src/features/feature_engineering.py) | Generates calendar, cyclical, holiday, lagged promotion/oil, and strictly shifted (`shift(1)`) lag/rolling/difference sales features. |
| [arima_model.py](file:///c:/Users/udayj/Documents/Project/src/models/arima_model.py) | ADF/KPSS stationarity diagnostics, AIC-based `ARIMA(p,d,q)` selection, and 95% confidence interval forecasting. |
| [sarima_model.py](file:///c:/Users/udayj/Documents/Project/src/models/sarima_model.py) | Seasonal `SARIMA(p,d,q)(P,D,Q,7)` modeling weekly retail cycles via `SARIMAX`. |
| [xgboost_model.py](file:///c:/Users/udayj/Documents/Project/src/models/xgboost_model.py) | Chronologically validated `XGBRegressor` with early stopping and zero-leakage recursive multi-step forecasting (`predict_recursive`). |
| [metrics.py](file:///c:/Users/udayj/Documents/Project/src/evaluation/metrics.py) | Chronological splitting (`chronological_split`) and `MAE`, `RMSE`, zero-safe `MAPE` metrics. |
| [evaluate_models.py](file:///c:/Users/udayj/Documents/Project/src/evaluation/evaluate_models.py) | Runs 90-day holdout evaluation across 30/60/90-day horizons, saves comparison outputs, and refits final models on full history for 90-day future forecasts. |
| [app.py](file:///c:/Users/udayj/Documents/Project/dashboard/app.py) | Dual-mode Streamlit entrypoint switching cleanly between the 5-page Kaggle Demo and Milestone 1 Generic CSV Upload mode. |
| [generic_mode.py](file:///c:/Users/udayj/Documents/Project/dashboard/generic_mode.py) | Streamlit UI workflow for user CSV upload, column mapping, validation diagnostics, isolated generic analytics, adaptive forecasting, and CSV/report exports. |
| [generic_ingestion.py](file:///c:/Users/udayj/Documents/Project/src/data/generic_ingestion.py) | Encoding-safe CSV reader, non-destructive validation, frequency/gap detection, and standardized internal schema (`date`, `total_sales`, optional `category`/`store`). |
| [generic_analytics.py](file:///c:/Users/udayj/Documents/Project/src/analysis/generic_analytics.py) | KPIs, adaptive trends, conditional seasonality, category/store breakdowns, and metric-labeled insights for arbitrary datasets. |
| [forecast_engine.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/forecast_engine.py) | Milestone 2 orchestrator: suitability checks, chronological validation, model selection, full-history refit, standardized forecasts, and summary report generation. |
| [model_selection.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/model_selection.py) | Eligibility rules and frequency-agnostic ARIMA, SARIMA, and recursive univariate XGBoost adapters. |
| [validation.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/validation.py) | Dataset suitability diagnostics, expanding-window/holdout chronological splits, and MAE/RMSE/WAPE/zero-safe MAPE metrics. |
| [baselines.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/baselines.py) | Naive and Seasonal Naive baseline forecasters. |
| [tests/](file:///c:/Users/udayj/Documents/Project/tests) | Automated `pytest` suite covering Kaggle modules, generic ingestion, isolation, analytics, and Streamlit `AppTest` across both modes. |
| [docs/learning-notes/](file:///c:/Users/udayj/Documents/Project/docs/learning-notes) | Stage-by-stage reverse-engineering notes (`stage-2.md` through `stage-10.md`). |
