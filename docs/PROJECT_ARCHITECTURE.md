# Project Architecture

> **Status:** Milestones 1–3 Complete (Ready for Final QA & Release Review)

---

## 1. Dual-Mode System Overview

The application cleanly isolates the precomputed **Kaggle Demo** pipeline from the session-based **Upload Your CSV** pipeline while sharing reusable visualization and metric utilities.

```text
                        ┌───────────────────────────────────┐
                        │     dashboard/app.py (Sidebar)    │
                        └───────────┬───────────────┬───────┘
                                    │               │
                 Kaggle Demo Mode   │               │  Upload Your CSV Mode
                                    ▼               ▼
    data/raw/*.csv ──▶ preprocessing.py        dashboard/generic_mode.py
           │                                        │
           ▼                                        ▼
    data/processed/                         src/data/generic_ingestion.py
      ├── eda.py ──▶ reports/                  (ValidationReport + PreparedDataset)
      └── feature_engineering.py                    │
               │                        ┌───────────┴───────────┐
               ▼                        ▼                       ▼
     evaluate_models.py        generic_analytics.py    src/forecasting/
     (ARIMA/SARIMA/XGBoost)                             ├── validation.py
               │                                        ├── baselines.py
               ▼                                        ├── model_selection.py
      models/*.joblib & reports/                        └── forecast_engine.py
                                                                │
                                                                ▼
                                               In-memory session_state + Downloads
```

---

## 2. Major Modules & Responsibilities

| Module | Responsibility |
| :--- | :--- |
| [config.py](file:///c:/Users/udayj/Documents/Project/src/utils/config.py) | Resolves repository root and YAML paths (`config/settings.yaml`) relative to `__file__`. |
| [formatting.py](file:///c:/Users/udayj/Documents/Project/src/utils/formatting.py) | Compact KPI formatting (`K`/`M`/`B`), exact tooltips, and metric-label currency detection. |
| [preprocessing.py](file:///c:/Users/udayj/Documents/Project/src/data/preprocessing.py) | Kaggle raw CSV validation, closed-day reindexing, causal oil imputation, holiday deduplication, and `.parquet` export. |
| [generic_ingestion.py](file:///c:/Users/udayj/Documents/Project/src/data/generic_ingestion.py) | Encoding/size-safe CSV parsing, strict non-numeric date validation, candidate profiling, explicit `Valid`/`Warning`/`Invalid` states, and SHA-256 session isolation. |
| [eda.py](file:///c:/Users/udayj/Documents/Project/src/analysis/eda.py) | Kaggle temporal, product, store/regional, promotion, holiday, and seasonal decomposition analytics. |
| [generic_analytics.py](file:///c:/Users/udayj/Documents/Project/src/analysis/generic_analytics.py) | Generic KPIs, growth & trend direction, rolling mean/std, weekly/monthly/YoY seasonality, category/location breakdowns & trends, and factual insights. |
| [feature_engineering.py](file:///c:/Users/udayj/Documents/Project/src/features/feature_engineering.py) | Leak-free calendar, holiday, and shifted (`shift(1)`) lag/rolling features for Kaggle XGBoost. |
| [baselines.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/baselines.py) | `NaiveForecaster` and `SeasonalNaiveForecaster`. |
| [validation.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/validation.py) | Suitability checks, expanding-window / holdout chronological CV, `MAE`/`RMSE`/`WAPE`/zero-safe `MAPE`, and `ReliabilityAssessment`. |
| [model_selection.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/model_selection.py) | Transparent model eligibility rules and frequency-agnostic ARIMA, SARIMA, and recursive univariate XGBoost adapters. |
| [forecast_engine.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/forecast_engine.py) | End-to-end generic forecasting, out-of-fold residual diagnostics, interval bound validation, standardized output schema, and report generation. |
| [plots.py](file:///c:/Users/udayj/Documents/Project/src/visualization/plots.py) | Matplotlib/Seaborn static figures plus interactive Plotly charts shared across Kaggle and Generic modes. |
| [app.py](file:///c:/Users/udayj/Documents/Project/dashboard/app.py) & [generic_mode.py](file:///c:/Users/udayj/Documents/Project/dashboard/generic_mode.py) | Streamlit multi-mode UI with `@st.cache_data` isolation, stale-state invalidation, diagnostics, and CSV/Markdown downloads. |

---

## 3. Dataset Isolation Guarantees

1. Uploaded CSVs are parsed in memory (`io.BytesIO`) and never written to `data/raw/`, `data/processed/`, `models/`, or `reports/`.
2. Each upload receives a unique `file_hash` (SHA-256 prefix) and `context_id` inside `st.session_state["generic_upload_state"]`.
3. Forecast caching uses `@st.cache_data` explicitly keyed on `(file_hash, mapping, options, horizon_periods, primary_metric)` so cross-dataset cache hits are impossible.
4. Any change to file bytes, column mapping, preparation options, horizon, or primary metric immediately invalidates stale analytics/forecast outputs.
