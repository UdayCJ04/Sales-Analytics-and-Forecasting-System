# Project Architecture

> **Status:** Milestones 1–3 Complete (Ready for Final QA & Release Review)

---

## 1. System Overview

The interactive Streamlit dashboard (`dashboard/app.py`) provides a session-isolated **CSV Upload, Analytics & Adaptive Forecasting** workspace, while the repository also preserves the offline **Kaggle Benchmarking Pipeline** (`src/data/preprocessing.py`, `src/analysis/eda.py`, `src/features/feature_engineering.py`, `src/evaluation/evaluate_models.py`) and shared visualization/metric utilities.

```text
  Offline Benchmarking Pipeline                  Interactive Streamlit Dashboard
  ─────────────────────────────                  ───────────────────────────────
    data/raw/*.csv ──▶ preprocessing.py            dashboard/app.py
           │                                                │
           ▼                                                ▼
    data/processed/                                dashboard/generic_mode.py
      ├── eda.py ──▶ reports/                               │
      └── feature_engineering.py                            ▼
               │                                   src/data/generic_ingestion.py
               ▼                                     (ValidationReport + PreparedDataset)
     evaluate_models.py                                     │
     (ARIMA/SARIMA/XGBoost)                   ┌─────────────┴─────────────┐
               │                              ▼                           ▼
               ▼                     generic_analytics.py         src/forecasting/
      models/*.joblib & reports/                                   ├── validation.py
                                                                   ├── baselines.py
                                                                   ├── model_selection.py
                                                                   └── forecast_engine.py
                                                                           │
                                                                           ▼
                                                          In-memory session_state + Downloads
```

---

## 2. Major Modules & Responsibilities

| Module | Responsibility |
| :--- | :--- |
| [config.py](../src/utils/config.py) | Resolves repository root and YAML paths (`config/settings.yaml`) relative to `__file__`. |
| [formatting.py](../src/utils/formatting.py) | Compact KPI formatting (`K`/`M`/`B`), exact tooltips, and metric-label currency detection. |
| [preprocessing.py](../src/data/preprocessing.py) | Kaggle raw CSV validation, closed-day reindexing, causal oil imputation, holiday deduplication, and `.parquet` export. |
| [generic_ingestion.py](../src/data/generic_ingestion.py) | Encoding/size-safe CSV parsing, strict non-numeric date validation, candidate profiling, explicit `Valid`/`Warning`/`Invalid` states, and SHA-256 session isolation. |
| [eda.py](../src/analysis/eda.py) | Kaggle temporal, product, store/regional, promotion, holiday, and seasonal decomposition analytics. |
| [generic_analytics.py](../src/analysis/generic_analytics.py) | Generic KPIs, growth & trend direction, rolling mean/std, weekly/monthly/YoY seasonality, category/location breakdowns & trends, and factual insights. |
| [feature_engineering.py](../src/features/feature_engineering.py) | Leak-free calendar, holiday, and shifted (`shift(1)`) lag/rolling features for Kaggle XGBoost. |
| [baselines.py](../src/forecasting/baselines.py) | `NaiveForecaster` and `SeasonalNaiveForecaster`. |
| [validation.py](../src/forecasting/validation.py) | Suitability checks, expanding-window / holdout chronological CV, `MAE`/`RMSE`/`WAPE`/zero-safe `MAPE`, and `ReliabilityAssessment`. |
| [model_selection.py](../src/forecasting/model_selection.py) | Transparent model eligibility rules and frequency-agnostic ARIMA, SARIMA, and recursive univariate XGBoost adapters. |
| [forecast_engine.py](../src/forecasting/forecast_engine.py) | End-to-end generic forecasting, out-of-fold residual diagnostics, interval bound validation, standardized output schema, and report generation. |
| [plots.py](../src/visualization/plots.py) | Matplotlib/Seaborn static figures plus adaptive Light/Dark interactive Plotly charts shared across Kaggle and Generic modes. |
| [app.py](../dashboard/app.py) & [generic_mode.py](../dashboard/generic_mode.py) | Streamlit multi-mode UI with `@st.cache_data` isolation, stale-state invalidation, diagnostics, and CSV/Markdown downloads. |

---

## 3. Dataset Isolation Guarantees

1. Uploaded CSVs are parsed in memory (`io.BytesIO`) and never written to `data/raw/`, `data/processed/`, `models/`, or `reports/`.
2. Each upload receives a unique `file_hash` (SHA-256 prefix) and `context_id` inside `st.session_state["generic_upload_state"]`.
3. Forecast caching uses `@st.cache_data` explicitly keyed on `(file_hash, mapping, options, horizon_periods, primary_metric)` so cross-dataset cache hits are impossible.
4. Any change to file bytes, column mapping, preparation options, horizon, or primary metric immediately invalidates stale analytics/forecast outputs.
