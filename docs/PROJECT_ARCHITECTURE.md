# Project Architecture

> **Status:** Stage 1 (Initial scaffolding complete). This document will expand as each development stage is implemented.

## 1. Architectural Overview

The project separates raw inputs, reusable Python modules (`src/`), interactive exploration (`notebooks/`), serialized artifacts (`models/`, `reports/`), presentation (`dashboard/`), and learning documentation (`docs/learning-notes/`).

```text
data/raw/  ──▶  src/data/preprocessing.py  ──▶  data/processed/
                                                      │
         ┌────────────────────────────────────────────┼────────────────────────────────────┐
         ▼                                            ▼                                    ▼
src/analysis/eda.py                      src/features/feature_engineering.py     src/models/{arima,sarima}_model.py
         │                                            │                                    │
         ▼                                            ▼                                    │
reports/figures/                         src/models/xgboost_model.py                       │
                                                      │                                    │
                                                      └──────────────────┬─────────────────┘
                                                                         ▼
                                                           src/evaluation/metrics.py
                                                                         │
                                                                         ▼
                                                                 dashboard/app.py
```

## 2. Directory Responsibilities

- `config/settings.yaml`: Centralizes relative file paths and forecasting parameters so no script hardcodes machine-specific paths.
- `data/raw/`: Immutable original CSV files from Kaggle.
- `data/processed/`: Cleaned, merged, and feature-ready datasets.
- `src/data/`: Ingestion, schema validation, missing-value handling, and merging.
- `src/analysis/`: Programmatic EDA functions for temporal, product, store, regional, promotion, and holiday breakdowns.
- `src/features/`: Leak-free calendar, lag, rolling-window, holiday, and promotion features.
- `src/models/`: Individual forecasting modules (`arima_model.py`, `sarima_model.py`, `xgboost_model.py`).
- `src/evaluation/`: Chronological splitting and error metrics (`MAE`, `RMSE`, `MAPE`).
- `src/visualization/`: Shared plotting helpers using Matplotlib, Seaborn, and Plotly.
- `dashboard/`: Interactive Streamlit UI consuming processed data, saved models, and evaluation outputs.
- `tests/`: Automated unit and integration tests for each module.
- `docs/learning-notes/`: Detailed reverse-engineering notes created alongside each major module.

## 3. Structural Notes

- The repository root corresponds directly to the workspace root (`c:\Users\udayj\Documents\Project` on this machine) rather than nesting an extra `sales-forecasting-system/` parent directory, keeping module imports (`import src...`) and Git tracking straightforward.
- `config/settings.yaml` and `docs/learning-notes/` are included from Stage 1 to satisfy the configuration and documentation requirements.
