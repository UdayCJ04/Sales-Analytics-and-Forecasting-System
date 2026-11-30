# Learning Notes — Milestone 2: Adaptive Sales Forecasting, Model Comparison & Export

---

## 1. What Milestone 2 Adds

Milestone 2 introduces a general-purpose forecasting engine under `src/forecasting/` that works on arbitrary user-uploaded CSVs (Daily, Weekly, or Monthly) without relying on Kaggle-specific columns or overwriting Kaggle artifacts:

* `src/forecasting/baselines.py` — `NaiveForecaster` and `SeasonalNaiveForecaster`.
* `src/forecasting/validation.py` — `assess_forecast_suitability`, `build_chronological_cv_splits` (expanding-window rolling-origin CV with short-series chronological holdout fallback), and zero-safe `compute_forecast_metrics` (`MAE`, `RMSE`, `WAPE`, and honest `MAPE`).
* `src/forecasting/model_selection.py` — transparent candidate eligibility rules (`determine_eligible_models`) plus frequency-agnostic adapters (`GenericARIMAAdapter`, `GenericSARIMAAdapter`, `GenericXGBoostAdapter`).
* `src/forecasting/forecast_engine.py` — orchestrates suitability checks, chronological evaluation, best-model refit on full history, future timestamp generation, standardized forecast tables, and downloadable reports.

---

## 2. Key Technical Decisions

* **Suitability before modeling:** Sub-daily (`< 1 day` spacing), irregular, duplicate-timestamp, or ultra-short (`< 8` periods) series are blocked with clear explanations instead of silently coerced to daily or zero-filled.
* **Honest metrics:** When actual values include `0` or near-zero values, `MAPE` is reported as `None` (undefined) rather than returning `0` or `inf`, while `WAPE` (`sum(|y - ŷ|) / sum(|y|) * 100`) provides a reliable scale-independent percentage metric.
* **Honest intervals:** Only `ARIMA` and `SARIMA` populate `lower_bound` and `upper_bound` via parametric forecast intervals; `Naive`, `Seasonal Naive`, and `XGBoost` leave intervals empty rather than inventing artificial confidence bands.
* **Streamlit isolation:** Forecast state is keyed by `(context_id, horizon_periods, primary_metric)` inside `st.session_state["generic_upload_state"]`, invalidating automatically whenever the user uploads a new CSV or modifies mapping, preparation, or forecast settings.
