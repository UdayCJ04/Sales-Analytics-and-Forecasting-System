# Development Status — Sales Forecasting & Analytics System

> **Active Branch:** `generalize`  
> **Current Milestone:** Milestone 3 — Product Quality, Advanced Analytics & Deployment Readiness (Complete)

---

## 1. Completed Milestones

* **Stages 1–10 (Kaggle Pipeline & Dashboard):** Reproducible preprocessing, EDA, leak-free feature engineering, ARIMA/SARIMA/XGBoost modeling, 90-day chronological evaluation, 5-page Streamlit dashboard, notebooks, and learning notes.
* **Milestone 1 (Generic CSV Upload & Analytics):** Session-isolated CSV upload, flexible column mapping, explicit validation/preparation strategies, standardized `PreparedDataset`, and adaptive analytics.
* **Milestone 2 (Adaptive Forecasting & Export):** Suitability assessment, model eligibility, chronological CV (`Naive`, `Seasonal Naive`, `ARIMA`, `SARIMA`, `XGBoost`), `MAE`/`RMSE`/`WAPE`/`MAPE`, forecast charts, and CSV/Markdown exports.
* **Validation & Mapping Hardening:** Strict calendar date detection (rejecting integer/numeric columns like `Maids_Room`), binary/low-cardinality target warnings, constant target rejection, and duplicate `(date, location)` vs. multi-location disambiguation.
* **Milestone 3 (Product Quality, Diagnostics & Deployment Readiness):**
  * **UI/UX & Theming:** Added [.streamlit/config.toml](file:///c:/Users/udayj/Documents/Project/.streamlit/config.toml), replaced deprecated `use_container_width` calls, added active mode/dataset sidebar indicators, and added [formatting.py](file:///c:/Users/udayj/Documents/Project/src/utils/formatting.py) for non-clipped KPI cards (`K`/`M`/`B` + exact tooltips).
  * **Advanced Business Analytics:** Added growth (`abs`/`pct`, zero-denominator safe), latest vs. historical mean, trend direction, rolling std volatility, period-over-period table, YoY comparisons, lowest/highest category & location insights, and Top-N dimension trend plots.
  * **Forecast Reliability & Diagnostics:** Added out-of-fold `validation_predictions_df`, residual summary metrics, actual-vs-predicted & residual distribution/time plots, 3-tier `ReliabilityAssessment`, explicit prediction interval invariant checks (`lower <= pred <= upper`), and clear model selection caveats.
  * **Performance & Security:** Added 100 MB upload guard (`MAX_UPLOAD_BYTES`) and `@st.cache_data(ttl="30m", max_entries=20)` keyed on `(file_hash, mapping, options, horizon, primary_metric)`.
  * **Documentation:** Updated [README.md](file:///c:/Users/udayj/Documents/Project/README.md), [PROJECT_ARCHITECTURE.md](file:///c:/Users/udayj/Documents/Project/docs/PROJECT_ARCHITECTURE.md), and [milestone-3.md](file:///c:/Users/udayj/Documents/Project/docs/learning-notes/milestone-3.md).

---

## 2. Files Added / Modified in Milestone 3

* [.streamlit/config.toml](file:///c:/Users/udayj/Documents/Project/.streamlit/config.toml) (created)
* [formatting.py](file:///c:/Users/udayj/Documents/Project/src/utils/formatting.py) (created)
* [test_formatting.py](file:///c:/Users/udayj/Documents/Project/tests/test_formatting.py) (created)
* [milestone-3.md](file:///c:/Users/udayj/Documents/Project/docs/learning-notes/milestone-3.md) (created)
* [generic_ingestion.py](file:///c:/Users/udayj/Documents/Project/src/data/generic_ingestion.py) (modified — 100 MB upload cap)
* [generic_analytics.py](file:///c:/Users/udayj/Documents/Project/src/analysis/generic_analytics.py) (modified — growth, YoY, rolling std, dimension trends, enhanced insights)
* [validation.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/validation.py) (modified — `ReliabilityAssessment`)
* [forecast_engine.py](file:///c:/Users/udayj/Documents/Project/src/forecasting/forecast_engine.py) (modified — out-of-fold validation predictions, residual diagnostics, interval bound checks)
* [plots.py](file:///c:/Users/udayj/Documents/Project/src/visualization/plots.py) (modified — dimension trends, validation actual vs. pred, residual diagnostics)
* [app.py](file:///c:/Users/udayj/Documents/Project/dashboard/app.py) (modified — `width="stretch"`, compact KPI formatting, active mode/dataset status)
* [generic_mode.py](file:///c:/Users/udayj/Documents/Project/dashboard/generic_mode.py) (modified — KPI formatting, `@st.cache_data` forecast caching, advanced analytics & residual diagnostics UI)
* [README.md](file:///c:/Users/udayj/Documents/Project/README.md), [PROJECT_ARCHITECTURE.md](file:///c:/Users/udayj/Documents/Project/docs/PROJECT_ARCHITECTURE.md), and tests (updated)

---

## 3. Known Limitations

* Sub-daily and irregular-frequency series are intentionally blocked from forecasting.
* Compact `YYYYMMDD` integer dates without separators are treated as numeric rather than calendar dates.
* Weekly `SARIMA(s=52)` is excluded for interactive speed (`Seasonal Naive` and `XGBoost` remain eligible).
* Uploaded datasets live in session memory only (no external database or authentication).
