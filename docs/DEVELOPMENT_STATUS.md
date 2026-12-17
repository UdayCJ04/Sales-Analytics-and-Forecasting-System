# Development Status — Sales Forecasting & Analytics System

> **Active Branch:** `generalize`  
> **Latest Relevant Commit:** `a4b06ec` — *Enable dual light and dark mode theming with adaptive Plotly charts*  
> **Current Milestone:** Milestone 3 Complete + Dual Light/Dark Theme Polish  
> **Final QA & Pre-Release Status:** Manual QA Complete | Automated Tests: `50 passed, 0 failed` (`pytest`) | Documentation Cleaned for GitHub Release

---

## 1. Completed Milestones

* **Stages 1–10 (Kaggle Pipeline & Dashboard):** Reproducible preprocessing, EDA, leak-free feature engineering, ARIMA/SARIMA/XGBoost modeling, 90-day chronological evaluation, 5-page Streamlit dashboard, notebooks, and learning notes.
* **Milestone 1 (Generic CSV Upload & Analytics):** Session-isolated CSV upload, flexible column mapping, explicit validation/preparation strategies, standardized `PreparedDataset`, and adaptive analytics.
* **Milestone 2 (Adaptive Forecasting & Export):** Suitability assessment, model eligibility, chronological CV (`Naive`, `Seasonal Naive`, `ARIMA`, `SARIMA`, `XGBoost`), `MAE`/`RMSE`/`WAPE`/`MAPE`, forecast charts, and CSV/Markdown exports.
* **Validation & Mapping Hardening:** Strict calendar date detection (rejecting integer/numeric columns like `Maids_Room`), binary/low-cardinality target warnings, constant target rejection, and duplicate `(date, location)` vs. multi-location disambiguation.
* **Milestone 3 (Product Quality, Diagnostics & Deployment Readiness — Complete):**
  * **UI/UX & Configuration:** Added [config.toml](../.streamlit/config.toml), replaced deprecated `use_container_width` calls, added active mode/dataset sidebar indicators, and added [formatting.py](../src/utils/formatting.py) for non-clipped KPI cards (`K`/`M`/`B` + exact tooltips).
  * **Advanced Business Analytics:** Added growth (`abs`/`pct`, zero-denominator safe), latest vs. historical mean, trend direction, rolling std volatility, period-over-period table, YoY comparisons, lowest/highest category & location insights, and Top-N dimension trend plots.
  * **Forecast Reliability & Diagnostics:** Added out-of-fold `validation_predictions_df`, residual summary metrics, actual-vs-predicted & residual distribution/time plots, 3-tier `ReliabilityAssessment`, explicit prediction interval invariant checks (`lower <= pred <= upper`), and clear model selection caveats.
  * **Performance & Security:** Added upload size guard (`MAX_UPLOAD_BYTES`, raised to 300 MB) and `@st.cache_data(ttl="30m", max_entries=20)` keyed on `(file_hash, mapping, options, horizon, primary_metric)`.
  * **Documentation:** Updated [README.md](../README.md), [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md), and [milestone-3.md](learning-notes/milestone-3.md).
* **Dual Light/Dark Theme Implementation (`a4b06ec`):**
  * Configured paired `[theme.light]` and `[theme.dark]` main and sidebar palettes in [config.toml](../.streamlit/config.toml) so Streamlit's native appearance toggle works cleanly across both themes.
  * Removed hardcoded `plotly_white` chart templates and updated line styling across [plots.py](../src/visualization/plots.py), [app.py](../dashboard/app.py), and [generic_mode.py](../dashboard/generic_mode.py) for adaptive Plotly rendering in Light and Dark modes.

---

## 2. Files Added / Modified in Milestone 3 & Theme Polish

* [.streamlit/config.toml](../.streamlit/config.toml) (created in M3; paired Light/Dark palettes added in `a4b06ec`)
* [formatting.py](../src/utils/formatting.py) (created)
* [test_formatting.py](../tests/test_formatting.py) (created)
* [milestone-3.md](learning-notes/milestone-3.md) (created)
* [generic_ingestion.py](../src/data/generic_ingestion.py) (modified — `MAX_UPLOAD_BYTES` upload cap, currently 300 MB)
* [generic_analytics.py](../src/analysis/generic_analytics.py) (modified — growth, YoY, rolling std, dimension trends, enhanced insights)
* [validation.py](../src/forecasting/validation.py) (modified — `ReliabilityAssessment`)
* [forecast_engine.py](../src/forecasting/forecast_engine.py) (modified — out-of-fold validation predictions, residual diagnostics, interval bound checks)
* [plots.py](../src/visualization/plots.py) (modified — dimension trends, validation actual vs. pred, residual diagnostics, adaptive Plotly theming)
* [app.py](../dashboard/app.py) (modified — `width="stretch"`, compact KPI formatting, active mode/dataset status, adaptive Plotly theming)
* [generic_mode.py](../dashboard/generic_mode.py) (modified — KPI formatting, `@st.cache_data` forecast caching, advanced analytics & residual diagnostics UI, adaptive Plotly theming)
* [README.md](../README.md), [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md), and tests (updated)

---

## 3. Verification & QA Summary

* **Automated Test Suite:** `.venv\Scripts\pytest.exe -v` verified at **`50 passed, 0 failed`** (`0` skipped).
* **Manual QA:** Completed across Kaggle Demo mode, generic CSV upload/validation edge cases, forecasting exports, and Light/Dark theme switching.
* **Pending Optional Visual Assets:** Live dashboard screenshots listed in [README.md](../README.md) (`docs/screenshots/`) remain to be captured before public showcase.

---

## 4. Known Limitations

* Sub-daily and irregular-frequency series are intentionally blocked from forecasting.
* Compact `YYYYMMDD` integer dates without separators are treated as numeric rather than calendar dates.
* Weekly `SARIMA(s=52)` is excluded for interactive speed (`Seasonal Naive` and `XGBoost` remain eligible).
* Uploaded datasets live in session memory only (no external database or authentication).
* Offline Kaggle model training/evaluation scripts under `src/` require local `data/raw/*.csv` files, whereas the deployed Streamlit app ([app.py](../dashboard/app.py)) operates standalone via CSV uploads.
