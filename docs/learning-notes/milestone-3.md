# Learning Notes — Milestone 3: Product Quality, Diagnostics & Deployment Readiness

---

## 1. Key Additions in Milestone 3

* **`src/utils/formatting.py`:** Prevents large millions/billions KPI metrics from truncating in narrow columns while attaching `$` only when the user's metric label actually denotes currency (`Revenue`, `Price`, `USD`, etc.).
* **`src/analysis/generic_analytics.py`:** Adds zero-safe growth calculations (`_safe_pct_change`), normalized linear-slope trend direction, rolling standard deviation (`rolling_std`), Year-over-Year (`yearly_summary`) when `>= 2` years exist, and top-N category/location trend lines (`compute_dimension_trends`).
* **`src/forecasting/validation.py` & `forecast_engine.py`:** Adds `ReliabilityAssessment` (`Strong validation evidence`, `Limited validation evidence`, `Insufficient historical information`), out-of-fold validation predictions (`validation_predictions_df`), residual summary diagnostics, and strict prediction interval bound validation (`lower_bound <= predicted_value <= upper_bound`).
* **`.streamlit/config.toml` & Adaptive Theming:** Configures paired Light and Dark themes (`[theme.light]` and `[theme.dark]`), 100 MB upload guard, and adaptive Plotly chart styling (`src/visualization/plots.py`, `dashboard/app.py`, `dashboard/generic_mode.py`) alongside `@st.cache_data` keyed on `(file_hash, mapping, options, horizon_periods, primary_metric)` so reruns are fast without cross-dataset leakage.
