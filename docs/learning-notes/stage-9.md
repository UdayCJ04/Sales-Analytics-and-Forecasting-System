# Learning Notes — Stage 9: Streamlit Dashboard

---

## 1. What the Module Does

`dashboard/app.py` serves a 5-page interactive web application built with **Streamlit** and **Plotly** covering:
1. **Overview** — headline KPIs and interactive historical daily sales trend.
2. **Sales Analysis** — date-filtered daily/monthly/weekday trends, product families, store/regional breakdowns, and promotion/holiday impacts.
3. **Forecasting** — model selector (`SARIMA`, `XGBoost`, `ARIMA`), horizon selector (`30`, `60`, `90` days), historical vs. model-generated forecast chart with 95% intervals, holdout backtest expander, and CSV download.
4. **Model Comparison** — chronological split summary, `MAE`/`RMSE`/`MAPE` across `30/60/90`-day horizons, and holdout overlay chart.
5. **Business Insights** — data-backed category, seasonal, growth, and operational recommendations.

---

## 2. Design & Performance Decisions

* **`@st.cache_data`:** Loads preprocessed `.csv` and `.parquet` files once per session instead of re-reading data on every widget click.
* **No model training inside UI clicks:** Pre-computed forecasts and evaluation artifacts in `reports/` load in milliseconds, keeping the dashboard responsive while strictly separating training (`src/evaluation/evaluate_models.py`) from presentation.
* **Relative configuration:** Uses `src.utils.config.load_settings()` so no absolute machine paths are hardcoded.
* **Error handling:** Wraps artifact loading in `try/except` with `st.error(...)` and `st.stop()`.

---

## 3. Running & Testing the Dashboard

* Launch locally:
  ```powershell
  .venv\Scripts\streamlit.exe run dashboard/app.py
  ```
* Automated smoke test (`tests/test_dashboard.py`): Uses Streamlit's `AppTest.from_file()` to navigate through all 5 pages programmatically and verify zero uncaught exceptions.
