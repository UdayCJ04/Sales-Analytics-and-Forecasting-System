# Learning Notes — Stage 4: Exploratory Data Analysis

---

## 1. What the Module Does

`src/analysis/eda.py` and `src/visualization/plots.py` compute multi-dimensional retail analytics from the preprocessed tables in `data/processed/`, save 6 diagnostic PNG figures to `reports/figures/`, store structured findings in `reports/eda_summary.json`, and provide reusable interactive Plotly charts for the Streamlit dashboard.

---

## 2. Why It Is Required

Before engineering features or fitting forecasting models, EDA answers the core business questions and exposes the statistical structure of the series:
* **Trend & non-stationarity:** Confirms steady multi-year growth (requiring differencing in ARIMA/SARIMA).
* **Seasonality:** Quantifies weekly (`period=7`) and monthly (December peak) cycles via `seasonal_decompose`, ACF, and PACF.
* **Business drivers:** Identifies top revenue-generating product families, stores, cities/states, and measures how promotions and holidays shift demand.

---

## 3. Libraries & Key Functions

* **`pandas`**: Grouped aggregations (`compute_temporal_summaries`, `compute_product_summary`, `compute_store_and_regional_summary`, `compute_holiday_impact`).
* **`statsmodels.tsa.seasonal.seasonal_decompose`**: Splits the daily series into `observed = trend + seasonal + resid` (`period=7`).
* **`statsmodels.graphics.tsaplots` (`plot_acf`, `plot_pacf`)**: Inspects lag correlations (`lag 1, 7, 14, 21...`) to guide ARIMA/SARIMA orders (`p, q, P, Q`).
* **`matplotlib` & `seaborn`**: Produces publication-ready static PNG charts in `reports/figures/`.
* **`plotly`**: Builds interactive hover/zoom charts shared directly with `dashboard/app.py`.

---

## 4. Data Flow & Outputs

```text
data/processed/ (daily_sales.csv, *.parquet)
       │
       ▼  src/analysis/eda.py
  ├──▶ reports/eda_summary.json       (structured numeric insights)
  └──▶ reports/figures/01..06_*.png   (visualizations via src/visualization/plots.py)
```

---

## 5. Common Errors & Debugging

* **`ValueError: matplotlib display` on headless runs:** `matplotlib.use("Agg")` is set at the top of `src/visualization/plots.py` before importing `pyplot` so scripts and tests render PNGs cleanly without a GUI window.
* **Slow EDA re-computation:** Reading `family_daily_sales.parquet` and `store_daily_sales.parquet` avoids re-scanning the 3M-row raw `train.csv`.
