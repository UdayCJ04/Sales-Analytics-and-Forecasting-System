# Learning Notes — Stage 5: Feature Engineering

---

## 1. What the Module Does

`src/features/feature_engineering.py` transforms the continuous daily series (`data/processed/daily_sales.csv`) into a supervised tabular dataset (`data/processed/daily_features.csv`) containing calendar, cyclical, holiday, lagged promotion/oil, lagged sales, rolling-window, and difference features.

---

## 2. Why It Is Required

Tree-based models such as XGBoost do not inherently understand sequence order or seasonality like ARIMA/SARIMA do. They require explicit tabular columns representing:
* **Calendar position:** `year`, `month`, `day`, `day_of_week`, `week_of_year`, `is_weekend`, `is_new_year_day`, `is_christmas_day`, plus `sin/cos` cyclical encodings.
* **Autoregressive memory:** `sales_lag_1`, `sales_lag_2`, `sales_lag_3`, `sales_lag_7`, `sales_lag_14`, `sales_lag_21`, `sales_lag_28`.
* **Local trend & volatility:** `sales_rolling_mean_{7,14,30}`, `sales_rolling_std_{7,30}`, `sales_rolling_min_7`, `sales_rolling_max_7`, `sales_diff_1`, `sales_diff_7`.
* **Context:** `holiday` indicators and strictly lagged `promo` / `oil` features.

---

## 3. Data-Leakage Prevention (Critical Design Decision)

Every feature derived from `total_sales`, `total_onpromotion`, or `dcoilwtico` uses **`.shift(1)` (or larger lag)** *before* computing rolling windows:

```python
past_sales = out["total_sales"].shift(1)
out["sales_rolling_mean_7"] = past_sales.rolling(7, min_periods=7).mean()
```

Without `.shift(1)`, `rolling(7).mean()` on row `t` would include `total_sales[t]` (the target itself!), yielding artificially near-zero training error that collapses on real future predictions. `tests/test_features.py` directly tests this by mutating rows `t..end` and asserting features at `<= t` remain identical.

---

## 4. Common Errors & Debugging

* **Off-by-one leakage in rolling windows:** Always verify `.shift(1)` precedes `.rolling(...)`.
* **Missing early rows:** Because the longest rolling window is 30 days shifted by 1 (`30` prior days needed), `drop_na=True` removes the first `30` days (`1,688 → 1,658` usable supervised rows).
