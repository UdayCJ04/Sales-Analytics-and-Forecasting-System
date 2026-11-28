# Learning Notes — Stage 7: XGBoost Forecasting Model

---

## 1. What the Module Does

`src/models/xgboost_model.py` trains an `XGBRegressor` on the leak-free tabular features produced in Stage 5, validates chronologically with early stopping, and generates multi-day forecasts (`30`, `60`, or `90` days) recursively via `predict_recursive()`.

---

## 2. Why It Is Required

Unlike univariate ARIMA/SARIMA, XGBoost can combine multiple signals simultaneously:
* Day-of-week & month cyclical patterns (`dow_sin`, `dow_cos`, `month_sin`, `month_cos`)
* Holiday & event flags (`is_national_holiday`, `is_event`, `is_closed_day`)
* Recent sales momentum (`sales_lag_1`, `sales_lag_7`, `sales_rolling_mean_7`, `sales_rolling_mean_30`)
* Lagged promotion volume and oil context

---

## 3. Recursive Multi-Step Forecasting

In real forecasting, you do **not** know actual sales for tomorrow (`T+1`) when predicting `T+2 ... T+30`. `predict_recursive()` enforces this strictly:
1. Build features for `T+1` using actual history up to `T`.
2. Predict `ŷ_{T+1}`.
3. Append `ŷ_{T+1}` into the history buffer so `T+2`'s `sales_lag_1` and rolling averages use `ŷ_{T+1}` rather than peeking at true future sales.
4. Repeat up to horizon `H`.

`tests/test_xgboost.py` verifies this by overwriting future `total_sales` with `999,999,999` and asserting `predict_recursive` produces bit-for-bit identical predictions.

---

## 4. Assumptions & Limitations

* **No linear trend extrapolation:** Decision trees split on thresholds seen during training; if future sales rise permanently above the historical maximum, predictions plateau near the highest training leaf values unless trend/level shifts slowly within recent lags.
* **Compounding recursive error:** Because `ŷ_{T+k}` feeds into later lags, errors can accumulate over 60–90 days.
* **Empirical intervals:** Unlike parametric ARIMA/SARIMA confidence intervals, tree predictions do not emit native variance bounds; `XGBoostForecaster` approximates a widening 95% band using validation residual standard deviation (`val_residual_std_`).
