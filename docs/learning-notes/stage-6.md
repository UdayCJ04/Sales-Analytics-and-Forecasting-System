# Learning Notes — Stage 6: ARIMA and SARIMA Models

---

## 1. What the Modules Do

* `src/models/arima_model.py`: Performs ADF and KPSS stationarity diagnostics, selects or fits a non-seasonal `ARIMA(p, d, q)` model, and generates multi-day forecasts with 95% confidence intervals.
* `src/models/sarima_model.py`: Fits a seasonal `SARIMA(p, d, q)(P, D, Q, 7)` model via `statsmodels` `SARIMAX` to capture the strong 7-day weekly retail pattern.
* `src/evaluation/metrics.py`: Provides chronological train/validation/test splitting (`chronological_split`) and `MAE`, `RMSE`, and zero-safe `MAPE`.

---

## 2. Why Stationarity & Differencing Matter

ARIMA assumes the series' mean and variance do not drift over time. Because retail sales grew from 2013 to 2017, the raw series is non-stationary (`check_stationarity` checks both **ADF** — null = unit root / non-stationary — and **KPSS** — null = stationary). First differencing (`d = 1`, modeling $y_t - y_{t-1}$) removes the linear trend so the model learns stable day-to-day changes.

---

## 3. Libraries & Key Parameters

* **`statsmodels.tsa.stattools` (`adfuller`, `kpss`)**: Complementary stationarity tests.
* **`statsmodels.tsa.arima.model.ARIMA`**: Fits `(p, d, q)` where `p` = autoregressive lags, `d` = differencing order, `q` = moving-average error lags.
* **`statsmodels.tsa.statespace.sarimax.SARIMAX`**: Adds `(P, D, Q, s)` where `s = 7` models weekly seasonality.

---

## 4. Assumptions & Limitations

* **ARIMA:** Linear and non-seasonal — tends to flatten out into a trend line over 30–90 day horizons rather than oscillating across weekdays vs. weekends.
* **SARIMA (`s=7`):** Captures the 7-day weekday/weekend cycle well, but does not model annual (`365`-day) holiday spikes (like Dec 25 closures or Jan 1 drops) because `s=365` is intractable in state-space SARIMAX.
* Both models assume historical autocorrelation structure persists and widen confidence intervals as horizon grows.
