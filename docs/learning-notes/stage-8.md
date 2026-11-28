# Learning Notes — Stage 8: Model Evaluation & Comparison

---

## 1. What the Module Does

`src/evaluation/evaluate_models.py` evaluates **ARIMA**, **SARIMA**, and **XGBoost** on the exact same chronological holdout window (`90` days: `2017-05-18` to `2017-08-15`), computes **MAE**, **RMSE**, and **MAPE** at `30`, `60`, and `90`-day horizons, saves comparison tables/plots to `reports/`, refits all three models on the full history through `2017-08-15`, saves serialized models in `models/`, and generates 90-day future forecasts (`reports/future_forecasts_90d.csv`).

---

## 2. Why Chronological Splitting Is Mandatory

Random train/test splits let a model peek at Wednesday and Friday of the same week to guess Thursday — giving wildly optimistic accuracy that fails in production. `chronological_split()` keeps strict temporal ordering:
1. **Train:** `2013-01-01` → `2017-02-16`
2. **Validation:** `2017-02-17` → `2017-05-17` (`90` days, used for XGBoost early stopping)
3. **Holdout Test:** `2017-05-18` → `2017-08-15` (`90` days, unseen by all models until final scoring)

---

## 3. Evaluation Metrics Explained

* **MAE (Mean Absolute Error):** Average absolute dollar/unit error in the same scale as daily sales; easy to interpret for business stakeholders.
* **RMSE (Root Mean Squared Error):** Penalizes large single-day misses more heavily than MAE because errors are squared before averaging.
* **MAPE (Mean Absolute Percentage Error):** Percentage error relative to actual sales (`mean(|y - ŷ| / y) * 100`), computed only on days with `actual > 0` so closed Dec 25 days (`0.0`) do not cause division-by-zero.

---

## 4. Common Errors & Debugging

* **Unfair horizon comparison:** Comparing 1-step-ahead XGBoost against 90-step-ahead SARIMA is invalid. Both must predict the full `90`-day test window recursively/multi-step from the same cutoff (`2017-05-17`).
* **Forgetting final refit:** Holdout models stop at `2017-05-17`; before generating future forecasts for `2017-08-16+`, refitting on all `1,688` observed days ensures forecasts use the latest sales trajectory.
