# Learning Notes — Stage 10: End-to-End Testing & Documentation

---

## 1. What Stage 10 Covers

Stage 10 consolidates the complete system with:
* Full `pytest` verification across structure, preprocessing, EDA/visualizations, leak-free feature engineering, ARIMA/SARIMA, XGBoost recursive prediction, evaluation metrics, and Streamlit `AppTest`.
* Interactive Jupyter notebooks (`notebooks/01_data_exploration.ipynb` through `04_model_experiments.ipynb`) calling the modular `src/` functions rather than duplicating logic.
* Updated architecture reference (`docs/PROJECT_ARCHITECTURE.md`) and `README.md` runbook.

---

## 2. How to Reverse-Engineer This Codebase

Recommended reading order to master how every piece connects:
1. `docs/DATASET_OVERVIEW.md` & `docs/DATA_QUALITY_REPORT.md` — understand the raw domain issues before reading code.
2. `src/utils/config.py` & `config/settings.yaml` — see how relative paths keep the repo portable.
3. `src/data/preprocessing.py` — trace how 3M granular rows become a clean 1,688-day daily series.
4. `src/features/feature_engineering.py` & `tests/test_features.py` — study why `.shift(1)` prevents data leakage.
5. `src/models/{arima,sarima,xgboost}_model.py` — compare statistical state-space models vs. recursive tree regression.
6. `src/evaluation/evaluate_models.py` — see chronological holdout evaluation across 30/60/90-day horizons.
7. `dashboard/app.py` — see how cached processed artifacts power an interactive multi-page UI.
