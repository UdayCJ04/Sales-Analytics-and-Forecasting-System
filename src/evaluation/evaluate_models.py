"""Chronological training, evaluation, and comparison of ARIMA, SARIMA, and XGBoost."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluation.metrics import chronological_split, compute_regression_metrics
from src.features.feature_engineering import build_daily_features
from src.models.arima_model import ARIMAForecaster, prepare_daily_series
from src.models.sarima_model import SARIMAForecaster
from src.models.xgboost_model import XGBoostForecaster, build_future_exog_frame
from src.utils.config import load_settings

logger = logging.getLogger(__name__)


def save_test_comparison_plot(
    test_df: pd.DataFrame,
    preds_by_model: dict[str, pd.DataFrame],
    out_path: Path,
) -> Path:
    """Save a line chart comparing actual test sales against all three models."""
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(
        test_df["date"],
        test_df["total_sales"],
        label="Actual Observed Sales",
        color="#111111",
        linewidth=2.2,
    )
    colors = {"ARIMA": "#1f77b4", "SARIMA": "#2ca02c", "XGBoost": "#e67e22"}
    for name, fc_df in preds_by_model.items():
        ax.plot(
            fc_df["date"],
            fc_df["predicted_sales"],
            label=f"{name} Forecast",
            linestyle="--",
            linewidth=1.8,
            color=colors.get(name),
        )
    ax.set_title("90-Day Chronological Holdout Evaluation: Actual vs. Model Forecasts")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Daily Sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def evaluate_models_pipeline(
    settings_path: Path | None = None,
    val_days: int = 90,
    test_days: int = 90,
    future_horizon: int = 90,
) -> dict[str, Any]:
    """Train, chronologically evaluate, compare, and persist all forecasting models."""
    settings = load_settings(settings_path)
    processed_dir: Path = settings["resolved_paths"]["processed_data_dir"]
    models_dir: Path = settings["resolved_paths"]["models_dir"]
    reports_dir: Path = settings["resolved_paths"]["reports_dir"]
    figures_dir: Path = settings["resolved_paths"]["figures_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    daily_sales = pd.read_csv(processed_dir / "daily_sales.csv", parse_dates=["date"])
    holidays_daily = pd.read_csv(processed_dir / "holidays_daily.csv", parse_dates=["date"])
    test_exog_path = processed_dir / "test_daily_exog.csv"
    known_test_exog = (
        pd.read_csv(test_exog_path, parse_dates=["date"]) if test_exog_path.is_file() else None
    )

    train_df, val_df, test_df = chronological_split(
        daily_sales, val_days=val_days, test_days=test_days
    )
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    # 1. ARIMA holdout evaluation
    train_val_series = prepare_daily_series(train_val_df)
    arima_eval = ARIMAForecaster().fit(train_val_series)
    arima_test_fc = arima_eval.predict(steps=test_days)

    # 2. SARIMA holdout evaluation
    seasonal_period = int(settings["forecasting"]["seasonal_period"])
    sarima_eval = SARIMAForecaster(seasonal_period=seasonal_period).fit(train_val_series)
    sarima_test_fc = sarima_eval.predict(steps=test_days)

    # 3. XGBoost holdout evaluation (train -> early-stop on val -> recursive over test)
    train_val_feat = build_daily_features(train_val_df, drop_na=True)
    val_cutoff = val_df["date"].min()
    xgb_train_feat = train_val_feat.loc[train_val_feat["date"] < val_cutoff].copy()
    xgb_val_feat = train_val_feat.loc[train_val_feat["date"] >= val_cutoff].copy()

    xgb_eval = XGBoostForecaster(
        random_state=int(settings["project"]["random_state"])
    ).fit(xgb_train_feat, xgb_val_feat)
    xgb_test_fc = xgb_eval.predict_recursive(train_val_df, test_df)

    preds_by_model = {
        "ARIMA": arima_test_fc,
        "SARIMA": sarima_test_fc,
        "XGBoost": xgb_test_fc,
    }

    # Evaluate across 30, 60, and 90-day horizons
    horizon_rows: list[dict[str, Any]] = []
    for horizon in [h for h in (30, 60, 90) if h <= test_days]:
        y_true_h = test_df["total_sales"].iloc[:horizon].to_numpy()
        for model_name, fc_df in preds_by_model.items():
            y_pred_h = fc_df["predicted_sales"].iloc[:horizon].to_numpy()
            metrics = compute_regression_metrics(y_true_h, y_pred_h)
            horizon_rows.append({"model": model_name, "horizon_days": horizon, **metrics})

    horizon_df = pd.DataFrame(horizon_rows)
    full_test_df = horizon_df.loc[horizon_df["horizon_days"] == test_days].sort_values("rmse").reset_index(drop=True)

    # Merge test predictions into one table
    test_preds_table = test_df[["date", "total_sales"]].rename(columns={"total_sales": "actual_sales"}).copy()
    for model_name, fc_df in preds_by_model.items():
        test_preds_table[f"{model_name.lower()}_pred"] = fc_df["predicted_sales"].values

    # Save holdout comparison outputs
    full_test_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    horizon_df.to_csv(reports_dir / "model_comparison_by_horizon.csv", index=False)
    test_preds_table.to_csv(reports_dir / "test_predictions.csv", index=False)
    save_test_comparison_plot(
        test_df, preds_by_model, figures_dir / "07_model_test_comparison.png"
    )

    # 4. Refit all models on full history (through 2017-08-15) for future 30/60/90d forecasting
    full_series = prepare_daily_series(daily_sales)
    arima_final = ARIMAForecaster(order=arima_eval.selected_order_).fit(full_series)
    sarima_final = SARIMAForecaster(
        order=sarima_eval.selected_order_,
        seasonal_order=sarima_eval.selected_seasonal_order_,
        seasonal_period=seasonal_period,
    ).fit(full_series)

    best_trees = (
        int(xgb_eval.model_.best_iteration) + 1
        if getattr(xgb_eval.model_, "best_iteration", None) is not None
        else xgb_eval.n_estimators
    )
    full_feat = build_daily_features(daily_sales, drop_na=True)
    xgb_final = XGBoostForecaster(
        random_state=int(settings["project"]["random_state"]),
        n_estimators=max(50, best_trees),
    ).fit(full_feat, val_features_df=None)
    # Preserve honest holdout validation residual std for interval estimation
    xgb_final.val_residual_std_ = xgb_eval.val_residual_std_

    arima_final.save(models_dir / "arima_model.joblib")
    sarima_final.save(models_dir / "sarima_model.joblib")
    xgb_final.save(models_dir / "xgboost_model.joblib")

    future_exog = build_future_exog_frame(
        daily_sales,
        horizon_days=future_horizon,
        holidays_daily=holidays_daily,
        known_test_exog=known_test_exog,
    )
    future_forecasts = pd.concat(
        [
            arima_final.predict(future_horizon).assign(model="ARIMA"),
            sarima_final.predict(future_horizon).assign(model="SARIMA"),
            xgb_final.predict_recursive(daily_sales, future_exog).assign(model="XGBoost"),
        ],
        ignore_index=True,
    )
    future_forecasts.to_csv(reports_dir / "future_forecasts_90d.csv", index=False)

    best_model = full_test_df.iloc[0]["model"]
    summary: dict[str, Any] = {
        "split": {
            "train_start": str(train_df["date"].min().date()),
            "train_end": str(train_df["date"].max().date()),
            "val_start": str(val_df["date"].min().date()),
            "val_end": str(val_df["date"].max().date()),
            "test_start": str(test_df["date"].min().date()),
            "test_end": str(test_df["date"].max().date()),
        },
        "selected_orders": {
            "arima": list(arima_eval.selected_order_ or ()),
            "sarima_order": list(sarima_eval.selected_order_ or ()),
            "sarima_seasonal_order": list(sarima_eval.selected_seasonal_order_ or ()),
            "xgboost_n_estimators": max(50, best_trees),
        },
        "stationarity_report": arima_eval.stationarity_report_,
        "best_model_by_90d_rmse": best_model,
        "comparison_90d": full_test_df.to_dict("records"),
    }
    with open(reports_dir / "evaluation_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Evaluation complete. Best 90-day RMSE model: %s", best_model)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = evaluate_models_pipeline()
    print(json.dumps(result, indent=2))
